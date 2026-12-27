"""离线自定义中文唤醒词检测（基于 Sherpa-ONNX Zipformer KWS + pypinyin 动态拼音热重载）。"""

from __future__ import annotations

import threading
import time
from pathlib import Path

import numpy as np
import sherpa_onnx
from pypinyin import pinyin
from pypinyin.contrib.tone_convert import to_finals_tone, to_initials

from app.paths import DATA_DIR, KWS_DIR, ensure_runtime_dirs, to_native_safe_path


def _find_kws_model_dir() -> Path:
    for p in KWS_DIR.rglob("tokens.txt"):
        return p.parent
    raise FileNotFoundError(f"未在 {KWS_DIR} 中找到 KWS 唤醒词模型文件")


def _load_valid_tokens(tokens_path: Path) -> set[str]:
    valid: set[str] = set()
    for line in tokens_path.read_text(encoding="utf-8").splitlines():
        parts = line.strip().split()
        if parts:
            valid.add(parts[0])
    return valid


def chinese_word_to_kws_tokens(word: str, valid_tokens: set[str]) -> list[str]:
    """将任意中文唤醒词转换为 Sherpa-ONNX wenetspeech KWS 所需的声母+带声调韵母序列。"""
    cleaned = "".join(ch for ch in word.strip() if "\u4e00" <= ch <= "\u9fff")
    if not cleaned:
        return []

    py_list = [item[0] for item in pinyin(cleaned)]
    tokens: list[str] = []
    for syl in py_list:
        initial = to_initials(syl, strict=False)
        final = to_finals_tone(syl, strict=False)
        if not initial and not final:
            if syl in valid_tokens:
                tokens.append(syl)
            continue
        if initial:
            if initial in valid_tokens:
                tokens.append(initial)
        if final:
            if final in valid_tokens:
                tokens.append(final)
            else:
                # 兼容极少数轻声或变体韵母回退
                for alt in (syl, final.replace("ü", "v")):
                    if alt in valid_tokens:
                        tokens.append(alt)
                        break
    return tokens


def build_keywords_file(
    wake_words: list[str],
    tokens_path: Path,
    output_path: Path,
    boost: float = 1.5,
    threshold: float = 0.25,
) -> list[str]:
    """生成 Sherpa-ONNX keywords.txt 并返回成功生效的唤醒词列表。"""
    valid_tokens = _load_valid_tokens(tokens_path)
    lines: list[str] = []
    active_words: list[str] = []

    for word in wake_words:
        w = word.strip()
        if not w:
            continue
        toks = chinese_word_to_kws_tokens(w, valid_tokens)
        if len(toks) < 2:
            continue
        # 格式: token1 token2 ... :boost #threshold @展示名
        line = f"{' '.join(toks)} :{boost:.2f} #{threshold:.2f} @{w}"
        lines.append(line)
        active_words.append(w)

    if not lines:
        # 兜底默认唤醒词
        fallback_toks = chinese_word_to_kws_tokens("小星", valid_tokens)
        lines.append(f"{' '.join(fallback_toks)} :{boost:.2f} #{threshold:.2f} @小星")
        active_words.append("小星")

    ensure_runtime_dirs()
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return active_words


class WakeWordDetector:
    """线程安全的本地自定义中文唤醒词检测器，支持运行时无重启热更新唤醒词。"""

    def __init__(
        self,
        wake_words: list[str],
        threshold: float = 0.25,
        boost: float = 1.5,
        num_threads: int = 2,
    ) -> None:
        self._model_dir = _find_kws_model_dir()
        self._tokens_path = self._model_dir / "tokens.txt"
        self._keywords_file = DATA_DIR / "custom_keywords.txt"
        self._num_threads = num_threads
        self._lock = threading.Lock()
        self._spotter: sherpa_onnx.KeywordSpotter | None = None
        self._stream = None
        self._active_words: list[str] = []
        self._last_trigger_ts: float = 0.0
        self._cooldown_sec: float = 0.45
        self._encoder, self._decoder, self._joiner = self._resolve_onnx_files()
        self.reload_keywords(wake_words, threshold=threshold, boost=boost)

    def _resolve_onnx_files(self) -> tuple[str, str, str]:
        """优先选择 epoch-12 int8 模型（精度高、CPU 占用极低）。"""
        def pick(prefix: str) -> str:
            int8 = sorted(self._model_dir.glob(f"{prefix}*epoch-12*.int8.onnx"))
            if int8:
                return to_native_safe_path(int8[0])
            any_int8 = sorted(self._model_dir.glob(f"{prefix}*.int8.onnx"))
            if any_int8:
                return to_native_safe_path(any_int8[0])
            any_fp = sorted(self._model_dir.glob(f"{prefix}*.onnx"))
            if any_fp:
                return to_native_safe_path(any_fp[0])
            raise FileNotFoundError(f"缺少 KWS {prefix} onnx 模型")

        return pick("encoder"), pick("decoder"), pick("joiner")

    @property
    def active_words(self) -> list[str]:
        return list(self._active_words)

    def reload_keywords(
        self,
        wake_words: list[str],
        threshold: float = 0.25,
        boost: float = 1.5,
    ) -> list[str]:
        """随时热重载任意中文唤醒词列表。"""
        active = build_keywords_file(
            wake_words=wake_words,
            tokens_path=self._tokens_path,
            output_path=self._keywords_file,
            boost=boost,
            threshold=threshold,
        )
        # 若唤醒词存在子串重叠（如 “小星” 与 “你好小星”），略微提高 trailing_blanks 降低误切
        has_overlap = any(
            a != b and (a in b or b in a)
            for a in active
            for b in active
        )
        spotter = sherpa_onnx.KeywordSpotter(
            tokens=to_native_safe_path(self._tokens_path),
            encoder=self._encoder,
            decoder=self._decoder,
            joiner=self._joiner,
            keywords_file=to_native_safe_path(self._keywords_file),
            num_threads=self._num_threads,
            keywords_score=boost,
            keywords_threshold=threshold,
            num_trailing_blanks=2 if has_overlap else 1,
            provider="cpu",
        )
        stream = spotter.create_stream()
        with self._lock:
            self._spotter = spotter
            self._stream = stream
            self._active_words = active
        return active

    def reset(self) -> None:
        with self._lock:
            if self._spotter is not None and self._stream is not None:
                self._spotter.reset_stream(self._stream)

    def process_frame(self, samples_16k: np.ndarray) -> str | None:
        """输入 16kHz float32 音频帧，若检测到唤醒词则返回对应的中文名称，否则返回 None。"""
        with self._lock:
            if self._spotter is None or self._stream is None:
                return None
            self._stream.accept_waveform(16000, samples_16k)
            while self._spotter.is_ready(self._stream):
                self._spotter.decode_stream(self._stream)
            result = self._spotter.get_result(self._stream)
            if result:
                self._spotter.reset_stream(self._stream)
                now = time.monotonic()
                if now - self._last_trigger_ts < self._cooldown_sec:
                    return None
                self._last_trigger_ts = now
                return result.strip()
        return None
