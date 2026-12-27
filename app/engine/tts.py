"""离线语音合成（Kokoro multi-lang v1.1）+ 口语文本清洗 + 流式智能断句器。"""

from __future__ import annotations

import re
import threading
from pathlib import Path

import numpy as np
import sherpa_onnx

from app.engine.vad_asr import compute_optimal_cpu_threads
from app.paths import TTS_DIR, to_native_safe_path

# Kokoro-multi-lang-v1_1 精选常用中文音色列表 (speaker_id, 中文显示名)
# v1.1-zh 共有 103 个音色，其中 45~102 为中文男女声（zf_* / zm_*）
KOKORO_ZH_SPEAKERS: list[tuple[int, str]] = [
    (47, "小贝（甜美自然女声 · 推荐）"),
    (45, "晓晓（温柔知性女声）"),
    (46, "小艺（清晰标准女声）"),
    (48, "小妮（活泼轻快女声）"),
    (50, "云汐（舒缓柔和女声）"),
    (53, "云健（沉稳磁性男声）"),
    (54, "云希（阳光年轻男声）"),
    (55, "云夏（清朗叙事男声）"),
    (56, "云扬（新闻播音男声）"),
]

_CODE_BLOCK_RE = re.compile(r"```[\s\S]*?```")
_THINK_BLOCK_RE = re.compile(r"<think>[\s\S]*?</think>")
_INLINE_CODE_RE = re.compile(r"`([^`]+)`")
_MD_LINK_RE = re.compile(r"\[([^\]]+)\]\([^)]+\)")
_URL_RE = re.compile(r"https?://\S+")
_MD_SYM_RE = re.compile(r"[*_~#>|]+")
_MULTI_SPACE_RE = re.compile(r"\s+")

_HARD_SPLIT = set("。！？!?\n；;")
_SOFT_SPLIT = set("，,、：:")


_PERCENT_RE = re.compile(r"(\d+(?:\.\d+)?)\s*%")
_CELSIUS_RE = re.compile(r"(-?\d+(?:\.\d+)?)\s*[℃°C]")
_RATIO_RE = re.compile(r"(\d+(?:\.\d+)?)\s*/\s*(\d+(?:\.\d+)?)")


def clean_text_for_speech(text: str) -> str:
    """将大模型输出清洗为适合语音朗读的自然口语文本。"""
    s = _THINK_BLOCK_RE.sub("", text)
    s = _CODE_BLOCK_RE.sub("，这里有一段代码，请看屏幕展示。", s)
    s = _MD_LINK_RE.sub(r"\1", s)
    s = _URL_RE.sub("链接", s)
    s = _INLINE_CODE_RE.sub(r"\1", s)
    # 常见单位口语化，避免离线 TTS 跳过符号
    s = _PERCENT_RE.sub(r"百分之\1", s)
    s = _CELSIUS_RE.sub(r"\1摄氏度", s)
    s = _RATIO_RE.sub(r"\1比\2", s)
    s = s.replace("GB", "吉字节").replace("MB", "兆").replace("KB", "千字节")
    s = _MD_SYM_RE.sub("", s)
    s = _MULTI_SPACE_RE.sub(" ", s).strip()
    return s


class StreamingSentenceSplitter:
    """流式文本切句器：边接收 LLM Token 边按标点切出适合 TTS 秒播的短句（兼顾首句极速开口与自然停顿）。"""

    def __init__(
        self,
        min_first_chars: int = 4,
        soft_split_chars: int = 12,
        max_chunk_chars: int = 36,
    ) -> None:
        self._buf = ""
        self._min_first_chars = min_first_chars
        self._soft_split_chars = soft_split_chars
        self._max_chunk_chars = max(24, int(max_chunk_chars))
        self._emitted_first = False

    def feed(self, delta: str) -> list[str]:
        if not delta:
            return []
        self._buf += delta
        sentences: list[str] = []

        while True:
            split_idx = -1
            for i, ch in enumerate(self._buf):
                if ch in _HARD_SPLIT:
                    # 避免小数点如 3.14 被切开
                    if ch == "." and i > 0 and self._buf[i - 1].isdigit():
                        continue
                    split_idx = i + 1
                    break
                if ch in _SOFT_SPLIT:
                    limit = self._min_first_chars if not self._emitted_first else self._soft_split_chars
                    if i >= limit:
                        split_idx = i + 1
                        break

            # 若长时间无标点且缓冲超过阈值，主动在安全边界切分，避免 TTS 干等长句结束
            if split_idx == -1 and len(self._buf) >= self._max_chunk_chars:
                # 优先在空格或中文字符处切分，避免截断英文单词或数字
                cut = self._max_chunk_chars
                while cut > 16 and self._buf[cut - 1].isascii() and self._buf[cut - 1].isalnum():
                    cut -= 1
                split_idx = cut if cut >= 16 else self._max_chunk_chars

            if split_idx == -1:
                break

            part = clean_text_for_speech(self._buf[:split_idx])
            self._buf = self._buf[split_idx:]
            if part and any(c.isalnum() or "\u4e00" <= c <= "\u9fff" for c in part):
                sentences.append(part)
                self._emitted_first = True

        return sentences

    def flush(self) -> str | None:
        rest = clean_text_for_speech(self._buf)
        self._buf = ""
        if rest and any(c.isalnum() or "\u4e00" <= c <= "\u9fff" for c in rest):
            return rest
        return None


def _boost_tts_loudness(
    samples: np.ndarray,
    target_rms: float = 0.22,
    max_gain: float = 3.5,
) -> np.ndarray:
    """对离线 TTS 语音做人声响度归一化与软限幅，显著提升清晰音量且避免削波失真。"""
    if samples.size == 0:
        return samples
    active = samples[np.abs(samples) > 0.008]
    ref = active if active.size >= 64 else samples
    rms = float(np.sqrt(np.mean(ref * ref) + 1e-10))
    if rms < 1e-5:
        return samples
    gain = float(np.clip(target_rms / rms, 1.0, max_gain))
    boosted = samples * gain
    # 软拐点限幅（0.85 以上平滑压缩至 0.98 内），保证大音量下依然自然不破音
    knee = 0.85
    headroom = 0.13
    abs_b = np.abs(boosted)
    over = abs_b > knee
    if np.any(over):
        boosted = boosted.copy()
        boosted[over] = np.sign(boosted[over]) * (
            knee + headroom * np.tanh((abs_b[over] - knee) / headroom)
        )
    return boosted.astype(np.float32, copy=False)


def _find_kokoro_dir() -> Path:
    for p in TTS_DIR.rglob("voices.bin"):
        return p.parent
    raise FileNotFoundError(f"未在 {TTS_DIR} 找到 Kokoro TTS 模型目录")


class OfflineTTSEngine:
    """Kokoro multi-lang v1.1 纯离线中文/中英语音合成引擎。"""

    def __init__(self, num_threads: int | None = None) -> None:
        eff_threads = int(num_threads) if num_threads else compute_optimal_cpu_threads()
        model_dir = _find_kokoro_dir()
        lexicons = [
            to_native_safe_path(model_dir / name)
            for name in ("lexicon-us-en.txt", "lexicon-zh.txt")
            if (model_dir / name).is_file()
        ]
        fsts = [
            to_native_safe_path(model_dir / name)
            for name in ("date-zh.fst", "number-zh.fst", "phone-zh.fst")
            if (model_dir / name).is_file()
        ]
        dict_dir = model_dir / "dict"
        data_dir = model_dir / "espeak-ng-data"

        cfg = sherpa_onnx.OfflineTtsConfig(
            model=sherpa_onnx.OfflineTtsModelConfig(
                kokoro=sherpa_onnx.OfflineTtsKokoroModelConfig(
                    model=to_native_safe_path(model_dir / "model.onnx"),
                    voices=to_native_safe_path(model_dir / "voices.bin"),
                    tokens=to_native_safe_path(model_dir / "tokens.txt"),
                    data_dir=to_native_safe_path(data_dir) if data_dir.exists() else "",
                    dict_dir=to_native_safe_path(dict_dir) if dict_dir.exists() else "",
                    lexicon=",".join(lexicons),
                ),
                num_threads=eff_threads,
                provider="cpu",
                debug=False,
            ),
            rule_fsts=",".join(fsts),
            max_num_sentences=1,
        )
        self._lock = threading.Lock()
        self._tts = sherpa_onnx.OfflineTts(cfg)

    @property
    def sample_rate(self) -> int:
        return int(self._tts.sample_rate)

    @property
    def num_speakers(self) -> int:
        return int(self._tts.num_speakers)

    def warmup(self, speaker_id: int = 47, speed: float = 1.08) -> None:
        """执行极短文本空合成预热 Kokoro ONNX Runtime 算子缓存，消除首次播报冷启动延迟。"""
        try:
            self.synthesize("好", speaker_id=speaker_id, speed=speed)
        except Exception:
            pass

    def synthesize(self, text: str, speaker_id: int = 47, speed: float = 1.08) -> tuple[np.ndarray, int]:
        """合成单句音频，返回 (float32 samples, sample_rate)。"""
        cleaned = clean_text_for_speech(text)
        if not cleaned:
            return np.zeros(0, dtype=np.float32), self.sample_rate
        sid = max(0, min(self.num_speakers - 1, int(speaker_id)))
        spd = float(np.clip(speed, 0.6, 1.8))
        with self._lock:
            audio = self._tts.generate(cleaned, sid=sid, speed=spd)
        samples = _boost_tts_loudness(np.asarray(audio.samples, dtype=np.float32))
        return samples, int(audio.sample_rate)
