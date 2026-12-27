"""离线端点检测 (Silero VAD v5) + 多模型高精度语音识别 (SenseVoice / Paraformer / FunASR-Nano / Qwen3-ASR) + 拼音热词纠错。"""

from __future__ import annotations

import os
import re
import threading
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import sherpa_onnx
from pypinyin import Style, lazy_pinyin

from app.diagnostics import write_app_log
from app.engine.audio_io import prepare_speech_for_asr
from app.paths import ASR_DIR, VAD_DIR, to_native_safe_path

_SENSEVOICE_TAG_RE = re.compile(r"<\|([^|]+)\|>")
_LANG_TAGS = {"zh", "en", "yue", "ja", "ko", "nospeech"}
_EVENT_TAGS = {"Speech", "BGM", "Applause", "Laughter", "Cry", "Sneeze", "Breath", "Cough"}
_EMOTION_TAGS = {"HAPPY", "SAD", "ANGRY", "NEUTRAL", "FEARFUL", "DISGUSTED", "SURPRISED", "EMO_UNKNOWN"}
_PUNCT_STRIP_RE = re.compile(r"[，。！？、；：,.!?;:\s]+")
_CJK_SPAN_RE = re.compile(r"[\u4e00-\u9fff]{2,}")

# 领域高频同音误识别精准纠错表（克制保守，绝不误伤正常中文表达）
_DEFAULT_PHRASE_FIXES: dict[str, str] = {
    "扣扣音乐": "QQ音乐",
    "酷酷音乐": "QQ音乐",
    "秋秋音乐": "QQ音乐",
    "q音乐": "QQ音乐",
    "Q音乐": "QQ音乐",
    "网抑云": "网易云音乐",
    "网易云音": "网易云音乐",
    "安提格拉维蒂": "Antigravity",
    "安提瓜维蒂": "Antigravity",
    "安提格雷维蒂": "Antigravity",
    "反重力平台": "Antigravity平台",
    "微新": "微信",
    "逼站": "B站",
    "必站": "B站",
    "维斯抠": "VSCode",
    "vs抠": "VSCode",
}

# 过于高频的 2 字普通中文词不做自动拼音纠错，避免误替换日常语句
_PINYIN_SAFE_SKIP_2CHAR = {
    "打开", "关闭", "播放", "暂停", "继续", "开始", "停止", "设置", "今天", "明天",
    "现在", "什么", "怎么", "哪里", "为什么", "好的", "可以", "不是", "没有", "不要",
    "音乐", "声音", "音量", "天气", "时间", "电脑", "屏幕", "系统", "一下", "一个",
}


def compute_optimal_cpu_threads(cap: int = 8) -> int:
    """根据本机 CPU 核数自动选择 ONNX Runtime 最佳推理线程数（避免线程过少或过度争抢）。"""
    cores = os.cpu_count() or 4
    return max(2, min(cap, max(2, cores // 2)))


@dataclass
class ASRResult:
    text: str
    raw_text: str = ""
    language: str = ""
    event: str = ""
    emotion: str = ""
    elapsed_ms: float = 0.0
    audio_sec: float = 0.0
    rms: float = 0.0
    model_kind: str = "sense_voice"


def parse_sensevoice_output(raw_text: str) -> tuple[str, str, str, str]:
    """解析 SenseVoice 原生富文本标签，返回 (clean_text, language, event, emotion)。"""
    lang = ""
    event = ""
    emotion = ""
    for m in _SENSEVOICE_TAG_RE.finditer(raw_text or ""):
        tag = m.group(1).strip()
        if tag in _LANG_TAGS:
            lang = tag
        elif tag in _EVENT_TAGS:
            event = tag
        elif tag in _EMOTION_TAGS:
            emotion = tag
    cleaned = _SENSEVOICE_TAG_RE.sub("", raw_text or "").strip()
    return cleaned, lang, event, emotion


class ASRPostProcessor:
    """ASR 后处理器：过滤非人声幻觉、执行精确词表映射与基于 pypinyin 的热词同音纠错。"""

    def __init__(self, hotwords: list[str] | None = None) -> None:
        self._explicit_map: dict[str, str] = dict(_DEFAULT_PHRASE_FIXES)
        self._pinyin_hotwords: dict[tuple[str, ...], str] = {}
        self._max_hw_len = 2
        self._min_hw_len = 2
        self._raw_hotwords: list[str] = []
        self.update_hotwords(hotwords or [])

    @property
    def raw_hotwords(self) -> list[str]:
        return list(self._raw_hotwords)

    def update_hotwords(self, hotwords: list[str]) -> None:
        explicit = dict(_DEFAULT_PHRASE_FIXES)
        py_map: dict[tuple[str, ...], str] = {}
        raw_list: list[str] = []
        max_len = 2

        for item in hotwords:
            entry = (item or "").strip()
            if not entry:
                continue
            # 支持用户显式配置 "误识别词=正确词" 映射语法
            if "=" in entry:
                wrong, right = [p.strip() for p in entry.split("=", 1)]
                if wrong and right:
                    explicit[wrong] = right
                    raw_list.append(right)
                continue

            raw_list.append(entry)
            # 纯中文热词（2~8 字）建立无声调拼音索引，用于同音词自动纠偏
            if all("\u4e00" <= ch <= "\u9fff" for ch in entry) and 2 <= len(entry) <= 8:
                if len(entry) == 2 and entry in _PINYIN_SAFE_SKIP_2CHAR:
                    continue
                py_tuple = tuple(lazy_pinyin(entry, style=Style.NORMAL))
                if len(py_tuple) == len(entry):
                    py_map[py_tuple] = entry
                    if len(entry) > max_len:
                        max_len = len(entry)

        self._explicit_map = explicit
        self._pinyin_hotwords = py_map
        self._max_hw_len = max_len
        self._raw_hotwords = raw_list

    def _apply_pinyin_hotwords(self, text: str, extra_map: dict[tuple[str, ...], str] | None = None) -> str:
        py_map = self._pinyin_hotwords
        max_len = self._max_hw_len
        if extra_map:
            py_map = {**py_map, **extra_map}
            max_len = max(max_len, max((len(k) for k in extra_map), default=2))
        if not py_map:
            return text

        def _replace_span(match: re.Match[str]) -> str:
            span = match.group(0)
            n = len(span)
            pys = lazy_pinyin(span, style=Style.NORMAL)
            if len(pys) != n:
                return span
            out: list[str] = []
            i = 0
            while i < n:
                matched = False
                upper = min(max_len, n - i)
                for length in range(upper, 1, -1):
                    cand_text = span[i : i + length]
                    if length == 2 and cand_text in _PINYIN_SAFE_SKIP_2CHAR:
                        continue
                    key = tuple(pys[i : i + length])
                    target = py_map.get(key)
                    if target is not None:
                        out.append(target)
                        i += length
                        matched = True
                        break
                if not matched:
                    out.append(span[i])
                    i += 1
            return "".join(out)

        return _CJK_SPAN_RE.sub(_replace_span, text)

    def process(
        self,
        raw_text: str,
        *,
        rms: float = 0.05,
        extra_hotwords: list[str] | None = None,
    ) -> tuple[str, str, str, str]:
        """过滤非语音标签并应用领域词表与热词同音纠错。"""
        cleaned, lang, event, emotion = parse_sensevoice_output(raw_text)

        # 1) 非人声标签拦截：SenseVoice 标记 nospeech，或纯 BGM/笑声/掌声伴随极短乱码
        core = _PUNCT_STRIP_RE.sub("", cleaned)
        if lang == "nospeech":
            return "", lang, event, emotion
        if event in ("BGM", "Applause", "Laughter", "Cough", "Sneeze", "Breath") and len(core) <= 2:
            return "", lang, event, emotion
        if not core:
            return "", lang, event, emotion

        # 低能量背景噪点误识别为单字语气词时直接过滤
        if rms < 0.008 and len(core) == 1 and core in ("嗯", "啊", "呃", "哦", "唉", "额", "呵"):
            return "", lang, event, emotion

        # 2) 精确短语替换（按长度降序，支持不区分大小写的英文前缀）
        text = cleaned
        extra_explicit: dict[str, str] = {}
        extra_py: dict[tuple[str, ...], str] = {}
        for item in extra_hotwords or []:
            e = (item or "").strip()
            if not e:
                continue
            if "=" in e:
                w, r = [p.strip() for p in e.split("=", 1)]
                if w and r:
                    extra_explicit[w] = r
            elif all("\u4e00" <= ch <= "\u9fff" for ch in e) and 2 <= len(e) <= 8:
                py_t = tuple(lazy_pinyin(e, style=Style.NORMAL))
                if len(py_t) == len(e):
                    extra_py[py_t] = e

        merged_explicit = {**self._explicit_map, **extra_explicit}
        for wrong in sorted(merged_explicit.keys(), key=len, reverse=True):
            right = merged_explicit[wrong]
            if wrong.isascii():
                text = re.sub(re.escape(wrong), right, text, flags=re.IGNORECASE)
            elif wrong in text:
                text = text.replace(wrong, right)

        # 3) 拼音同音热词纠错
        text = self._apply_pinyin_hotwords(text, extra_map=extra_py or None)
        return text.strip(), lang, event, emotion


def _find_vad_model() -> Path:
    for name in ("silero_vad_v5.onnx", "silero_vad_v4.onnx", "silero_vad.onnx"):
        p = VAD_DIR / name
        if p.is_file():
            return p
    found = list(VAD_DIR.rglob("*.onnx"))
    if found:
        return found[0]
    raise FileNotFoundError(f"未在 {VAD_DIR} 找到 Silero VAD 模型")


def list_available_asr_models() -> list[dict[str, str]]:
    """扫描 models/asr 目录下所有已就绪的离线 ASR 模型（支持 SenseVoice / Paraformer / FunASR-Nano / Qwen3-ASR）。"""
    found: list[dict[str, str]] = []
    if not ASR_DIR.exists():
        return found

    # 1) FunASR-Nano
    for enc in sorted(ASR_DIR.rglob("encoder_adaptor*.onnx")):
        parent = enc.parent
        llms = sorted(parent.glob("llm*.onnx"))
        embs = sorted(parent.glob("embedding*.onnx"))
        if llms and embs:
            found.append({"kind": "funasr_nano", "dir": str(parent), "name": parent.name})

    # 2) Qwen3-ASR
    for conv in sorted(ASR_DIR.rglob("conv_frontend*.onnx")):
        parent = conv.parent
        encs = sorted(parent.glob("encoder*.onnx"))
        decs = sorted(parent.glob("decoder*.onnx"))
        if encs and decs:
            found.append({"kind": "qwen3_asr", "dir": str(parent), "name": parent.name})

    # 3) Paraformer / SenseVoice
    for tok in sorted(ASR_DIR.rglob("tokens.txt")):
        parent = tok.parent
        name_low = parent.name.lower()
        kind = "paraformer" if "paraformer" in name_low else "sense_voice"
        for mname, prec in (("model.onnx", "fp32"), ("model.int8.onnx", "int8")):
            mf = parent / mname
            if mf.is_file():
                found.append(
                    {
                        "kind": kind,
                        "precision": prec,
                        "model": str(mf),
                        "tokens": str(tok),
                        "dir": str(parent),
                        "name": f"{parent.name}/{mname}",
                    }
                )
    return found


def _find_homophone_replacer_files(model_dir: Path) -> tuple[str, str, str]:
    """若模型目录或 models/asr 下存在 sherpa-onnx HomophoneReplacer FST 文件则自动挂载。"""
    for base in (model_dir, ASR_DIR):
        lex = base / "lexicon.txt"
        fst = base / "replace.fst"
        dict_dir = base / "dict"
        if lex.is_file() and fst.is_file():
            return (
                to_native_safe_path(dict_dir) if dict_dir.is_dir() else "",
                to_native_safe_path(lex),
                to_native_safe_path(fst),
            )
    return "", "", ""


def _pick_asr_model_entry(model_type: str = "auto", precision: str = "auto") -> dict[str, str]:
    models = list_available_asr_models()
    if not models:
        raise FileNotFoundError(f"未在 {ASR_DIR} 找到任何离线 ASR 模型（SenseVoice / Paraformer / FunASR-Nano / Qwen3-ASR）")

    mtype = (model_type or "auto").strip().lower()
    prec = (precision or "auto").strip().lower()

    candidates = models if mtype == "auto" else [m for m in models if m["kind"] == mtype]
    if not candidates:
        candidates = models

    def _rank(entry: dict[str, str]) -> tuple[int, int]:
        kind_order = {
            "funasr_nano": 0,
            "qwen3_asr": 1,
            "paraformer": 2,
            "sense_voice": 3,
        }
        k_score = kind_order.get(entry["kind"], 9)
        ep = entry.get("precision", "int8")
        if prec == "fp32":
            p_score = 0 if ep == "fp32" else 1
        elif prec == "int8":
            p_score = 0 if ep == "int8" else 1
        else:
            # auto 模式下，若用户额外放置了 fp32 精度模型优先用高精度，否则默认 int8
            p_score = 0 if ep == "fp32" else 1
        return (k_score, p_score)

    candidates.sort(key=_rank)
    return candidates[0]


class SileroVadDetector:
    """Silero VAD v5 封装：低延迟端点切分、支持预缓冲回放与可调灵敏度。"""

    def __init__(
        self,
        threshold: float = 0.42,
        min_silence_duration: float = 0.65,
        min_speech_duration: float = 0.18,
        max_speech_duration: float = 25.0,
    ) -> None:
        self._model_path = _find_vad_model()
        self._lock = threading.Lock()
        self._threshold = float(threshold)
        self._min_silence = float(min_silence_duration)
        self._min_speech = float(min_speech_duration)
        self._max_speech = float(max_speech_duration)
        self._vad = self._create_vad(
            self._threshold, self._min_silence, self._min_speech, self._max_speech
        )

    def _create_vad(
        self,
        threshold: float,
        min_silence_duration: float,
        min_speech_duration: float,
        max_speech_duration: float,
    ) -> sherpa_onnx.VoiceActivityDetector:
        cfg = sherpa_onnx.VadModelConfig(
            silero_vad=sherpa_onnx.SileroVadModelConfig(
                model=to_native_safe_path(self._model_path),
                threshold=float(np.clip(threshold, 0.15, 0.90)),
                min_silence_duration=float(np.clip(min_silence_duration, 0.25, 3.0)),
                min_speech_duration=float(np.clip(min_speech_duration, 0.10, 1.5)),
                window_size=512,
                max_speech_duration=float(max_speech_duration),
            ),
            sample_rate=16000,
            num_threads=1,
            provider="cpu",
            debug=False,
        )
        return sherpa_onnx.VoiceActivityDetector(cfg, buffer_size_in_seconds=30.0)

    def update_params(
        self,
        threshold: float = 0.42,
        min_silence_duration: float = 0.65,
        min_speech_duration: float | None = None,
    ) -> None:
        self._threshold = float(threshold)
        self._min_silence = float(min_silence_duration)
        if min_speech_duration is not None:
            self._min_speech = float(min_speech_duration)
        with self._lock:
            self._vad = self._create_vad(
                self._threshold, self._min_silence, self._min_speech, self._max_speech
            )

    def reset(self) -> None:
        with self._lock:
            self._vad.reset()

    def accept_pre_roll(self, frames: list[np.ndarray]) -> bool:
        """将打断/唤醒前缓存的短音频帧回放至 VAD，防止丢失开口前 1~2 个字。"""
        if not frames:
            return False
        detected = False
        with self._lock:
            for f in frames:
                if f.size > 0:
                    self._vad.accept_waveform(f.astype(np.float32, copy=False))
                    if self._vad.is_speech_detected():
                        detected = True
        return detected

    def accept_frame(self, samples_16k: np.ndarray) -> tuple[bool, list[np.ndarray]]:
        """喂入 512 采样点（32ms）音频帧，返回 (当前是否正在说话, 已切分完成的完整语音段列表)。"""
        segments: list[np.ndarray] = []
        min_samples = max(2240, int(16000 * min(self._min_speech, 0.20)))
        with self._lock:
            self._vad.accept_waveform(samples_16k)
            is_speech = self._vad.is_speech_detected()
            while not self._vad.empty():
                seg = np.array(self._vad.front.samples, dtype=np.float32)
                self._vad.pop()
                if seg.size >= min_samples:
                    segments.append(seg)
        return is_speech, segments

    def flush(self) -> list[np.ndarray]:
        segments: list[np.ndarray] = []
        min_samples = max(2240, int(16000 * min(self._min_speech, 0.20)))
        with self._lock:
            self._vad.flush()
            while not self._vad.empty():
                seg = np.array(self._vad.front.samples, dtype=np.float32)
                self._vad.pop()
                if seg.size >= min_samples:
                    segments.append(seg)
        return segments


class SenseVoiceASR:
    """统一多架构离线语音识别器（支持 SenseVoice Int8/FP32、Paraformer、FunASR-Nano、Qwen3-ASR）+ 音频增强与热词纠错。"""

    def __init__(
        self,
        num_threads: int | None = None,
        *,
        language: str = "zh",
        model_type: str = "auto",
        precision: str = "auto",
        hotwords: list[str] | None = None,
        enable_audio_enhance: bool = True,
    ) -> None:
        self._num_threads = int(num_threads) if num_threads else compute_optimal_cpu_threads()
        self._language = (language or "zh").strip() or "zh"
        self._model_type = (model_type or "auto").strip().lower()
        self._precision = (precision or "auto").strip().lower()
        self._enable_audio_enhance = bool(enable_audio_enhance)
        self._post = ASRPostProcessor(hotwords=hotwords)
        self._lock = threading.Lock()
        self._model_kind = "sense_voice"
        self._model_desc = ""
        self._recognizer = self._build_recognizer()

    def _build_recognizer(self) -> sherpa_onnx.OfflineRecognizer:
        entry = _pick_asr_model_entry(self._model_type, self._precision)
        kind = entry["kind"]
        self._model_kind = kind
        self._model_desc = entry["name"]
        model_dir = Path(entry["dir"])
        hr_dict, hr_lex, hr_fst = _find_homophone_replacer_files(model_dir)
        hw_csv = ",".join(self._post.raw_hotwords[:40])

        write_app_log(
            "ASR",
            f"Loading kind={kind} name={self._model_desc} lang={self._language} threads={self._num_threads}",
        )

        if kind == "funasr_nano":
            enc = sorted(model_dir.glob("encoder_adaptor*.onnx"))[0]
            llm = sorted(model_dir.glob("llm*.onnx"))[0]
            emb = sorted(model_dir.glob("embedding*.onnx"))[0]
            lang_arg = "中文" if self._language == "zh" else ("" if self._language == "auto" else self._language)
            return sherpa_onnx.OfflineRecognizer.from_funasr_nano(
                encoder_adaptor=to_native_safe_path(enc),
                llm=to_native_safe_path(llm),
                embedding=to_native_safe_path(emb),
                tokenizer=to_native_safe_path(model_dir),
                num_threads=self._num_threads,
                language=lang_arg,
                itn=True,
                hotwords=hw_csv,
                provider="cpu",
                debug=False,
            )

        if kind == "qwen3_asr":
            conv = sorted(model_dir.glob("conv_frontend*.onnx"))[0]
            enc = sorted(model_dir.glob("encoder*.onnx"))[0]
            dec = sorted(model_dir.glob("decoder*.onnx"))[0]
            return sherpa_onnx.OfflineRecognizer.from_qwen3_asr(
                conv_frontend=to_native_safe_path(conv),
                encoder=to_native_safe_path(enc),
                decoder=to_native_safe_path(dec),
                tokenizer=to_native_safe_path(model_dir),
                num_threads=self._num_threads,
                hotwords=hw_csv,
                provider="cpu",
                debug=False,
            )

        if kind == "paraformer":
            return sherpa_onnx.OfflineRecognizer.from_paraformer(
                paraformer=to_native_safe_path(entry["model"]),
                tokens=to_native_safe_path(entry["tokens"]),
                num_threads=self._num_threads,
                provider="cpu",
                debug=False,
                hr_dict_dir=hr_dict,
                hr_lexicon=hr_lex,
                hr_rule_fsts=hr_fst,
            )

        # 默认 SenseVoice-Small（固定 zh 显著降低中文短语误判日/韩/粤语的概率，同时依然支持中英混说）
        return sherpa_onnx.OfflineRecognizer.from_sense_voice(
            model=to_native_safe_path(entry["model"]),
            tokens=to_native_safe_path(entry["tokens"]),
            num_threads=self._num_threads,
            language=self._language,
            use_itn=True,
            provider="cpu",
            debug=False,
            hr_dict_dir=hr_dict,
            hr_lexicon=hr_lex,
            hr_rule_fsts=hr_fst,
        )

    @property
    def model_kind(self) -> str:
        return self._model_kind

    @property
    def model_desc(self) -> str:
        return self._model_desc

    def update_hotwords(self, hotwords: list[str]) -> None:
        self._post.update_hotwords(hotwords)

    def reload_if_needed(
        self,
        *,
        language: str,
        model_type: str,
        precision: str,
        hotwords: list[str],
        enable_audio_enhance: bool,
    ) -> None:
        self._post.update_hotwords(hotwords)
        self._enable_audio_enhance = bool(enable_audio_enhance)
        new_lang = (language or "zh").strip() or "zh"
        new_type = (model_type or "auto").strip().lower()
        new_prec = (precision or "auto").strip().lower()
        if new_lang == self._language and new_type == self._model_type and new_prec == self._precision:
            return
        self._language = new_lang
        self._model_type = new_type
        self._precision = new_prec
        with self._lock:
            self._recognizer = self._build_recognizer()

    def warmup(self) -> None:
        """执行 0.25s 空推理预热 ONNX Runtime 线程池与算子缓存，消除首次说话冷启动延迟。"""
        dummy = np.zeros(4000, dtype=np.float32)
        try:
            with self._lock:
                stream = self._recognizer.create_stream()
                stream.accept_waveform(16000, dummy)
                self._recognizer.decode_stream(stream)
        except Exception:
            pass

    def transcribe_detailed(
        self,
        samples_16k: np.ndarray,
        *,
        extra_hotwords: list[str] | None = None,
    ) -> ASRResult:
        """执行完整增强预处理 + 离线推理 + 后处理纠错，并返回详细诊断结果。"""
        audio_sec = float(samples_16k.size) / 16000.0
        if samples_16k.size < 1600:
            return ASRResult(text="", audio_sec=audio_sec, model_kind=self._model_kind)

        processed, active_rms, is_valid = prepare_speech_for_asr(
            samples_16k,
            sample_rate=16000,
            enable_enhance=self._enable_audio_enhance,
        )
        if not is_valid:
            return ASRResult(text="", audio_sec=audio_sec, rms=active_rms, model_kind=self._model_kind)

        t0 = time.perf_counter()
        with self._lock:
            stream = self._recognizer.create_stream()
            if extra_hotwords and self._model_kind in ("funasr_nano", "qwen3_asr") and hasattr(stream, "set_option"):
                try:
                    merged_hw = list(dict.fromkeys(self._post.raw_hotwords + list(extra_hotwords)))
                    stream.set_option("hotwords", ",".join(merged_hw[:40]))
                except Exception:
                    pass
            stream.accept_waveform(16000, processed.astype(np.float32, copy=False))
            self._recognizer.decode_stream(stream)
            raw_text = stream.result.text or ""
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        cleaned, lang, event, emotion = self._post.process(
            raw_text,
            rms=active_rms,
            extra_hotwords=extra_hotwords,
        )
        write_app_log(
            "ASR",
            f"kind={self._model_kind} audio={audio_sec:.2f}s infer={elapsed_ms:.0f}ms "
            f"rms={active_rms:.4f} lang={lang or self._language} event={event or '-'} text={cleaned!r}",
        )
        return ASRResult(
            text=cleaned,
            raw_text=raw_text,
            language=lang or self._language,
            event=event,
            emotion=emotion,
            elapsed_ms=elapsed_ms,
            audio_sec=audio_sec,
            rms=active_rms,
            model_kind=self._model_kind,
        )

    def transcribe(self, samples_16k: np.ndarray) -> str:
        """将 16kHz float32 语音数组转成带标点的干净文本。"""
        return self.transcribe_detailed(samples_16k).text


OfflineASREngine = SenseVoiceASR
