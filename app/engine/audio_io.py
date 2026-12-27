"""音频输入/输出引擎：16kHz 麦克风监听、80Hz 高通去底噪、响度归一化、延迟对齐回声抑制与常驻低延迟播报。"""

from __future__ import annotations

import math
import queue
import threading
import time
from dataclasses import dataclass
from typing import Callable

import numpy as np
import sounddevice as sd

SAMPLE_RATE_IN = 16000
BLOCK_SIZE_IN = 512  # 32ms @ 16kHz（与 Silero VAD 窗口完全对齐）


@dataclass(frozen=True)
class AudioDeviceInfo:
    index: int
    name: str
    max_input_channels: int
    max_output_channels: int
    default_samplerate: float


def list_audio_devices() -> tuple[list[AudioDeviceInfo], list[AudioDeviceInfo]]:
    """枚举可用的输入（麦克风）与输出（扬声器）音频设备（优先筛选默认主机 API 避免重复）。"""
    devices = sd.query_devices()
    try:
        default_api = sd.default.hostapi
    except Exception:
        default_api = 0

    inputs: list[AudioDeviceInfo] = []
    outputs: list[AudioDeviceInfo] = []
    seen_in: set[str] = set()
    seen_out: set[str] = set()

    for idx, d in enumerate(devices):
        if d.get("hostapi") != default_api:
            continue
        name = str(d.get("name", f"Device {idx}")).strip()
        info = AudioDeviceInfo(
            index=idx,
            name=name,
            max_input_channels=int(d.get("max_input_channels", 0)),
            max_output_channels=int(d.get("max_output_channels", 0)),
            default_samplerate=float(d.get("default_samplerate", 16000.0)),
        )
        if info.max_input_channels > 0 and name not in seen_in:
            seen_in.add(name)
            inputs.append(info)
        if info.max_output_channels > 0 and name not in seen_out:
            seen_out.add(name)
            outputs.append(info)
    return inputs, outputs


def make_chime(kind: str = "wake", sample_rate: int = 24000) -> np.ndarray:
    """用纯正弦波合成柔和悦耳的唤醒/休眠提示音（无需外部 wav 文件）。"""
    if kind == "wake":
        notes = [(587.33, 0.075), (880.0, 0.11)]  # D5 -> A5 轻快上升（略微紧凑以加快唤醒响应）
    elif kind == "sleep":
        notes = [(659.25, 0.08), (440.0, 0.12)]  # E5 -> A4 柔和下降
    else:
        notes = [(783.99, 0.08)]

    chunks: list[np.ndarray] = []
    for freq, dur in notes:
        n = int(sample_rate * dur)
        t = np.linspace(0.0, dur, n, endpoint=False, dtype=np.float32)
        wave = np.sin(2.0 * np.pi * freq * t, dtype=np.float32)
        fade = min(int(sample_rate * 0.015), n // 3)
        env = np.ones(n, dtype=np.float32)
        env[:fade] = np.linspace(0.0, 1.0, fade, dtype=np.float32)
        env[-fade:] = np.linspace(1.0, 0.0, fade, dtype=np.float32)
        chunks.append(wave * env * 0.28)
    return np.concatenate(chunks)


class AudioSignalPreprocessor:
    """无循环矢量化一阶高通滤波器（80Hz @ 16kHz），实时滤除直流偏置、50/60Hz 电流嗡声与桌面低频震动。"""

    def __init__(self, cutoff_hz: float = 80.0, sample_rate: int = SAMPLE_RATE_IN) -> None:
        rc = 1.0 / (2.0 * math.pi * max(10.0, float(cutoff_hz)))
        dt = 1.0 / float(sample_rate)
        self._alpha = float(rc / (rc + dt))
        self._prev_x: float = 0.0
        self._prev_y: float = 0.0
        # 预计算 512 采样点幂次表，保持 <0.02ms/帧 的纯 C 级 NumPy 运算开销
        self._cached_len = 0
        self._powers = np.empty(0, dtype=np.float64)
        self._inv_powers = np.empty(0, dtype=np.float64)
        self._ensure_tables(BLOCK_SIZE_IN)

    def _ensure_tables(self, length: int) -> None:
        if length == self._cached_len:
            return
        idx = np.arange(length, dtype=np.float64)
        self._powers = np.power(self._alpha, idx)
        self._inv_powers = np.power(1.0 / self._alpha, idx)
        self._cached_len = length

    def reset(self) -> None:
        self._prev_x = 0.0
        self._prev_y = 0.0

    def process_frame(self, frame: np.ndarray) -> np.ndarray:
        """对单个音频帧（或任意长度音频）执行精确无跳变一阶高通滤波。"""
        if frame.size == 0:
            return frame.astype(np.float32, copy=False)

        x = np.asarray(frame, dtype=np.float64)
        n = x.size
        if n <= 1024:
            self._ensure_tables(n)
            d = np.empty(n, dtype=np.float64)
            d[0] = x[0] - self._prev_x
            if n > 1:
                d[1:] = x[1:] - x[:-1]
            u = self._alpha * d
            y = self._powers * (self._prev_y * self._alpha + np.cumsum(u * self._inv_powers))
            self._prev_x = float(x[-1])
            self._prev_y = float(y[-1])
            return y.astype(np.float32)

        # 超长语音分块处理（每块 512 点），避免幂次溢出且保持完全一致的相位响应
        out = np.empty(n, dtype=np.float32)
        for start in range(0, n, BLOCK_SIZE_IN):
            end = min(n, start + BLOCK_SIZE_IN)
            out[start:end] = self.process_frame(x[start:end])
        return out


def prepare_speech_for_asr(
    samples_16k: np.ndarray,
    *,
    sample_rate: int = SAMPLE_RATE_IN,
    enable_enhance: bool = True,
    min_active_rms: float = 0.004,
    target_rms: float = 0.11,
    max_gain: float = 6.0,
    pad_lead_ms: int = 60,
    pad_tail_ms: int = 80,
) -> tuple[np.ndarray, float, bool]:
    """对切分后的人声片段做识别前增强：去直流 + 80Hz 高通 + 活跃段响度归一化 + 首尾保护静音。

    返回: (增强后的 float32 音频, 活跃人声 RMS, 是否达到有效语音能量门槛)
    """
    if samples_16k.size == 0:
        return np.zeros(0, dtype=np.float32), 0.0, False

    wav = np.asarray(samples_16k, dtype=np.float32).copy()
    wav -= float(np.mean(wav))

    if enable_enhance:
        hpf = AudioSignalPreprocessor(cutoff_hz=80.0, sample_rate=sample_rate)
        wav = hpf.process_frame(wav)

    # 按 20ms 帧计算活跃段 RMS（取能量最高的 35% 帧，不受首尾静音长度影响）
    frame_len = max(160, int(sample_rate * 0.02))
    n_frames = wav.size // frame_len
    if n_frames >= 2:
        framed = wav[: n_frames * frame_len].reshape(n_frames, frame_len)
        frame_rms = np.sqrt(np.mean(framed * framed, axis=1) + 1e-12)
        top_k = max(1, int(math.ceil(n_frames * 0.35)))
        active_rms = float(np.mean(np.sort(frame_rms)[-top_k:]))
    else:
        active_rms = float(np.sqrt(np.mean(wav * wav) + 1e-12))

    if active_rms < min_active_rms:
        return wav, active_rms, False

    if enable_enhance and active_rms > 1e-5:
        gain = float(np.clip(target_rms / active_rms, 0.5, max_gain))
        wav = wav * gain
        # 软限幅，避免大幅增益时引入爆音畸变影响声学特征
        knee = 0.88
        headroom = 0.08
        abs_w = np.abs(wav)
        over = abs_w > knee
        if np.any(over):
            wav[over] = np.sign(wav[over]) * (
                knee + headroom * np.tanh((abs_w[over] - knee) / headroom)
            )
        wav = np.clip(wav, -0.96, 0.96).astype(np.float32, copy=False)

    # 添加首尾短静音保护（防止非流式 ASR 模型吞掉首字或尾字）
    lead = int(sample_rate * max(0, pad_lead_ms) / 1000)
    tail = int(sample_rate * max(0, pad_tail_ms) / 1000)
    if lead > 0 or tail > 0:
        wav = np.concatenate(
            (
                np.zeros(lead, dtype=np.float32),
                wav,
                np.zeros(tail, dtype=np.float32),
            )
        )
    return wav, active_rms, True


class AdaptiveEchoSuppressor:
    """面向外放模式的实时延迟对齐回声抑制器（互相关声学延迟估计 + 全帧 NLMS 滤波）。"""

    def __init__(self, filter_len: int = 16, mu: float = 0.18, max_delay_samples: int = 960) -> None:
        self._filter_len = max(4, int(filter_len))
        self._mu = float(mu)
        self._max_delay = max(256, int(max_delay_samples))  # 覆盖 0~60ms 扬声器到麦克风声学延迟
        self._weights = np.zeros(self._filter_len, dtype=np.float32)
        self._ref_ring = np.zeros(self._max_delay + BLOCK_SIZE_IN + self._filter_len, dtype=np.float32)
        self._lock = threading.Lock()
        self._playback_rms: float = 0.0
        self._last_playback_ts: float = 0.0
        self._smoothed_gain: float = 0.0
        self._best_lag: int = 0

    def push_playback_ref(self, samples: np.ndarray, sample_rate: int) -> None:
        """推送当前正在通过扬声器播放的音频帧作为回声参考。"""
        if samples.size == 0:
            return
        if sample_rate != SAMPLE_RATE_IN:
            target_len = max(1, int(round(samples.size * SAMPLE_RATE_IN / sample_rate)))
            x_old = np.linspace(0.0, 1.0, samples.size, endpoint=False)
            x_new = np.linspace(0.0, 1.0, target_len, endpoint=False)
            ref_16k = np.interp(x_new, x_old, samples).astype(np.float32)
        else:
            ref_16k = samples.astype(np.float32, copy=False)

        rms = float(np.sqrt(np.mean(ref_16k * ref_16k) + 1e-10))
        with self._lock:
            self._playback_rms = rms
            self._last_playback_ts = time.monotonic()
            tail = ref_16k[-self._ref_ring.size :]
            if tail.size < self._ref_ring.size:
                self._ref_ring = np.roll(self._ref_ring, -tail.size)
                self._ref_ring[-tail.size :] = tail
            else:
                self._ref_ring[:] = tail

    def clear_playback_ref(self) -> None:
        with self._lock:
            self._playback_rms = 0.0
            self._smoothed_gain *= 0.5

    @property
    def playback_rms(self) -> float:
        with self._lock:
            if time.monotonic() - self._last_playback_ts > 0.25:
                return 0.0
            return self._playback_rms

    def process_mic_frame(self, mic_frame: np.ndarray) -> tuple[np.ndarray, float, float]:
        """对完整 16kHz 麦克风帧执行延迟对齐回声估计与全帧抑制，返回 (cleaned_frame, mic_rms, ref_rms)。"""
        mic = np.asarray(mic_frame, dtype=np.float32)
        mic_rms = float(np.sqrt(np.mean(mic * mic) + 1e-10))
        with self._lock:
            ref_rms = self._playback_rms if (time.monotonic() - self._last_playback_ts <= 0.25) else 0.0
            if ref_rms < 1e-4 or mic.size == 0:
                return mic, mic_rms, 0.0
            ring = self._ref_ring.copy()

        n = mic.size
        max_lag = min(self._max_delay, ring.size - n - self._filter_len)
        if max_lag <= 0:
            return mic, mic_rms, ref_rms

        # 通过步进粗搜 + 局部精搜快速定位扬声器到麦克风的声学延迟（全帧 512 点统一对齐）
        best_lag = self._best_lag
        best_score = -1.0
        best_corr = 0.0

        def _eval_lag(lag: int) -> tuple[float, float]:
            end = ring.size - lag
            start = end - n
            seg = ring[start:end]
            denom = float(np.dot(seg, seg)) + 1e-6
            dot_val = float(np.dot(mic, seg))
            corr = dot_val / denom
            score = abs(dot_val) / math.sqrt(denom)
            return score, corr

        for lag in range(0, max_lag + 1, 32):
            sc, co = _eval_lag(lag)
            if sc > best_score:
                best_score = sc
                best_lag = lag
                best_corr = co

        lo = max(0, best_lag - 24)
        hi = min(max_lag, best_lag + 24)
        for lag in range(lo, hi + 1, 4):
            sc, co = _eval_lag(lag)
            if sc > best_score:
                best_score = sc
                best_lag = lag
                best_corr = co

        self._best_lag = best_lag
        end = ring.size - best_lag
        start = end - n
        ref_aligned = ring[start:end]

        gain_inst = float(np.clip(best_corr, -1.5, 1.5))
        self._smoothed_gain = 0.65 * self._smoothed_gain + 0.35 * gain_inst

        # 1) 全帧主路径回声对消（修复旧版只处理前 256 采样点的缺陷）
        cleaned = mic - 0.82 * self._smoothed_gain * ref_aligned

        # 2) 多抽头残余回声 NLMS 自适应滤波（实际应用并更新 self._weights）
        hist_start = max(0, start - self._filter_len + 1)
        ref_ext = ring[hist_start:end]
        if ref_ext.size >= n + self._filter_len - 1:
            residual_est = np.convolve(ref_ext, self._weights, mode="valid")[-n:]
            cleaned = cleaned - residual_est
            ref_energy = float(np.dot(ref_aligned, ref_aligned)) + 1e-4
            grad = np.correlate(cleaned, ref_ext, mode="valid")[: self._filter_len]
            if grad.size == self._filter_len:
                step = (self._mu / (ref_energy * max(1, n // 16))) * grad
                self._weights = np.clip(0.995 * self._weights + step, -0.6, 0.6).astype(np.float32)

        return cleaned.astype(np.float32, copy=False), mic_rms, ref_rms


def _apply_volume_soft_limit(samples: np.ndarray, volume: float) -> np.ndarray:
    """应用播报音量并执行软限幅，避免高音量增益时出现刺耳硬削波。"""
    if samples.size == 0:
        return samples
    scaled = samples * float(volume)
    knee = 0.88
    headroom = 0.11
    abs_s = np.abs(scaled)
    over = abs_s > knee
    if np.any(over):
        scaled = scaled.copy()
        scaled[over] = np.sign(scaled[over]) * (
            knee + headroom * np.tanh((abs_s[over] - knee) / headroom)
        )
    return np.clip(scaled, -0.99, 0.99).astype(np.float32, copy=False)


class AudioOutputPlayer:
    """独立线程音频播放器：常驻复用输出流（消除每句 80~250ms 开关流延迟）、<15ms 硬打断与回声参考输出。"""

    def __init__(
        self,
        device: int | None = None,
        volume: float = 1.25,
        echo_suppressor: AdaptiveEchoSuppressor | None = None,
        stream_idle_close_sec: float = 15.0,
    ) -> None:
        self._device = device
        self._volume = float(np.clip(volume, 0.0, 2.5))
        self._echo = echo_suppressor
        self._stream_idle_close_sec = max(3.0, float(stream_idle_close_sec))
        self._queue: queue.Queue[tuple[np.ndarray, int, float | None, int] | None] = queue.Queue()
        self._gen_lock = threading.Lock()
        self._stream_lock = threading.Lock()
        self._active_stream: sd.OutputStream | None = None
        self._stream_key: tuple[int, int | None, int] | None = None
        self._playback_gen: int = 0
        self._stop_event = threading.Event()
        self._interrupt_event = threading.Event()
        self._speaking_event = threading.Event()
        self._idle_event = threading.Event()
        self._idle_event.set()
        self._thread: threading.Thread | None = None
        self._on_playback_done: Callable[[], None] | None = None

    def set_device(self, device: int | None) -> None:
        if device != self._device:
            self._device = device
            self._close_stream()

    def set_volume(self, volume: float) -> None:
        self._volume = float(np.clip(volume, 0.0, 2.5))

    def set_on_playback_done(self, cb: Callable[[], None] | None) -> None:
        self._on_playback_done = cb

    @property
    def is_playing(self) -> bool:
        return self._speaking_event.is_set()

    @property
    def is_busy(self) -> bool:
        """队列中仍有待播音频或正在播放时返回 True（无入队空窗期）。"""
        return (not self._idle_event.is_set()) or self._speaking_event.is_set()

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._loop, name="AudioOutputPlayer", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self.interrupt()
        self._stop_event.set()
        self._queue.put(None)
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=2.0)
        self._close_stream()

    def _close_stream(self, abort: bool = False) -> None:
        with self._stream_lock:
            stream = self._active_stream
            self._active_stream = None
            self._stream_key = None
        if stream is not None:
            try:
                if abort:
                    stream.abort()
                else:
                    stream.stop()
            except Exception:
                pass
            try:
                stream.close()
            except Exception:
                pass

    def _ensure_stream(self, sr: int, block: int) -> sd.OutputStream:
        key = (sr, self._device, block)
        with self._stream_lock:
            if self._active_stream is not None and self._stream_key == key and self._active_stream.active:
                return self._active_stream
        self._close_stream()
        stream = sd.OutputStream(
            samplerate=sr,
            channels=1,
            dtype="float32",
            device=self._device,
            blocksize=block,
            latency="low",
        )
        stream.start()
        with self._stream_lock:
            self._active_stream = stream
            self._stream_key = key
        return stream

    def enqueue(self, samples: np.ndarray, sample_rate: int, volume_override: float | None = None) -> None:
        """将一段待播音频加入流式播放队列。"""
        if samples.size == 0:
            return
        with self._gen_lock:
            gen = self._playback_gen
            self._interrupt_event.clear()
            self._idle_event.clear()
            self._queue.put((samples.astype(np.float32, copy=False), int(sample_rate), volume_override, gen))

    def play_chime(self, kind: str = "wake") -> None:
        tone = make_chime(kind, sample_rate=24000)
        self.enqueue(tone, 24000)

    def interrupt(self) -> None:
        """<15ms 瞬时打断当前正在播放的语音并清空待播队列。"""
        with self._gen_lock:
            self._playback_gen += 1
            self._interrupt_event.set()
            while True:
                try:
                    self._queue.get_nowait()
                except queue.Empty:
                    break
        # 立即 abort 底层音频缓冲，杜绝打断后拖尾残音
        self._close_stream(abort=True)
        if self._echo:
            self._echo.clear_playback_ref()

    def wait_until_done(self, timeout: float | None = None) -> bool:
        return self._idle_event.wait(timeout=timeout)

    def _loop(self) -> None:
        chunk_ms = 20
        last_audio_ts = time.monotonic()
        while not self._stop_event.is_set():
            try:
                item = self._queue.get(timeout=0.1)
            except queue.Empty:
                if (
                    self._active_stream is not None
                    and time.monotonic() - last_audio_ts >= self._stream_idle_close_sec
                ):
                    self._close_stream()
                continue

            if item is None:
                break

            samples, sr, vol_override, item_gen = item
            if item_gen != self._playback_gen:
                self._check_idle()
                continue

            self._speaking_event.set()
            try:
                eff_vol = self._volume if vol_override is None else float(np.clip(vol_override, 0.0, 2.5))
                scaled = _apply_volume_soft_limit(samples, eff_vol)
                block = max(256, int(sr * chunk_ms / 1000))
                stream = self._ensure_stream(sr, block)
                pos = 0
                total = scaled.size
                while pos < total:
                    if self._stop_event.is_set() or item_gen != self._playback_gen:
                        break
                    frame = scaled[pos : pos + block]
                    pos += block
                    if self._echo:
                        self._echo.push_playback_ref(frame, sr)
                    stream.write(frame.reshape(-1, 1))
                last_audio_ts = time.monotonic()
            except Exception as e:
                if item_gen == self._playback_gen and not self._stop_event.is_set():
                    print(f"[AudioOutputPlayer] 播放失败: {e}", flush=True)
                self._close_stream(abort=True)
            finally:
                if self._echo:
                    self._echo.clear_playback_ref()
                self._check_idle()

    def _check_idle(self) -> None:
        if self._queue.empty():
            self._speaking_event.clear()
            self._idle_event.set()
            if self._on_playback_done and not self._interrupt_event.is_set():
                try:
                    self._on_playback_done()
                except Exception:
                    pass


class AudioInputStream:
    """16kHz 单声道麦克风流采集器。"""

    def __init__(
        self,
        on_audio_frame: Callable[[np.ndarray], None],
        device: int | None = None,
    ) -> None:
        self._on_audio_frame = on_audio_frame
        self._device = device
        self._stream: sd.InputStream | None = None
        self._running = False

    def set_device(self, device: int | None) -> None:
        need_restart = self._running and (device != self._device)
        self._device = device
        if need_restart:
            self.stop()
            self.start()

    @property
    def is_running(self) -> bool:
        return self._running

    def start(self) -> None:
        if self._running:
            return
        self._stream = sd.InputStream(
            samplerate=SAMPLE_RATE_IN,
            channels=1,
            dtype="float32",
            blocksize=BLOCK_SIZE_IN,
            device=self._device,
            latency="low",
            callback=self._callback,
        )
        self._stream.start()
        self._running = True

    def stop(self) -> None:
        self._running = False
        if self._stream is not None:
            try:
                self._stream.stop()
                self._stream.close()
            except Exception:
                pass
            self._stream = None

    def _callback(self, indata: np.ndarray, frames: int, time_info, status) -> None:
        if not self._running:
            return
        mono = indata[:, 0].copy()
        try:
            self._on_audio_frame(mono)
        except Exception as e:
            print(f"[AudioInputStream] 音频帧处理异常: {e}", flush=True)
