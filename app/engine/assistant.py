"""语音智能助手核心编排状态机：并行秒启 → 80Hz 前处理与预缓冲防截字 → 非阻塞 ASR → 流式播报 → 毫秒级打断 → Antigravity 双向协同。"""

from __future__ import annotations

import collections
import concurrent.futures
import enum
import queue
import random
import re
import threading
import time
from dataclasses import dataclass
from typing import Any, Callable

import numpy as np

from app import __app_name__, __version__
from app.config import AppConfig
from app.engine.audio_io import (
    AdaptiveEchoSuppressor,
    AudioInputStream,
    AudioOutputPlayer,
    AudioSignalPreprocessor,
)
from app.engine.llama_server import LlamaServerManager
from app.engine.llm_client import LLMClient
from app.engine.local_bridge import LocalAssistantBridge
from app.engine.tts import OfflineTTSEngine, StreamingSentenceSplitter
from app.engine.vad_asr import SenseVoiceASR, SileroVadDetector
from app.engine.wake_word import WakeWordDetector
from app.tools import (
    ToolRegistry,
    register_antigravity_tools,
    register_local_tools,
    register_web_tools,
)
from app.tools.local_tools import describe_dangerous_action, set_custom_app_aliases
from app.tools.registry import ConfirmCallback

_VOICE_CONFIRM_YES_RE = re.compile(
    r"^(?:嗯+|好+的?|是的?|对+的?|可以|行|没问题|允许|同意|执行|确定|确认|关吧|关机|息屏|熄屏|锁屏|睡眠|重启)"
    r"(?:[，,、\s]*(?:确认|确定|执行|好|好的|是的|吧|呀|啊|哦|了))*$"
)
_VOICE_CONFIRM_NO_RE = re.compile(
    r"^(?:取消|算了|不要|不用了?|别|停止|否|不行|不执行|不关了?|别关|别息屏|不)"
    r"(?:[，,、\s]*(?:取消|算了|不用了?|了|吧|呀|啊))*$"
)


def classify_voice_confirmation(text: str) -> str | None:
    """判定用户回复是否为语音确认（'yes'）、取消（'no'）或无关新指令（None）。"""
    cleaned = re.sub(r"[，。！？、,.!?\s]+", "", (text or "").strip())
    if not cleaned or len(cleaned) > 10:
        return None
    if _VOICE_CONFIRM_NO_RE.fullmatch(cleaned):
        return "no"
    if _VOICE_CONFIRM_YES_RE.fullmatch(cleaned):
        return "yes"
    return None


class AssistantState(str, enum.Enum):
    LOADING = "loading"      # 正在加载语音/大模型
    IDLE = "idle"            # 后台待机监听唤醒词
    LISTENING = "listening"  # 已唤醒，正在听你说话
    THINKING = "thinking"    # 正在思考或执行电脑工具
    SPEAKING = "speaking"    # 正在流式播报（同时监测打断）
    PAUSED = "paused"        # 免打扰/暂停监听


@dataclass
class AssistantCallbacks:
    on_state_change: Callable[[AssistantState, str], None] | None = None
    on_audio_level: Callable[[float], None] | None = None
    on_wake_detected: Callable[[str], None] | None = None
    on_user_message: Callable[[str, str], None] | None = None  # (text, source: voice|text)
    on_assistant_start: Callable[[], None] | None = None
    on_assistant_token: Callable[[str], None] | None = None
    on_assistant_done: Callable[[str, bool], None] | None = None  # (full_text, was_interrupted)
    on_tool_call: Callable[[str, dict[str, Any]], None] | None = None
    on_tool_result: Callable[[str, str], None] | None = None
    on_llm_status: Callable[[str, str], None] | None = None
    on_system_notice: Callable[[str], None] | None = None
    confirm_dangerous_tool: ConfirmCallback | None = None


class VoiceAssistantEngine:
    """整合全部离线模块与 Antigravity 平台桥接的主控引擎，对 UI、CLI 与 MCP 暴露统一线程安全接口。"""

    def __init__(self, config: AppConfig, callbacks: AssistantCallbacks | None = None) -> None:
        self.config = config
        self.callbacks = callbacks or AssistantCallbacks()

        self._state = AssistantState.LOADING
        self._state_lock = threading.Lock()
        self._running = False
        self._shutdown_requested = False

        # 工具注册表（本地电脑工具 + 联网工具 + Antigravity 平台工具）
        set_custom_app_aliases(getattr(config, "custom_app_aliases", None))
        self.tools = ToolRegistry()
        register_local_tools(
            self.tools,
            on_timer_fire=self._on_timer_fire,
            on_aliases_changed=self._on_aliases_changed,
        )
        register_web_tools(self.tools)
        register_antigravity_tools(self.tools, lambda: self.config)

        # 大模型服务与客户端
        self.llama_server = LlamaServerManager(
            config, on_status_change=self._handle_llm_status
        )
        self.llm = LLMClient(config, self.llama_server, self.tools)

        # 本地回环桥接服务（供 Antigravity MCP Server 与运行中的 GUI 共享语音引擎）
        self._bridge = LocalAssistantBridge(
            self, port=int(getattr(config, "local_bridge_port", 18088) or 18088)
        )

        # 语音子系统（在 initialize() 中并行加载，加速冷启动）
        self._hpf = AudioSignalPreprocessor(cutoff_hz=80.0)
        self._echo = AdaptiveEchoSuppressor()
        self._player = AudioOutputPlayer(
            device=config.audio_output_device,
            volume=config.tts_volume,
            echo_suppressor=self._echo,
        )
        self._mic: AudioInputStream | None = None
        self._kws: WakeWordDetector | None = None
        self._vad: SileroVadDetector | None = None
        self._asr: SenseVoiceASR | None = None
        self._tts: OfflineTTSEngine | None = None

        # 异步音频帧处理队列 + 450ms 环形预缓冲（语音打断时不丢首字）
        self._frame_queue: queue.Queue[np.ndarray] = queue.Queue(maxsize=120)
        self._pre_roll: collections.deque[np.ndarray] = collections.deque(maxlen=14)
        self._audio_worker_thread: threading.Thread | None = None

        # 对话与播报线程控制
        self._turn_cancel = threading.Event()
        self._turn_lock = threading.Lock()
        self._turn_seq: int = 0
        self._turn_seq_lock = threading.Lock()
        self._listen_started_at: float = 0.0
        self._last_speech_at: float = 0.0
        self._barge_in_streak: int = 0
        self._level_emit_ts: float = 0.0
        self._voice_ready = False

        # 语音唤醒回应（“我在 / 我在呢 / 请说”等）预合成缓存与防自听回声保护
        self._wake_reply_cache: dict[tuple[str, int, float], tuple[np.ndarray, int]] = {}
        self._wake_reply_cache_lock = threading.Lock()
        self._wake_reply_last_phrase: str = ""
        self._wake_reply_first_used: bool = False
        self._wake_reply_pending: bool = False
        self._wake_reply_synth_busy: bool = False
        self._wake_reply_max_until: float = 0.0
        self._wake_reply_tail_until: float = 0.0
        self._listen_gen: int = 0

        # 高危操作语音确认状态（支持“关机/息屏/重启/锁屏/睡眠/关闭软件”语音说“确认/取消”）
        self._pending_confirm_lock = threading.Lock()
        self._pending_confirm: dict[str, Any] | None = None
        self._voice_confirm_triggered: dict[str, Any] | None = None

    @property
    def state(self) -> AssistantState:
        with self._state_lock:
            return self._state

    @property
    def voice_ready(self) -> bool:
        return self._voice_ready

    def _next_turn_seq(self) -> int:
        with self._turn_seq_lock:
            self._turn_seq += 1
            return self._turn_seq

    def _current_turn_seq(self) -> int:
        with self._turn_seq_lock:
            return self._turn_seq

    def _set_state(self, new_state: AssistantState, detail: str = "") -> None:
        with self._state_lock:
            self._state = new_state
        if self.callbacks.on_state_change:
            try:
                self.callbacks.on_state_change(new_state, detail)
            except Exception:
                pass

    def _handle_llm_status(self, status: str, detail: str) -> None:
        if self.callbacks.on_llm_status:
            try:
                self.callbacks.on_llm_status(status, detail)
            except Exception:
                pass

    def _emit_backend_status(self) -> None:
        if self.config.llm_mode == "openai_api":
            model = self.config.api_model.strip() or "外部 API"
            self._handle_llm_status("running", f"API · {model}")

    def _all_hotwords(self) -> list[str]:
        aliases = list((getattr(self.config, "custom_app_aliases", None) or {}).keys())
        return list(dict.fromkeys([*(self.config.asr_hotwords or []), *(self.config.wake_words or []), *aliases]))

    def _on_aliases_changed(self, new_aliases: dict[str, str]) -> None:
        """语音修改自定义软件别称后，同步持久化到 config.json 并热更新 ASR 识别热词。"""
        self.config.custom_app_aliases = dict(new_aliases)
        try:
            self.config.save()
        except Exception:
            pass
        if self._asr:
            self._asr.update_hotwords(self._all_hotwords())

    def initialize(self, preload_llm: bool = True) -> None:
        """并行加载本地离线语音模型并启动麦克风监听与本地 MCP 桥接；按需预热本地大模型。"""
        if self._shutdown_requested:
            return
        self._set_state(AssistantState.LOADING, "正在并行加载离线语音引擎（唤醒词 / VAD / ASR / TTS）...")
        self._player.start()

        # 并行加载 4 个独立 ONNX 模型，将启动就绪时间缩短 2~3 倍
        with concurrent.futures.ThreadPoolExecutor(max_workers=4, thread_name_prefix="ModelInit") as pool:
            f_kws = pool.submit(
                WakeWordDetector,
                wake_words=self.config.wake_words,
                threshold=self.config.kws_threshold,
                boost=self.config.kws_boost,
            )
            f_vad = pool.submit(
                SileroVadDetector,
                threshold=self.config.vad_threshold,
                min_silence_duration=self.config.silence_timeout_sec,
                min_speech_duration=self.config.vad_min_speech_sec,
            )
            f_asr = pool.submit(
                SenseVoiceASR,
                language=self.config.asr_language,
                model_type=self.config.asr_model_type,
                precision=self.config.asr_precision,
                hotwords=self._all_hotwords(),
                enable_audio_enhance=self.config.asr_enable_audio_enhance,
            )
            f_tts = pool.submit(OfflineTTSEngine)

            self._kws = f_kws.result()
            self._vad = f_vad.result()
            self._asr = f_asr.result()
            self._tts = f_tts.result()

        self._voice_ready = True
        self._warmup_models_async()

        if self._shutdown_requested:
            return

        if getattr(self.config, "enable_local_bridge", True):
            self._bridge.start(port=int(getattr(self.config, "local_bridge_port", 18088) or 18088))

        self._running = True
        self._audio_worker_thread = threading.Thread(
            target=self._audio_worker_loop, name="AudioBrainWorker", daemon=True
        )
        self._audio_worker_thread.start()

        self._mic = AudioInputStream(
            on_audio_frame=self._on_mic_frame,
            device=self.config.audio_input_device,
        )

        if self.config.auto_listen_on_start:
            self._start_mic_safe()
            words = " / ".join(self._kws.active_words)
            self._set_state(AssistantState.IDLE, f"待机中 · 喊「{words}」唤醒")
        else:
            self._set_state(AssistantState.PAUSED, "已暂停麦克风监听")

        if self.config.llm_mode == "local":
            if preload_llm and not self._shutdown_requested:
                threading.Thread(
                    target=self.llama_server.ensure_running,
                    name="LLMPreloader",
                    daemon=True,
                ).start()
        else:
            self._emit_backend_status()

    def _warmup_models_async(self) -> None:
        """后台预热 ASR / TTS ONNX Runtime 线程池与唤醒回应语音缓存，消除首轮冷启动延迟。"""
        self._warmup_wake_replies_async()

        def _asr_tts_warm() -> None:
            if self._asr and not self._shutdown_requested:
                self._asr.warmup()
            if self._tts and not self.config.wake_reply_enabled and not self._shutdown_requested:
                self._tts.warmup(
                    speaker_id=int(self.config.tts_speaker_id),
                    speed=float(self.config.tts_speed),
                )

        threading.Thread(target=_asr_tts_warm, name="ASRTTSWarmup", daemon=True).start()

    def _start_mic_safe(self) -> None:
        if self._mic is None:
            return
        try:
            self._hpf.reset()
            self._pre_roll.clear()
            self._mic.start()
        except Exception as e:
            self._set_state(AssistantState.PAUSED, f"无法打开麦克风：{e}")
            if self.callbacks.on_system_notice:
                self.callbacks.on_system_notice(f"麦克风打开失败，请在设置中检查音频输入设备：{e}")

    def shutdown(self) -> None:
        """优雅释放所有线程、桥接服务、音频流与 GPU 显存。"""
        self._shutdown_requested = True
        self._running = False
        self._turn_cancel.set()
        self._bridge.stop()
        self.llm.shutdown()
        if self._mic:
            self._mic.stop()
        self._player.stop()
        self.llama_server.shutdown()

    def get_runtime_status(self) -> dict[str, Any]:
        """供本地 MCP 协同桥接服务查询实时状态。"""
        return {
            "ok": True,
            "app": __app_name__,
            "version": __version__,
            "state": self.state.value,
            "voice_ready": self._voice_ready,
            "llm_mode": self.config.llm_mode,
            "llama_status": self.llama_server.status,
            "asr_model_kind": self._asr.model_kind if self._asr else "",
            "asr_model_desc": self._asr.model_desc if self._asr else "",
            "asr_language": self.config.asr_language,
            "silence_timeout_sec": self.config.silence_timeout_sec,
            "bridge_port": self._bridge.port,
        }

    def speak_external_text(
        self,
        text: str,
        *,
        speaker_id: int | None = None,
        speed: float | None = None,
        interrupt: bool = True,
    ) -> tuple[bool, str]:
        """供 Antigravity MCP Server 通过运行中的星语客户端直接播报语音。"""
        if not self._tts:
            return False, "离线 TTS 尚未初始化完成"
        msg = (text or "").strip()
        if not msg:
            return False, "播报文本为空"
        sid = self.config.tts_speaker_id if speaker_id is None else int(speaker_id)
        spd = self.config.tts_speed if speed is None else float(speed)

        def _worker() -> None:
            if interrupt:
                self._player.interrupt()
            samples, sr = self._tts.synthesize(msg, sid, spd)
            if samples.size > 0:
                self._player.enqueue(samples, sr)

        threading.Thread(target=_worker, name="ExternalSpeakWorker", daemon=True).start()
        return True, "已入队播报"

    def apply_config(self, new_config: AppConfig) -> None:
        """热更新配置（唤醒词、ASR/VAD 参数、热词、软件别称、音频设备、音量、打断模式与大模型参数）。"""
        self.config = new_config
        set_custom_app_aliases(getattr(new_config, "custom_app_aliases", None))
        self.llama_server.update_config(new_config)
        self.llm.update_config(new_config)
        self._player.set_device(new_config.audio_output_device)
        self._player.set_volume(new_config.tts_volume)
        if self._mic:
            self._mic.set_device(new_config.audio_input_device)
        if self._kws:
            active = self._kws.reload_keywords(
                new_config.wake_words,
                threshold=new_config.kws_threshold,
                boost=new_config.kws_boost,
            )
            if self.state == AssistantState.IDLE:
                self._set_state(AssistantState.IDLE, f"待机中 · 喊「{' / '.join(active)}」唤醒")
        if self._vad:
            self._vad.update_params(
                threshold=new_config.vad_threshold,
                min_silence_duration=new_config.silence_timeout_sec,
                min_speech_duration=new_config.vad_min_speech_sec,
            )
        if self._asr:
            try:
                self._asr.reload_if_needed(
                    language=new_config.asr_language,
                    model_type=new_config.asr_model_type,
                    precision=new_config.asr_precision,
                    hotwords=self._all_hotwords(),
                    enable_audio_enhance=new_config.asr_enable_audio_enhance,
                )
            except Exception as e:
                if self.callbacks.on_system_notice:
                    self.callbacks.on_system_notice(f"切换离线 ASR 配置失败，继续使用当前模型：{e}")

        if getattr(new_config, "enable_local_bridge", True):
            self._bridge.start(port=int(getattr(new_config, "local_bridge_port", 18088) or 18088))
        else:
            self._bridge.stop()

        if new_config.llm_mode != "local":
            self._emit_backend_status()
        self._warmup_wake_replies_async()

    def pause_listening(self, unload_vram: bool = False) -> None:
        """进入免打扰模式（停止麦克风，可选立刻释放全部显卡显存）。"""
        self.interrupt_current_turn(go_to_listening=False)
        if self._mic:
            self._mic.stop()
        if unload_vram:
            self.llama_server.stop(reason="免打扰模式已释放显存")
        self._set_state(AssistantState.PAUSED, "免打扰模式（麦克风已暂停）")

    def resume_listening(self) -> None:
        """恢复后台待机监听。"""
        if not self._voice_ready:
            return
        self._start_mic_safe()
        if self._kws:
            self._kws.reset()
        words = " / ".join(self._kws.active_words) if self._kws else "小星"
        self._set_state(AssistantState.IDLE, f"待机中 · 喊「{words}」唤醒")

    def manual_wake(self) -> None:
        """手动点击按钮或按下全局热键唤醒，直接进入聆听状态。"""
        if not self._voice_ready:
            return
        if self.state == AssistantState.PAUSED:
            self._start_mic_safe()
        if self.state in (AssistantState.SPEAKING, AssistantState.THINKING):
            self.interrupt_current_turn(go_to_listening=True)
            return
        self._enter_listening(trigger_name="手动唤醒", play_tone=self.config.play_beep)

    def interrupt_current_turn(
        self,
        go_to_listening: bool = True,
        play_wake_reply: bool = False,
        pre_roll_frames: list[np.ndarray] | None = None,
    ) -> None:
        """立即打断当前的思考、子进程或语音播报，并在语音打断时回放预缓冲帧防止丢失首字。"""
        self._next_turn_seq()
        self._turn_cancel.set()
        self._player.interrupt()
        if go_to_listening:
            self._enter_listening(
                trigger_name="语音打断",
                play_tone=False,
                play_wake_reply=play_wake_reply,
                pre_roll_frames=pre_roll_frames,
            )
        else:
            self._enter_idle(play_tone=False)

    def release_vram_now(self) -> None:
        """手动一键释放显存（保留待机监听，下次说话自动秒加载）。"""
        self.llama_server.stop(reason="已手动释放显存")

    def send_text_message(self, text: str, speak_reply: bool = True) -> None:
        """在桌面聊天框输入文字发起对话。"""
        msg = text.strip()
        if not msg:
            return
        seq = self._next_turn_seq()
        self._turn_cancel.set()
        self._player.interrupt()
        threading.Thread(
            target=self._run_turn,
            args=(msg, "text", speak_reply, False, seq),
            name="TextTurnWorker",
            daemon=True,
        ).start()

    def speak_test_voice(
        self,
        speaker_id: int | None = None,
        speed: float | None = None,
        volume: float | None = None,
    ) -> None:
        """设置页试听当前音色与播报音量。"""
        if not self._tts:
            return
        sid = self.config.tts_speaker_id if speaker_id is None else speaker_id
        spd = self.config.tts_speed if speed is None else speed
        vol = self.config.tts_volume if volume is None else volume

        def _worker() -> None:
            self._player.interrupt()
            samples, sr = self._tts.synthesize("你好，我是你的离线桌面语音助手，这个声音和音量你觉得怎么样？", sid, spd)
            self._player.enqueue(samples, sr, volume_override=vol)

        threading.Thread(target=_worker, daemon=True).start()

    def _on_timer_fire(self, reminder_text: str) -> None:
        if self.callbacks.on_system_notice:
            self.callbacks.on_system_notice(reminder_text)
        if self._tts:
            samples, sr = self._tts.synthesize(
                reminder_text, self.config.tts_speaker_id, self.config.tts_speed
            )
            self._player.play_chime("wake")
            self._player.enqueue(samples, sr)

    def _on_mic_frame(self, frame: np.ndarray) -> None:
        try:
            self._frame_queue.put_nowait(frame)
        except queue.Full:
            try:
                self._frame_queue.get_nowait()
                self._frame_queue.put_nowait(frame)
            except Exception:
                pass

    @staticmethod
    def _trim_wake_silence(samples: np.ndarray, sample_rate: int, threshold: float = 0.012, pad_ms: int = 20) -> np.ndarray:
        """裁去短唤醒回应首尾多余静音，让“我在”播报更干脆利落并缩短防回声等待时间。"""
        if samples.size == 0 or sample_rate <= 0:
            return samples
        nz = np.where(np.abs(samples) > threshold)[0]
        if nz.size == 0:
            return samples
        pad = int(sample_rate * pad_ms / 1000)
        start = max(0, int(nz[0]) - pad)
        end = min(samples.size, int(nz[-1]) + pad + 1)
        return samples[start:end].astype(np.float32, copy=False)

    def _get_wake_reply_phrases(self) -> list[str]:
        phrases = [p.strip() for p in (self.config.wake_reply_phrases or []) if p and p.strip()]
        return phrases or ["我在", "我在呢", "请说", "嗯，我在"]

    def _warmup_wake_replies_async(self) -> None:
        """后台预合成唤醒回应语至内存缓存，确保语音唤醒时 0 毫秒延迟立即回复“我在”。"""
        if not self._tts or not self.config.wake_reply_enabled:
            return
        phrases = self._get_wake_reply_phrases()
        sid = int(self.config.tts_speaker_id)
        spd = round(float(self.config.tts_speed), 2)

        def _worker() -> None:
            for phrase in phrases:
                if self._shutdown_requested:
                    return
                key = (phrase, sid, spd)
                with self._wake_reply_cache_lock:
                    if key in self._wake_reply_cache:
                        continue
                try:
                    if not self._tts:
                        return
                    samples, sr = self._tts.synthesize(phrase, sid, spd)
                    samples = self._trim_wake_silence(samples, sr)
                    if samples.size > 0:
                        with self._wake_reply_cache_lock:
                            self._wake_reply_cache[key] = (samples, sr)
                except Exception:
                    continue

        threading.Thread(target=_worker, name="WakeReplyWarmup", daemon=True).start()

    def _pick_wake_reply_phrase(self) -> str:
        phrases = self._get_wake_reply_phrases()
        if not self._wake_reply_first_used:
            self._wake_reply_first_used = True
            chosen = phrases[0]
        elif len(phrases) == 1:
            chosen = phrases[0]
        else:
            candidates = [p for p in phrases if p != self._wake_reply_last_phrase] or phrases
            chosen = random.choice(candidates)
        self._wake_reply_last_phrase = chosen
        return chosen

    def _wake_reply_guard_active(self, now: float) -> bool:
        """判断是否仍处于唤醒提示音 / “我在”播报及尾音消散窗口内，避免麦克风误拾取助手自身语音。"""
        if not self._wake_reply_pending:
            return (now - self._listen_started_at < 0.22) and self._player.is_busy

        if now >= self._wake_reply_max_until:
            self._wake_reply_pending = False
            self._wake_reply_tail_until = 0.0
            if self._vad:
                self._vad.reset()
            return False

        if self._wake_reply_synth_busy or self._player.is_busy:
            self._wake_reply_tail_until = 0.0
            return True

        tail_sec = 0.18 if self.config.speaker_mode == "speaker" else 0.06
        if self._wake_reply_tail_until <= 0.0:
            self._wake_reply_tail_until = now + tail_sec
            return True
        if now < self._wake_reply_tail_until:
            return True

        self._wake_reply_pending = False
        self._wake_reply_tail_until = 0.0
        if self._vad:
            self._vad.reset()
        return False

    def _enter_listening(
        self,
        trigger_name: str = "",
        play_tone: bool = True,
        play_wake_reply: bool = False,
        pre_roll_frames: list[np.ndarray] | None = None,
    ) -> None:
        if self._vad:
            self._vad.reset()
            if pre_roll_frames:
                self._vad.accept_pre_roll(pre_roll_frames)
        now = time.monotonic()
        self._listen_started_at = now
        self._last_speech_at = now
        self._barge_in_streak = 0
        self._listen_gen += 1
        cur_gen = self._listen_gen
        self._wake_reply_pending = False
        self._wake_reply_synth_busy = False
        self._wake_reply_tail_until = 0.0
        self._wake_reply_max_until = 0.0

        chime_dur = 0.0
        if play_tone and self.config.play_beep:
            self._player.play_chime("wake")
            chime_dur = 0.20

        reply_text = ""
        if play_wake_reply and self.config.wake_reply_enabled and self._tts is not None:
            reply_text = self._pick_wake_reply_phrase()
            sid = int(self.config.tts_speaker_id)
            spd = round(float(self.config.tts_speed), 2)
            key = (reply_text, sid, spd)
            with self._wake_reply_cache_lock:
                cached = self._wake_reply_cache.get(key)

            if cached is not None:
                samples, sr = cached
                reply_dur = (samples.size / sr) if sr > 0 else 0.55
                self._wake_reply_pending = True
                self._wake_reply_max_until = now + chime_dur + reply_dur + 0.75
                self._player.enqueue(samples, sr)
            else:
                self._wake_reply_pending = True
                self._wake_reply_synth_busy = True
                self._wake_reply_max_until = now + chime_dur + 2.5

                def _synth_and_play(p: str = reply_text, gen: int = cur_gen) -> None:
                    try:
                        if not self._tts or self._shutdown_requested:
                            return
                        samples, sr = self._tts.synthesize(p, sid, spd)
                        samples = self._trim_wake_silence(samples, sr)
                        if samples.size > 0:
                            with self._wake_reply_cache_lock:
                                self._wake_reply_cache[(p, sid, spd)] = (samples, sr)
                            if self._listen_gen == gen and self.state == AssistantState.LISTENING:
                                dur = (samples.size / sr) if sr > 0 else 0.55
                                self._wake_reply_max_until = time.monotonic() + dur + 0.75
                                self._player.enqueue(samples, sr)
                    except Exception:
                        pass
                    finally:
                        if self._listen_gen == gen:
                            self._wake_reply_synth_busy = False

                threading.Thread(target=_synth_and_play, name="WakeReplySynth", daemon=True).start()

        detail = f"「{reply_text}」 · 我在听，请说..." if reply_text else "我在听，请说..."
        self._set_state(AssistantState.LISTENING, detail)

    def _enter_idle(self, play_tone: bool = False) -> None:
        self._listen_gen += 1
        self._wake_reply_pending = False
        self._wake_reply_synth_busy = False
        self._wake_reply_tail_until = 0.0
        if self._kws:
            self._kws.reset()
        if self._vad:
            self._vad.reset()
        self._barge_in_streak = 0
        if play_tone and self.config.play_beep:
            self._player.play_chime("sleep")
        words = " / ".join(self._kws.active_words) if self._kws else "小星"
        self._set_state(AssistantState.IDLE, f"待机中 · 喊「{words}」唤醒")

    def _audio_worker_loop(self) -> None:
        while self._running:
            try:
                raw_frame = self._frame_queue.get(timeout=0.1)
            except queue.Empty:
                if self.state == AssistantState.LISTENING:
                    if time.monotonic() - self._last_speech_at > self.config.conversation_timeout_sec:
                        self._enter_idle(play_tone=True)
                continue

            # 1) 80Hz 实时高通滤波去除直流偏置和低频嗡声，提升 KWS / VAD / ASR 全链路稳健性
            frame = (
                self._hpf.process_frame(raw_frame)
                if getattr(self.config, "asr_enable_audio_enhance", True)
                else raw_frame
            )
            # 2) 外放模式执行延迟对齐回声抑制；耳机模式跳过昂贵的互相关与 NLMS 卷积，大幅降低音频线程 CPU 抖动
            if self.config.speaker_mode == "speaker":
                cleaned, mic_rms, ref_rms = self._echo.process_mic_frame(frame)
                vad_frame = cleaned
            else:
                cleaned = frame
                mic_rms = float(np.sqrt(np.mean(frame * frame) + 1e-10))
                ref_rms = 0.0
                vad_frame = frame
            self._pre_roll.append(vad_frame)

            now = time.monotonic()
            if self.callbacks.on_audio_level and now - self._level_emit_ts >= 0.05:
                self._level_emit_ts = now
                level = float(min(1.0, mic_rms * 10.0))
                try:
                    self.callbacks.on_audio_level(level)
                except Exception:
                    pass

            cur_state = self.state

            # 1) 待机态：只跑超轻量 KWS 唤醒词检测
            if cur_state == AssistantState.IDLE:
                if self._kws:
                    hit = self._kws.process_frame(frame)
                    if hit:
                        if self.callbacks.on_wake_detected:
                            try:
                                self.callbacks.on_wake_detected(hit)
                            except Exception:
                                pass
                        self._enter_listening(
                            trigger_name=hit,
                            play_tone=True,
                            play_wake_reply=True,
                        )
                continue

            # 2) 聆听态：Silero VAD 检测说完并异步派发离线 ASR（绝不阻塞音频采集线程）
            if cur_state == AssistantState.LISTENING:
                if self._wake_reply_guard_active(now):
                    self._last_speech_at = now
                    continue
                if self._vad:
                    is_speech, segments = self._vad.accept_frame(vad_frame)
                    if is_speech:
                        self._last_speech_at = now
                    if segments:
                        audio_seg = np.concatenate(segments) if len(segments) > 1 else segments[0]
                        self._dispatch_speech_segment_async(audio_seg)
                    elif now - self._last_speech_at > self.config.conversation_timeout_sec:
                        self._enter_idle(play_tone=True)
                continue

            # 3) 播报态：随时打断（Barge-in）检测，保留预缓冲帧防止截断打断句首字
            if cur_state == AssistantState.SPEAKING and self.config.barge_in_enabled:
                self._check_barge_in(frame, cleaned, mic_rms, ref_rms)
                continue

    def _check_barge_in(
        self,
        raw_frame: np.ndarray,
        cleaned_frame: np.ndarray,
        mic_rms: float,
        ref_rms: float,
    ) -> None:
        """检测用户在 AI 播报期间是否主动开口打断。"""
        if self._kws:
            hit = self._kws.process_frame(cleaned_frame)
            if hit:
                if self.callbacks.on_wake_detected:
                    try:
                        self.callbacks.on_wake_detected(hit)
                    except Exception:
                        pass
                self.interrupt_current_turn(go_to_listening=True, play_wake_reply=True)
                return

        if self.config.speaker_mode == "headphone":
            is_human = mic_rms > max(0.025, self.config.barge_in_energy_threshold * 0.6)
            needed_frames = 5  # ~160ms 连续人声
        else:
            cleaned_rms = float(np.sqrt(np.mean(cleaned_frame * cleaned_frame) + 1e-10))
            dynamic_gate = max(self.config.barge_in_energy_threshold, ref_rms * 0.80)
            is_human = cleaned_rms > dynamic_gate
            needed_frames = 7  # ~224ms 持续人声

        if is_human:
            self._barge_in_streak += 1
            if self._barge_in_streak >= needed_frames:
                self._barge_in_streak = 0
                # 将打断触发期间刚说出的 ~350ms 人声帧回放给 VAD，杜绝“打开计算器”被截成“计算器”
                captured_pre_roll = list(self._pre_roll)[-max(needed_frames + 3, 10) :]
                self.interrupt_current_turn(
                    go_to_listening=True,
                    play_wake_reply=False,
                    pre_roll_frames=captured_pre_roll,
                )
        else:
            self._barge_in_streak = max(0, self._barge_in_streak - 1)

    def _dispatch_speech_segment_async(self, audio_seg: np.ndarray) -> None:
        """将 ASR 识别与对话推入独立工作线程，保持音频采集与 VAD 线程零阻塞。"""
        seq = self._next_turn_seq()
        self._set_state(AssistantState.THINKING, "正在识别语音...")
        threading.Thread(
            target=self._handle_speech_segment_worker,
            args=(audio_seg, seq),
            name="VoiceASRWorker",
            daemon=True,
        ).start()

    def _handle_speech_segment_worker(self, audio_seg: np.ndarray, seq: int) -> None:
        if seq != self._current_turn_seq() or self._shutdown_requested:
            return
        text = self._asr.transcribe(audio_seg) if self._asr else ""
        if seq != self._current_turn_seq() or self._shutdown_requested:
            return
        if not text or len(text.strip("，。！？,.!? ")) == 0:
            if self.state == AssistantState.THINKING:
                self._enter_listening(play_tone=False)
            return

        # 常见退下指令直接回到待机
        if any(kw in text for kw in ("退下吧", "你可以休息了", "再见小星", "不用了谢谢")) and len(text) <= 10:
            if self.callbacks.on_user_message:
                self.callbacks.on_user_message(text, "voice")
            self._speak_quick_and_idle("好的，有需要随时叫我。")
            return

        self._run_turn(text, "voice", True, True, seq)

    def _speak_quick_and_idle(self, reply: str) -> None:
        if self.callbacks.on_assistant_start:
            self.callbacks.on_assistant_start()
        if self.callbacks.on_assistant_token:
            self.callbacks.on_assistant_token(reply)
        if self.callbacks.on_assistant_done:
            self.callbacks.on_assistant_done(reply, False)
        if self._tts:
            self._set_state(AssistantState.SPEAKING, "正在回复...")
            samples, sr = self._tts.synthesize(reply, self.config.tts_speaker_id, self.config.tts_speed)
            self._player.enqueue(samples, sr)
            self._player.wait_until_done(timeout=10.0)
        self._enter_idle(play_tone=False)

    def _handle_dangerous_tool_confirm(
        self, tool_name: str, args: dict[str, Any], summary: str
    ) -> bool:
        """高危工具语音确认拦截器：取消关机直接放行，其余敏感操作挂起等待用户口头说“确认/取消”。"""
        if tool_name == "system_power_action" and str(args.get("action") or "").strip().lower() == "cancel_shutdown":
            return True
        desc = describe_dangerous_action(tool_name, args)
        pending = {
            "tool_name": tool_name,
            "args": dict(args or {}),
            "desc": desc,
            "expires_at": time.monotonic() + 25.0,
        }
        with self._pending_confirm_lock:
            self._pending_confirm = pending
        self._voice_confirm_triggered = pending
        return False

    def _consume_pending_confirm(self) -> dict[str, Any] | None:
        with self._pending_confirm_lock:
            item = self._pending_confirm
            if item is None:
                return None
            if time.monotonic() > float(item.get("expires_at", 0.0)):
                self._pending_confirm = None
                return None
            self._pending_confirm = None
            return item

    def _run_turn(
        self,
        user_text: str,
        source: str,
        speak_reply: bool,
        continue_listening_after: bool,
        seq: int | None = None,
    ) -> None:
        with self._turn_lock:
            if seq is not None and seq != self._current_turn_seq():
                return
            self._turn_cancel.clear()
            self._voice_confirm_triggered = None
            self._set_state(AssistantState.THINKING, "思考中...")

            if self.callbacks.on_user_message:
                try:
                    self.callbacks.on_user_message(user_text, source)
                except Exception:
                    pass

            if self.callbacks.on_assistant_start:
                try:
                    self.callbacks.on_assistant_start()
                except Exception:
                    pass

            # 流式切句 + 后台 TTS 合成队列，实现边生成边开口说话
            tts_queue: queue.Queue[str | None] = queue.Queue()
            splitter = StreamingSentenceSplitter()
            tts_thread: threading.Thread | None = None

            if speak_reply and self._tts is not None:
                def _tts_worker() -> None:
                    while True:
                        sentence = tts_queue.get()
                        if sentence is None or self._turn_cancel.is_set():
                            break
                        self._set_state(AssistantState.SPEAKING, "正在播报（说话可随时打断）...")
                        samples, sr = self._tts.synthesize(
                            sentence, self.config.tts_speaker_id, self.config.tts_speed
                        )
                        if self._turn_cancel.is_set():
                            break
                        self._player.enqueue(samples, sr)

                tts_thread = threading.Thread(target=_tts_worker, name="StreamingTTS", daemon=True)
                tts_thread.start()

            def _emit_text(tok: str) -> None:
                if self._turn_cancel.is_set():
                    return
                if self.callbacks.on_assistant_token:
                    try:
                        self.callbacks.on_assistant_token(tok)
                    except Exception:
                        pass
                if speak_reply and self._tts is not None:
                    for sent in splitter.feed(tok):
                        tts_queue.put(sent)

            def _on_token(tok: str) -> None:
                # 若本轮刚刚拦截了需要语音二次确认的高危工具，屏蔽底层返回的“用户取消”占位文案
                if self._voice_confirm_triggered is not None:
                    return
                _emit_text(tok)

            # 1) 优先处理待语音确认的高危操作（如刚刚问过“确定要关闭电脑吗？请说确认或取消”）
            pending = self._consume_pending_confirm()
            handled_pending = False
            full_reply = ""
            if pending is not None:
                decision = classify_voice_confirmation(user_text)
                if decision == "yes":
                    handled_pending = True
                    t_name = str(pending["tool_name"])
                    t_args = dict(pending["args"])
                    if self.callbacks.on_tool_call:
                        try:
                            self.callbacks.on_tool_call(t_name, t_args)
                        except Exception:
                            pass
                    full_reply = self.tools.execute(t_name, t_args, confirm_dangerous=False)
                    if self.callbacks.on_tool_result:
                        try:
                            self.callbacks.on_tool_result(t_name, full_reply)
                        except Exception:
                            pass
                    _emit_text(full_reply)
                    if t_name == "system_power_action" and t_args.get("action") in ("screen_off", "lock", "sleep", "shutdown", "restart"):
                        continue_listening_after = False
                elif decision == "no":
                    handled_pending = True
                    full_reply = "好的，已取消该操作。"
                    _emit_text(full_reply)

            # 2) 正常进入 LLM / 快车道流程
            if not handled_pending:
                full_reply = self.llm.chat_stream(
                    user_text,
                    cancel_event=self._turn_cancel,
                    on_token=_on_token,
                    on_tool_call=self.callbacks.on_tool_call,
                    on_tool_result=self.callbacks.on_tool_result,
                    confirm_callback=self._handle_dangerous_tool_confirm,
                )
                if self._voice_confirm_triggered is not None and not self._turn_cancel.is_set():
                    desc = str(self._voice_confirm_triggered.get("desc") or "执行该敏感操作")
                    full_reply = f"确定要{desc}吗？请说确认或取消。"
                    _emit_text(full_reply)
                    # 播报完确认提示后自动保持聆听，等待用户直接开口说“确认”或“取消”
                    continue_listening_after = True

            was_interrupted = self._turn_cancel.is_set()

            if speak_reply and self._tts is not None:
                if not was_interrupted:
                    tail = splitter.flush()
                    if tail:
                        tts_queue.put(tail)
                tts_queue.put(None)
                if tts_thread is not None:
                    tts_thread.join(timeout=30.0)
                if not was_interrupted:
                    self._player.wait_until_done(timeout=60.0)

            was_interrupted = was_interrupted or self._turn_cancel.is_set()
            if self.callbacks.on_assistant_done:
                try:
                    self.callbacks.on_assistant_done(full_reply, was_interrupted)
                except Exception:
                    pass

            if not was_interrupted and self.state != AssistantState.PAUSED:
                if continue_listening_after:
                    self._enter_listening(play_tone=False)
                else:
                    self._enter_idle(play_tone=False)
