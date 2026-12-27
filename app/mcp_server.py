"""星语语音助手标准 Stdio MCP Server（零额外依赖 JSON-RPC 2.0，无缝接入 Google Antigravity）。

运行方式：
  python -m app.mcp_server
  或打包版：星语语音助手.exe --mcp

特点：
1. 严格遵守 MCP Stdio 规范：stdout 仅输出 JSON-RPC 2.0 报文，所有诊断日志定向至 stderr / data/api_debug.log。
2. 握手极速（<50ms）：离线语音模型（VAD / ASR / TTS）按需懒加载。
3. 与正在运行的星语桌面端智能协同：若检测到 127.0.0.1:<local_bridge_port> 存活，自动复用已加载的 TTS 与引擎状态；
   未启动桌面端时亦可完全独立运行离线语音听写、朗读与 Windows 桌面操控工具。
"""

from __future__ import annotations

import json
import os
import sys
import threading
import time
import wave
from pathlib import Path
from typing import Any

import httpx
import numpy as np

from app import __app_name__, __version__
from app.config import AppConfig
from app.diagnostics import write_app_log
from app.downloader import ASSET_SPECS, is_asset_ready
from app.engine.antigravity_bridge import diagnose_antigravity_connection
from app.paths import BASE_DIR, ensure_runtime_dirs
from app.tools import ToolRegistry, register_antigravity_tools, register_local_tools, register_web_tools

SERVER_NAME = "xingyu-voice"
SUPPORTED_PROTOCOL_VERSIONS = ("2025-03-26", "2024-11-05")


def _log(msg: str) -> None:
    write_app_log("MCP", msg)


def _read_wav_16k_mono(wav_path: Path) -> tuple[np.ndarray, int]:
    """读取本地 PCM WAV 文件并转换为 16kHz float32 单声道数组（无需额外依赖库）。"""
    with wave.open(str(wav_path), "rb") as wf:
        n_channels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        sr = wf.getframerate()
        n_frames = wf.getnframes()
        raw = wf.readframes(n_frames)

    if sampwidth == 1:
        audio = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    elif sampwidth == 2:
        audio = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    elif sampwidth == 4:
        audio = np.frombuffer(raw, dtype=np.int32).astype(np.float32) / 2147483648.0
    else:
        raise ValueError(f"不支持的 WAV 位深: {sampwidth * 8}-bit")

    if n_channels > 1:
        audio = audio.reshape(-1, n_channels).mean(axis=1)

    if sr != 16000 and audio.size > 0:
        target_len = max(1, int(round(audio.size * 16000 / sr)))
        x_old = np.linspace(0.0, 1.0, audio.size, endpoint=False)
        x_new = np.linspace(0.0, 1.0, target_len, endpoint=False)
        audio = np.interp(x_new, x_old, audio).astype(np.float32)
        sr = 16000

    return audio.astype(np.float32, copy=False), sr


class XingyuMCPServer:
    """星语语音助手 MCP 工具提供者与 JSON-RPC 2.0 调度器。"""

    def __init__(self) -> None:
        ensure_runtime_dirs()
        os.chdir(BASE_DIR)
        self._config = AppConfig.load()
        self._registry = ToolRegistry()
        register_local_tools(self._registry)
        register_web_tools(self._registry)
        register_antigravity_tools(self._registry, lambda: self._config)

        # 独立按需懒加载组件
        self._lazy_lock = threading.Lock()
        self._asr: Any = None
        self._vad: Any = None
        self._tts: Any = None
        self._player: Any = None

    def _reload_config(self) -> AppConfig:
        self._config = AppConfig.load()
        return self._config

    def _bridge_url(self) -> str:
        port = int(getattr(self._config, "local_bridge_port", 18088) or 18088)
        return f"http://127.0.0.1:{port}"

    def _bridge_request(
        self,
        method: str,
        path: str,
        payload: dict[str, Any] | None = None,
        timeout: float = 3.0,
    ) -> dict[str, Any] | None:
        url = f"{self._bridge_url()}{path}"
        try:
            with httpx.Client(trust_env=False, timeout=timeout) as client:
                if method == "GET":
                    r = client.get(url)
                else:
                    r = client.post(url, json=payload or {})
            if r.status_code < 500:
                return r.json()
        except Exception:
            return None
        return None

    def _ensure_standalone_tts(self) -> tuple[Any, Any]:
        with self._lazy_lock:
            if self._tts is None:
                from app.engine.tts import OfflineTTSEngine

                self._tts = OfflineTTSEngine()
            if self._player is None:
                from app.engine.audio_io import AudioOutputPlayer

                self._player = AudioOutputPlayer(
                    device=self._config.audio_output_device,
                    volume=self._config.tts_volume,
                )
                self._player.start()
            return self._tts, self._player

    def _ensure_standalone_asr(self) -> Any:
        with self._lazy_lock:
            if self._asr is None:
                from app.engine.vad_asr import SenseVoiceASR

                self._asr = SenseVoiceASR(
                    language=self._config.asr_language,
                    model_type=self._config.asr_model_type,
                    precision=self._config.asr_precision,
                    hotwords=list(self._config.asr_hotwords) + list(self._config.wake_words),
                    enable_audio_enhance=self._config.asr_enable_audio_enhance,
                )
            return self._asr

    def _ensure_standalone_vad(self) -> Any:
        with self._lazy_lock:
            if self._vad is None:
                from app.engine.vad_asr import SileroVadDetector

                self._vad = SileroVadDetector(
                    threshold=self._config.vad_threshold,
                    min_silence_duration=self._config.silence_timeout_sec,
                    min_speech_duration=self._config.vad_min_speech_sec,
                )
            return self._vad

    def get_tool_definitions(self) -> list[dict[str, Any]]:
        return [
            {
                "name": "xingyu_get_status",
                "description": "获取星语语音助手当前状态、离线模型就绪情况（KWS/VAD/ASR/TTS/LLM）、ASR 配置与 Antigravity 连接诊断。",
                "inputSchema": {"type": "object", "properties": {}, "required": []},
            },
            {
                "name": "xingyu_speak",
                "description": "使用星语离线 Kokoro TTS 将一段文本合成为自然语音并通过本机扬声器播报（优先复用运行中的星语桌面客户端）。",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "text": {"type": "string", "description": "要朗读的中文或中英文文本"},
                        "speaker_id": {"type": "integer", "description": "可选音色 ID（默认使用配置音色，47 为小贝自然女声）"},
                        "speed": {"type": "number", "description": "可选语速（0.7~1.6，默认 1.08）"},
                        "interrupt": {"type": "boolean", "description": "是否打断当前正在播报的语音，默认 true"},
                    },
                    "required": ["text"],
                },
            },
            {
                "name": "xingyu_listen",
                "description": "开启本机麦克风，使用 Silero VAD + 增强离线 ASR（80Hz 滤波 + 响度归一化 + 热词纠错）聆听用户说一句话并转写为文字。",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "timeout_sec": {"type": "number", "description": "最长等待说话超时秒数，默认 12 秒"},
                        "silence_sec": {"type": "number", "description": "说完后的静音判定秒数，默认读取配置（0.65 秒）"},
                        "extra_hotwords": {
                            "type": "array",
                            "items": {"type": "string"},
                            "description": "可选，本次识别临时追加的热词或专有名词列表",
                        },
                    },
                    "required": [],
                },
            },
            {
                "name": "xingyu_transcribe_wav",
                "description": "使用星语增强离线 ASR 引擎对本地 WAV 音频文件进行高精度转写，返回文本、语言、情绪/事件与推理耗时。",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "wav_path": {"type": "string", "description": "本地 WAV 文件绝对或相对路径"},
                        "extra_hotwords": {
                            "type": "array",
                            "items": {"type": "string"},
                            "description": "可选，额外热词列表",
                        },
                    },
                    "required": ["wav_path"],
                },
            },
            {
                "name": "xingyu_list_desktop_tools",
                "description": "列出星语语音助手所有可用的 Windows 本地桌面操控与联网工具（如打开软件、QQ音乐点歌播控、调音量、查显卡/电量、备忘录、定时器、查天气）。",
                "inputSchema": {"type": "object", "properties": {}, "required": []},
            },
            {
                "name": "xingyu_desktop_tool",
                "description": "调用星语的 Windows 本地桌面操控或联网工具（如 open_application、play_music、control_volume、get_system_status、manage_notes、set_timer、get_weather、search_web）。",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "tool_name": {"type": "string", "description": "工具名称，可先通过 xingyu_list_desktop_tools 查询"},
                        "arguments": {"type": "object", "description": "传给该工具的 JSON 参数对象"},
                        "allow_dangerous": {
                            "type": "boolean",
                            "description": "仅当用户明确要求执行高危操作（关闭软件/电源控制）时才设为 true，默认 false",
                        },
                    },
                    "required": ["tool_name"],
                },
            },
            {
                "name": "xingyu_send_to_assistant",
                "description": "向当前运行中的星语桌面客户端发送文字对话，或执行控制动作（wake/pause/resume/interrupt/release_vram）。",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "text": {"type": "string", "description": "可选，发送到星语聊天框并触发回复的文本"},
                        "action": {
                            "type": "string",
                            "enum": ["wake", "pause", "resume", "interrupt", "release_vram"],
                            "description": "可选，控制动作",
                        },
                        "speak_reply": {"type": "boolean", "description": "发送文本时是否同步语音朗读，默认 true"},
                    },
                    "required": [],
                },
            },
        ]

    def call_tool(self, name: str, args: dict[str, Any]) -> tuple[str, bool]:
        """执行指定 MCP 工具，返回 (text_result, is_error)。"""
        self._reload_config()
        try:
            if name == "xingyu_get_status":
                return self._tool_get_status(), False
            if name == "xingyu_speak":
                return self._tool_speak(args)
            if name == "xingyu_listen":
                return self._tool_listen(args)
            if name == "xingyu_transcribe_wav":
                return self._tool_transcribe_wav(args)
            if name == "xingyu_list_desktop_tools":
                return self._tool_list_desktop_tools(), False
            if name == "xingyu_desktop_tool":
                return self._tool_desktop_tool(args)
            if name == "xingyu_send_to_assistant":
                return self._tool_send_to_assistant(args)
            return f"未知工具：{name}", True
        except Exception as e:
            _log(f"Tool {name} error: {e}")
            return f"执行工具 {name} 出错：{e}", True

    def _tool_get_status(self) -> str:
        bridge_health = self._bridge_request("GET", "/health", timeout=1.5)
        assets = {spec.id: is_asset_ready(spec) for spec in ASSET_SPECS}
        ag_ok, ag_rec, ag_report = diagnose_antigravity_connection(self._config)
        info = {
            "app": __app_name__,
            "version": __version__,
            "base_dir": str(BASE_DIR),
            "gui_bridge_running": bridge_health is not None,
            "gui_bridge_status": bridge_health,
            "assets_ready": assets,
            "config_summary": {
                "llm_mode": self._config.llm_mode,
                "asr_language": self._config.asr_language,
                "asr_model_type": self._config.asr_model_type,
                "asr_precision": self._config.asr_precision,
                "silence_timeout_sec": self._config.silence_timeout_sec,
                "vad_threshold": self._config.vad_threshold,
                "asr_hotwords": self._config.asr_hotwords,
                "antigravity_transport": self._config.antigravity_transport,
            },
            "antigravity_diagnostics": {
                "ok": ag_ok,
                "recommended_transport": ag_rec,
                "report": ag_report,
            },
        }
        return json.dumps(info, ensure_ascii=False, indent=2)

    def _tool_speak(self, args: dict[str, Any]) -> tuple[str, bool]:
        text = str(args.get("text") or "").strip()
        if not text:
            return "text 参数不能为空。", True

        bridge_resp = self._bridge_request(
            "POST",
            "/speak",
            {
                "text": text,
                "speaker_id": args.get("speaker_id"),
                "speed": args.get("speed"),
                "interrupt": bool(args.get("interrupt", True)),
            },
            timeout=10.0,
        )
        if bridge_resp and bridge_resp.get("ok"):
            return f"已通过运行中的星语客户端语音播报：{text[:60]}", False

        tts, player = self._ensure_standalone_tts()
        sid = self._config.tts_speaker_id if args.get("speaker_id") is None else int(args["speaker_id"])
        spd = self._config.tts_speed if args.get("speed") is None else float(args["speed"])
        if bool(args.get("interrupt", True)):
            player.interrupt()
        samples, sr = tts.synthesize(text, speaker_id=sid, speed=spd)
        if samples.size == 0:
            return "清洗后无可朗读文本。", True
        player.enqueue(samples, sr)
        player.wait_until_done(timeout=60.0)
        return f"已完成离线语音播报（{samples.size / sr:.2f}s）：{text[:60]}", False

    def _tool_listen(self, args: dict[str, Any]) -> tuple[str, bool]:
        import queue as _q

        from app.engine.audio_io import AudioInputStream, AudioSignalPreprocessor

        timeout_sec = max(2.0, min(60.0, float(args.get("timeout_sec", 12.0))))
        silence_sec = float(args.get("silence_sec", self._config.silence_timeout_sec))
        extra_hotwords = [str(w) for w in (args.get("extra_hotwords") or []) if str(w).strip()]

        vad = self._ensure_standalone_vad()
        asr = self._ensure_standalone_asr()
        vad.update_params(
            threshold=self._config.vad_threshold,
            min_silence_duration=silence_sec,
            min_speech_duration=self._config.vad_min_speech_sec,
        )
        vad.reset()

        frame_q: _q.Queue[np.ndarray] = _q.Queue(maxsize=200)
        hpf = AudioSignalPreprocessor()
        mic = AudioInputStream(
            on_audio_frame=lambda f: frame_q.put_nowait(f) if not frame_q.full() else None,
            device=self._config.audio_input_device,
        )

        captured: np.ndarray | None = None
        deadline = time.monotonic() + timeout_sec
        mic.start()
        try:
            while time.monotonic() < deadline:
                try:
                    raw = frame_q.get(timeout=0.1)
                except _q.Empty:
                    continue
                cleaned = hpf.process_frame(raw) if self._config.asr_enable_audio_enhance else raw
                _, segments = vad.accept_frame(cleaned)
                if segments:
                    captured = np.concatenate(segments) if len(segments) > 1 else segments[0]
                    break
            if captured is None:
                flushed = vad.flush()
                if flushed:
                    captured = np.concatenate(flushed) if len(flushed) > 1 else flushed[0]
        finally:
            mic.stop()

        if captured is None or captured.size < 1600:
            return json.dumps({"ok": False, "text": "", "message": "在超时时间内未检测到有效人声。"}, ensure_ascii=False), False

        res = asr.transcribe_detailed(captured, extra_hotwords=extra_hotwords)
        return json.dumps(
            {
                "ok": bool(res.text),
                "text": res.text,
                "language": res.language,
                "event": res.event,
                "emotion": res.emotion,
                "audio_sec": round(res.audio_sec, 2),
                "elapsed_ms": round(res.elapsed_ms, 1),
                "model_kind": res.model_kind,
            },
            ensure_ascii=False,
        ), False

    def _tool_transcribe_wav(self, args: dict[str, Any]) -> tuple[str, bool]:
        wav_raw = str(args.get("wav_path") or "").strip()
        if not wav_raw:
            return "wav_path 不能为空。", True
        p = Path(wav_raw)
        if not p.is_absolute():
            p = (BASE_DIR / p).resolve()
        if not p.is_file():
            return f"未找到音频文件：{p}", True

        samples, _ = _read_wav_16k_mono(p)
        asr = self._ensure_standalone_asr()
        extra_hotwords = [str(w) for w in (args.get("extra_hotwords") or []) if str(w).strip()]
        res = asr.transcribe_detailed(samples, extra_hotwords=extra_hotwords)
        return json.dumps(
            {
                "ok": bool(res.text),
                "text": res.text,
                "raw_text": res.raw_text,
                "language": res.language,
                "event": res.event,
                "emotion": res.emotion,
                "audio_sec": round(res.audio_sec, 2),
                "elapsed_ms": round(res.elapsed_ms, 1),
                "model_kind": res.model_kind,
            },
            ensure_ascii=False,
        ), False

    def _tool_list_desktop_tools(self) -> str:
        items = [
            {
                "name": t.name,
                "category": t.category,
                "dangerous": t.dangerous,
                "description": t.description,
                "parameters": t.parameters,
            }
            for t in self._registry.list_tools(
                enable_local=True,
                enable_web=self._config.enable_web_tools,
                enable_platform=False,
            )
        ]
        return json.dumps(items, ensure_ascii=False, indent=2)

    def _tool_desktop_tool(self, args: dict[str, Any]) -> tuple[str, bool]:
        tool_name = str(args.get("tool_name") or "").strip()
        tool_args = args.get("arguments") or {}
        allow_dangerous = bool(args.get("allow_dangerous", False))
        if not tool_name:
            return "tool_name 不能为空。", True

        # 优先尝试通过运行中 GUI 桥接（共享倒计时提醒播报回调）
        bridge_resp = self._bridge_request(
            "POST",
            "/tool",
            {"name": tool_name, "arguments": tool_args, "allow_dangerous": allow_dangerous},
            timeout=25.0,
        )
        if bridge_resp is not None:
            if bridge_resp.get("ok"):
                return str(bridge_resp.get("result") or ""), False
            return str(bridge_resp.get("error") or "执行失败"), True

        tool_def = self._registry.get(tool_name)
        if tool_def is None:
            return f"未找到工具：{tool_name}", True
        if tool_def.dangerous and not allow_dangerous:
            return (
                f"工具 {tool_name} 属于敏感操作（{tool_def.description}），请先征得用户同意并显式设置 allow_dangerous=true。",
                True,
            )
        res = self._registry.execute(tool_name, tool_args, confirm_dangerous=False)
        return res, False

    def _tool_send_to_assistant(self, args: dict[str, Any]) -> tuple[str, bool]:
        action = str(args.get("action") or "").strip().lower()
        text = str(args.get("text") or "").strip()
        if not action and not text:
            return "请至少提供 text 或 action 参数之一。", True

        if action:
            resp = self._bridge_request("POST", "/control", {"action": action}, timeout=5.0)
            if resp is None:
                return "未检测到正在运行的星语桌面客户端（本地桥接端口未开启）。", True
            if not resp.get("ok"):
                return str(resp.get("error") or "控制失败"), True
            if not text:
                return f"已执行控制动作 {action}，当前助手状态：{resp.get('state')}", False

        resp = self._bridge_request(
            "POST",
            "/send",
            {"text": text, "speak_reply": bool(args.get("speak_reply", True))},
            timeout=5.0,
        )
        if resp is None:
            return "未检测到正在运行的星语桌面客户端，请先启动星语语音助手。", True
        if not resp.get("ok"):
            return str(resp.get("error") or "发送失败"), True
        return f"已向星语桌面客户端发送消息：{text[:80]}", False

    def handle_jsonrpc_message(self, msg: dict[str, Any]) -> dict[str, Any] | None:
        """处理单条 JSON-RPC 2.0 请求，通知消息返回 None。"""
        method = str(msg.get("method") or "")
        req_id = msg.get("id")
        params = msg.get("params") or {}

        # Notifications (无 id) 不返回响应
        if req_id is None:
            if method == "notifications/initialized":
                _log("MCP client initialized notification received.")
            return None

        if method == "initialize":
            client_proto = str(params.get("protocolVersion") or SUPPORTED_PROTOCOL_VERSIONS[0])
            proto = client_proto if client_proto in SUPPORTED_PROTOCOL_VERSIONS else SUPPORTED_PROTOCOL_VERSIONS[0]
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "protocolVersion": proto,
                    "capabilities": {"tools": {"listChanged": False}},
                    "serverInfo": {"name": SERVER_NAME, "version": __version__},
                },
            }

        if method == "ping":
            return {"jsonrpc": "2.0", "id": req_id, "result": {}}

        if method == "tools/list":
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {"tools": self.get_tool_definitions()},
            }

        if method == "tools/call":
            t_name = str(params.get("name") or "")
            t_args = params.get("arguments") or {}
            text, is_err = self.call_tool(t_name, t_args if isinstance(t_args, dict) else {})
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "content": [{"type": "text", "text": text}],
                    "isError": is_err,
                },
            }

        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "error": {"code": -32601, "message": f"Method not found: {method}"},
        }

    def serve_stdio(self) -> int:
        """标准 MCP Stdio 循环（换行分隔 JSON-RPC 2.0，同时兼容 Content-Length 帧头）。"""
        stdin = sys.stdin.buffer
        stdout = sys.stdout.buffer
        _log("Starting Xingyu MCP Stdio Server...")

        while True:
            raw_line = stdin.readline()
            if not raw_line:
                break
            line = raw_line.strip()
            if not line:
                continue

            # 兼容 LSP/旧式 Content-Length 帧头与标准 NDJSON 帧
            if line.lower().startswith(b"content-length:"):
                try:
                    content_len = int(line.split(b":", 1)[1].strip())
                except ValueError:
                    continue
                while True:
                    hdr = stdin.readline()
                    if not hdr or hdr in (b"\r\n", b"\n"):
                        break
                payload_bytes = stdin.read(content_len)
                use_content_length = True
            else:
                payload_bytes = line
                use_content_length = False

            try:
                msg = json.loads(payload_bytes.decode("utf-8"))
            except Exception as e:
                _log(f"Invalid JSON received: {e}")
                continue

            if not isinstance(msg, dict):
                continue

            resp = self.handle_jsonrpc_message(msg)
            if resp is None:
                continue

            encoded = json.dumps(resp, ensure_ascii=False).encode("utf-8")
            if use_content_length:
                frame = f"Content-Length: {len(encoded)}\r\n\r\n".encode("ascii") + encoded
            else:
                frame = encoded + b"\n"
            stdout.write(frame)
            stdout.flush()

        if self._player is not None:
            try:
                self._player.stop()
            except Exception:
                pass
        return 0


def run_mcp_stdio() -> int:
    server = XingyuMCPServer()
    return server.serve_stdio()


if __name__ == "__main__":
    raise SystemExit(run_mcp_stdio())
