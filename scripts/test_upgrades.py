"""综合自动化验证脚本：测试音频前处理 DSP、延迟对齐回声抑制、ASR 热词/标签过滤、快速指令快车道、流式切句、Antigravity 桥接协议与 MCP Stdio 端到端交互。"""

from __future__ import annotations

import json
import math
import subprocess
import sys
import tempfile
import threading
import time
import wave
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.config import AppConfig
from app.engine.antigravity_bridge import (
    AntigravityBridge,
    ConversationServiceClient,
    parse_agy_stream_json_line,
)
from app.engine.audio_io import (
    AdaptiveEchoSuppressor,
    AudioSignalPreprocessor,
    prepare_speech_for_asr,
)
from app.engine.llm_client import decide_direct_local_action, decide_direct_music_action
from app.engine.tts import StreamingSentenceSplitter
from app.engine.vad_asr import ASRPostProcessor, parse_sensevoice_output
from app.mcp_server import _read_wav_16k_mono
from app.tools import ToolRegistry, register_antigravity_tools, register_local_tools


def test_audio_dsp_and_echo() -> None:
    # 1) 验证 80Hz 高通滤波：强衰减直流 + 30Hz 嗡声，保留 500Hz 人声基频
    sr = 16000
    t = np.arange(sr, dtype=np.float32) / sr
    dc_plus_hum = 0.4 + 0.3 * np.sin(2 * math.pi * 25.0 * t).astype(np.float32)
    voice_500 = 0.25 * np.sin(2 * math.pi * 500.0 * t).astype(np.float32)

    hpf = AudioSignalPreprocessor(cutoff_hz=80.0, sample_rate=sr)
    # 分帧处理验证状态连续性
    chunks = [hpf.process_frame(dc_plus_hum[i : i + 512]) for i in range(0, sr, 512)]
    hum_out = np.concatenate(chunks)[4000:]  # 稳态段
    assert abs(float(np.mean(hum_out))) < 0.01, f"直流偏置未清除: mean={np.mean(hum_out)}"
    hum_rms_in = float(np.sqrt(np.mean((dc_plus_hum[4000:] - 0.4) ** 2)))
    hum_rms_out = float(np.sqrt(np.mean(hum_out ** 2)))
    assert hum_rms_out < hum_rms_in * 0.45, f"25Hz 嗡声衰减不足: {hum_rms_out} vs {hum_rms_in}"

    hpf.reset()
    v_out = hpf.process_frame(voice_500)[4000:]
    v_rms_in = float(np.sqrt(np.mean(voice_500[4000:] ** 2)))
    v_rms_out = float(np.sqrt(np.mean(v_out ** 2)))
    assert v_rms_out > v_rms_in * 0.92, f"500Hz 人声被过度衰减: {v_rms_out} vs {v_rms_in}"

    # 2) 验证静音过滤 + 轻声人声 AGC 归一化 + 首尾保护静音
    tiny_noise = (np.random.default_rng(42).normal(0, 0.0008, 8000)).astype(np.float32)
    _, rms_n, valid_n = prepare_speech_for_asr(tiny_noise, enable_enhance=True)
    assert not valid_n, f"极低噪点不应通过有效语音门槛: rms={rms_n}"

    quiet_speech = 0.015 * np.sin(2 * math.pi * 440.0 * np.arange(8000, dtype=np.float32) / sr)
    enhanced, rms_q, valid_q = prepare_speech_for_asr(quiet_speech, enable_enhance=True)
    assert valid_q, "正常轻声语音应通过有效门槛"
    assert enhanced.size == 8000 + int(sr * 0.06) + int(sr * 0.08), "首尾静音保护长度不符"
    mid = enhanced[int(sr * 0.06) : int(sr * 0.06) + 8000]
    enh_rms = float(np.sqrt(np.mean(mid ** 2)))
    assert enh_rms > rms_q * 3.0 and float(np.max(np.abs(enhanced))) <= 0.97, f"AGC 异常: {enh_rms}"

    # 3) 验证延迟对齐全帧回声抑制（模拟 16ms=256 采样点声学延迟 + 0.7 耦合衰减）
    echo = AdaptiveEchoSuppressor()
    rng = np.random.default_rng(123)
    speaker_sig = rng.normal(0, 0.25, 4096).astype(np.float32)
    delay = 256
    for i in range(0, 3584, 512):
        ref_chunk = speaker_sig[i : i + 512]
        echo.push_playback_ref(ref_chunk, sr)
        if i >= 512:
            mic_chunk = 0.7 * speaker_sig[i - delay : i - delay + 512]
            cleaned, mic_rms, ref_rms = echo.process_mic_frame(mic_chunk)
            assert cleaned.size == 512
    # 稳态帧残余回声能量应显著低于原始输入（且后半帧 256:512 也被有效抑制）
    tail_in_rms = float(np.sqrt(np.mean(mic_chunk[256:] ** 2)))
    tail_out_rms = float(np.sqrt(np.mean(cleaned[256:] ** 2)))
    assert tail_out_rms < tail_in_rms * 0.45, f"后半帧回声抑制失败: {tail_out_rms:.4f} vs {tail_in_rms:.4f}"
    print("[PASS] Audio DSP (80Hz HPF / AGC / Pad) & Delay-Aligned Full-Frame Echo Suppressor")


def test_asr_postprocessor_and_hotwords() -> None:
    # 1) SenseVoice 标签解析与非人声拦截
    post = ASRPostProcessor(hotwords=["星语助手", "贾维斯", "Antigravity", "克劳德=Claude"])
    cleaned, lang, ev, emo = parse_sensevoice_output("<|zh|><|NEUTRAL|><|Speech|><|withitn|>打开扣扣音乐")
    assert (cleaned, lang, ev, emo) == ("打开扣扣音乐", "zh", "Speech", "NEUTRAL")

    out_nospeech, *_ = post.process("<|nospeech|><|EMO_UNKNOWN|><|BGM|>嗯")
    assert out_nospeech == "", f"nospeech 未过滤: {out_nospeech!r}"

    out_bgm, *_ = post.process("<|zh|><|NEUTRAL|><|BGM|>啊")
    assert out_bgm == "", f"短 BGM 幻觉未过滤: {out_bgm!r}"

    # 2) 精确领域映射 + 拼音同音热词纠错
    out_qq, *_ = post.process("<|zh|><|NEUTRAL|><|Speech|>打开扣扣音乐播放晴天")
    assert "QQ音乐" in out_qq, f"QQ音乐纠错失败: {out_qq!r}"

    out_py, *_ = post.process("<|zh|><|NEUTRAL|><|Speech|>你好星宇助手，帮我叫一下假维斯，再查一下克劳德")
    assert "星语助手" in out_py, f"拼音热词纠错失败: {out_py!r}"
    assert "贾维斯" in out_py, f"拼音热词纠错失败: {out_py!r}"
    assert "Claude" in out_py, f"显式映射纠错失败: {out_py!r}"

    # 3) 不误伤正常日常语句
    out_normal, *_ = post.process("<|zh|><|NEUTRAL|><|Speech|>今天天气不错，我想去公园散步。")
    assert out_normal == "今天天气不错，我想去公园散步。", f"日常句子被误改: {out_normal!r}"
    print("[PASS] ASR PostProcessor (SenseVoice Tags / Hallucination Filter / Pinyin Hotwords)")


def test_fastpath_and_splitter() -> None:
    assert decide_direct_music_action("暂停音乐") == ("play_music", {"action": "pause", "app_name": "QQ音乐"})
    assert decide_direct_local_action("现在几点了？") == ("get_current_time", {})
    assert decide_direct_local_action("把音量调到 35") == ("control_volume", {"action": "set", "level": 35})
    assert decide_direct_local_action("小星，声音大一点") == ("control_volume", {"action": "up"})
    assert decide_direct_local_action("静音") == ("control_volume", {"action": "mute"})
    assert decide_direct_local_action("帮我写一段Python代码") is None

    # 流式切句：首句低延迟切分 + 无标点长句安全切分
    sp = StreamingSentenceSplitter(min_first_chars=5, soft_split_chars=16, max_chunk_chars=30)
    assert sp.feed("好的，") == [], "过短 2 字不应单独切分"
    sp2 = StreamingSentenceSplitter(min_first_chars=5, soft_split_chars=16, max_chunk_chars=30)
    s1 = sp2.feed("好的没问题，")
    assert s1 == ["好的没问题，"], f"首句切分延迟: {s1}"
    s2 = sp2.feed("这是一段完全没有标点符号但是很长很长用来测试强制流式切句的文本内容")
    assert len(s2) >= 1, f"无标点长句未能及时切出: {s2}"
    print("[PASS] Tier-1 Fast-Path Local Commands & Low-Latency StreamingSentenceSplitter")


def test_antigravity_stream_parser_and_conv_service() -> None:
    # 1) 测试 agy --output-format stream-json 事件解析
    ev1 = parse_agy_stream_json_line(
        json.dumps(
            {
                "event": "step_update",
                "step_update": {
                    "conversation_id": "conv-abc-123",
                    "step_index": 1,
                    "state": "ACTIVE",
                    "step_type": "agent_response",
                    "text_delta": "你好，这是 Antigravity！",
                },
            }
        )
    )
    assert ev1["conversation_id"] == "conv-abc-123"
    assert ev1["text_delta"] == "你好，这是 Antigravity！"

    ev2 = parse_agy_stream_json_line(
        json.dumps(
            {
                "event": "step_update",
                "step_update": {
                    "step_type": "tool_call",
                    "tool_name": "run_command",
                    "args": {"cmd": "pytest"},
                },
            }
        )
    )
    assert ev2["tool_call"] == ("run_command", {"cmd": "pytest"})

    # 2) 用本地 Mock HTTP Server 端到端验证 ConversationServiceClient 与 Antigravity 平台工具
    recorded_headers: dict[str, str] = {}

    class _MockLS(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length") or 0)
            body = json.loads(self.rfile.read(length).decode("utf-8")) if length else {}
            recorded_headers["connect"] = self.headers.get("Connect-Protocol-Version", "")
            recorded_headers["csrf"] = self.headers.get("x-antigravity-csrf-token", "")
            if self.path.endswith("/CreateConversation"):
                resp = {
                    "conversation": {
                        "id": "mock-conv-999",
                        "annotations": {"title": body.get("title", "测试")},
                        "state": {"runState": "RUN_STATE_IDLE", "summary": "已完成任务分析"},
                    }
                }
            elif self.path.endswith("/ListConversations"):
                resp = {
                    "conversations": [
                        {
                            "id": "mock-conv-999",
                            "annotations": {"title": "语音派发测试"},
                            "state": {"runState": "RUN_STATE_IDLE", "summary": "测试完成"},
                        }
                    ]
                }
            elif self.path.endswith("/GetConversation"):
                resp = {
                    "conversation": {
                        "id": body.get("conversationId", "mock-conv-999"),
                        "annotations": {"title": "语音派发测试"},
                        "state": {"runState": "RUN_STATE_IDLE", "summary": "全部测试通过"},
                    }
                }
            else:
                self.send_response(404)
                self.end_headers()
                return
            raw = json.dumps(resp, ensure_ascii=False).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

    srv = HTTPServer(("127.0.0.1", 0), _MockLS)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        cfg = AppConfig()
        cfg.llm_mode = "antigravity"
        cfg.antigravity_transport = "conversation_service"
        cfg.antigravity_ls_address = f"127.0.0.1:{port}"
        cfg.antigravity_csrf_token = "test-csrf-secret"

        client = ConversationServiceClient.from_config(cfg)
        ok, msg = client.check_connectivity()
        assert ok, f"Mock LS 连接失败: {msg}"
        assert recorded_headers["connect"] == "1"
        assert recorded_headers["csrf"] == "test-csrf-secret"

        bridge = AntigravityBridge(cfg)
        tokens: list[str] = []
        reply = bridge.chat_stream("请帮我分析一下代码", on_token=tokens.append)
        assert "已完成任务分析" in reply and "".join(tokens) == reply

        reg = ToolRegistry()
        register_local_tools(reg)
        register_antigravity_tools(reg, lambda: cfg)
        res_list = reg.execute("antigravity_list_conversations", {"limit": 3}, confirm_dangerous=False)
        assert "语音派发测试" in res_list
        res_check = reg.execute("antigravity_check_conversation", {"conversation_id": "mock-conv-999"}, confirm_dangerous=False)
        assert "全部测试通过" in res_check
    finally:
        srv.shutdown()
        srv.server_close()
    print("[PASS] Antigravity Bridge (stream-json parser + ConversationService Connect HTTP+JSON + Tools)")


def test_mcp_server_stdio_e2e() -> None:
    # 1) 验证 WAV 16kHz 读取重采样工具
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tf:
        wav_path = Path(tf.name)
    try:
        with wave.open(str(wav_path), "wb") as wf:
            wf.setnchannels(2)
            wf.setsampwidth(2)
            wf.setframerate(48000)
            sig = (np.sin(2 * np.pi * 440.0 * np.arange(4800) / 48000.0) * 16000).astype(np.int16)
            stereo = np.column_stack((sig, sig)).reshape(-1)
            wf.writeframes(stereo.tobytes())
        audio, sr = _read_wav_16k_mono(wav_path)
        assert sr == 16000 and abs(audio.size - 1600) <= 2
    finally:
        wav_path.unlink(missing_ok=True)

    # 2) 子进程端到端验证 MCP Stdio JSON-RPC 2.0 协议（initialize -> tools/list -> tools/call）
    proc = subprocess.Popen(
        [sys.executable, "-m", "app.mcp_server"],
        cwd=str(ROOT),
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
    )
    assert proc.stdin and proc.stdout
    try:
        def rpc(obj: dict[str, Any]) -> dict[str, Any]:
            proc.stdin.write(json.dumps(obj, ensure_ascii=False) + "\n")
            proc.stdin.flush()
            line = proc.stdout.readline()
            assert line, f"MCP Server 未返回响应, stderr={proc.stderr.read() if proc.stderr else ''}"
            return json.loads(line)

        t0 = time.perf_counter()
        r_init = rpc({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2025-03-26"}})
        init_ms = (time.perf_counter() - t0) * 1000.0
        assert r_init["result"]["serverInfo"]["name"] == "xingyu-voice"
        assert r_init["result"]["protocolVersion"] == "2025-03-26"

        proc.stdin.write(json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized"}) + "\n")
        proc.stdin.flush()

        r_list = rpc({"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}})
        tool_names = {t["name"] for t in r_list["result"]["tools"]}
        expected = {
            "xingyu_get_status",
            "xingyu_speak",
            "xingyu_listen",
            "xingyu_transcribe_wav",
            "xingyu_list_desktop_tools",
            "xingyu_desktop_tool",
            "xingyu_send_to_assistant",
        }
        assert expected.issubset(tool_names), f"MCP 工具缺失: {expected - tool_names}"

        r_status = rpc({"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "xingyu_get_status", "arguments": {}}})
        assert not r_status["result"]["isError"]
        status_json = json.loads(r_status["result"]["content"][0]["text"])
        assert status_json["app"] == "星语语音助手"

        r_time = rpc(
            {
                "jsonrpc": "2.0",
                "id": 4,
                "method": "tools/call",
                "params": {"name": "xingyu_desktop_tool", "arguments": {"tool_name": "get_current_time", "arguments": {}}},
            }
        )
        assert not r_time["result"]["isError"]
        assert "年" in r_time["result"]["content"][0]["text"]

        # 验证高危工具默认安全拦截
        r_danger = rpc(
            {
                "jsonrpc": "2.0",
                "id": 5,
                "method": "tools/call",
                "params": {"name": "xingyu_desktop_tool", "arguments": {"tool_name": "close_application", "arguments": {"app_name": "notepad"}}},
            }
        )
        assert r_danger["result"]["isError"] and "allow_dangerous" in r_danger["result"]["content"][0]["text"]
    finally:
        proc.stdin.close()
        proc.wait(timeout=5.0)

    # 3) 验证 .agents/plugins/xingyu-voice/mcp_config.json 中配置的真实 MCP 启动项 + run_mcp.bat
    import os

    mcp_cfg = json.loads(
        (ROOT / ".agents" / "plugins" / "xingyu-voice" / "mcp_config.json").read_text(encoding="utf-8")
    )
    srv_cfg = mcp_cfg["mcpServers"]["xingyu-voice"]
    env = os.environ.copy()
    env.update(srv_cfg.get("env") or {})
    proc2 = subprocess.Popen(
        [srv_cfg["command"], *(srv_cfg.get("args") or [])],
        cwd=str(Path.home()),  # 刻意从非项目目录启动，验证 PYTHONPATH 与 os.chdir(BASE_DIR) 正常生效
        env=env,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
    )
    assert proc2.stdin and proc2.stdout
    try:
        proc2.stdin.write(json.dumps({"jsonrpc": "2.0", "id": 10, "method": "ping", "params": {}}) + "\n")
        proc2.stdin.flush()
        pong_line = proc2.stdout.readline()
        assert pong_line, f"mcp_config.json 启动未返回 ping 响应, stderr={proc2.stderr.read() if proc2.stderr else ''}"
        pong = json.loads(pong_line)
        assert pong["id"] == 10 and "result" in pong
    finally:
        proc2.stdin.close()
        proc2.wait(timeout=5.0)

    run_mcp_bat = ROOT / "scripts" / "run_mcp.bat"
    proc3 = subprocess.Popen(
        ["cmd.exe", "/c", str(run_mcp_bat)],
        cwd=str(ROOT),
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
    )
    assert proc3.stdin and proc3.stdout
    try:
        proc3.stdin.write(json.dumps({"jsonrpc": "2.0", "id": 11, "method": "ping", "params": {}}) + "\n")
        proc3.stdin.flush()
        pong_line2 = proc3.stdout.readline()
        assert pong_line2, f"run_mcp.bat 未返回 ping 响应, stderr={proc3.stderr.read() if proc3.stderr else ''}"
        pong2 = json.loads(pong_line2)
        assert pong2["id"] == 11 and "result" in pong2
    finally:
        proc3.stdin.close()
        proc3.wait(timeout=5.0)

    print(f"[PASS] MCP Stdio Server E2E, mcp_config.json & run_mcp.bat (initialize={init_ms:.1f}ms, 7 tools, safety gate verified)")


def test_local_bridge_and_imports() -> None:
    import httpx
    from app.engine.local_bridge import LocalAssistantBridge
    import app.ui.main_window  # noqa: F401
    import app.ui.settings_dialog  # noqa: F401

    class _DummyState:
        value = "idle"

    class _DummyEngine:
        def __init__(self) -> None:
            self.config = AppConfig()
            self.tools = ToolRegistry()
            register_local_tools(self.tools)
            self.state = _DummyState()
            self.spoken: list[str] = []

        def get_runtime_status(self) -> dict[str, Any]:
            return {"ok": True, "state": self.state.value, "voice_ready": True}

        def speak_external_text(self, text: str, **kwargs: Any) -> tuple[bool, str]:
            self.spoken.append(text)
            return True, "ok"

        def send_text_message(self, text: str, speak_reply: bool = True) -> None:
            pass

    eng = _DummyEngine()
    bridge = LocalAssistantBridge(eng, port=18189)
    assert bridge.start(), "LocalAssistantBridge 启动失败"
    try:
        with httpx.Client(trust_env=False, timeout=5.0) as cli:
            r1 = cli.get("http://127.0.0.1:18189/health")
            assert r1.status_code == 200 and r1.json()["ok"] is True
            r2 = cli.post("http://127.0.0.1:18189/speak", json={"text": "测试桥接播报"})
            assert r2.status_code == 200 and eng.spoken == ["测试桥接播报"]
            r3 = cli.post("http://127.0.0.1:18189/tool", json={"name": "get_current_time", "arguments": {}})
            assert r3.status_code == 200 and r3.json()["ok"] is True
            r4 = cli.post("http://127.0.0.1:18189/tool", json={"name": "close_application", "arguments": {"app_name": "notepad"}})
            assert r4.status_code == 403
    finally:
        bridge.stop()
    print("[PASS] LocalAssistantBridge HTTP Endpoints & UI/Engine Module Imports")


def main() -> None:
    test_audio_dsp_and_echo()
    test_asr_postprocessor_and_hotwords()
    test_fastpath_and_splitter()
    test_antigravity_stream_parser_and_conv_service()
    test_mcp_server_stdio_e2e()
    test_local_bridge_and_imports()
    print("\n=== 全部升级与双向连接验证测试通过！ ===")


if __name__ == "__main__":
    main()
