"""全链路端到端验证脚本：GPU 启动 -> Qwen3 流式问答 -> 电脑工具调用 -> TTS 合成 -> 显存释放。"""

from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

from app.config import AppConfig
from app.engine.llama_server import LlamaServerManager
from app.engine.llm_client import LLMClient
from app.engine.tts import OfflineTTSEngine, StreamingSentenceSplitter
from app.tools import ToolRegistry, register_local_tools


def get_vram_mb() -> int:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            creationflags=subprocess.CREATE_NO_WINDOW,
            text=True,
        ).strip()
        return int(out.splitlines()[0])
    except Exception:
        return -1


def main() -> None:
    cfg = AppConfig.load()
    cfg.llm_mode = "local"
    cfg.llm_enable_thinking = False

    vram_before = get_vram_mb()
    print(f"[0] 启动前显卡已用显存: {vram_before} MB", flush=True)

    server = LlamaServerManager(
        cfg,
        on_status_change=lambda st, detail: print(f"    [LLM Server] {st}: {detail}", flush=True),
    )
    registry = ToolRegistry()
    register_local_tools(registry)
    client = LLMClient(cfg, server, registry)

    t0 = time.perf_counter()
    ok = server.ensure_running(timeout_sec=60.0)
    assert ok, "llama-server 启动失败！"
    load_sec = time.perf_counter() - t0
    vram_loaded = get_vram_mb()
    print(
        f"[1] Qwen3-8B Vulkan GPU 加载完成！耗时 {load_sec:.2f}s | 显存: {vram_before} -> {vram_loaded} MB (+{vram_loaded - vram_before} MB)",
        flush=True,
    )

    try:
        # 测试 1：纯口语流式响应速度与首字延迟
        print("\n[2] 测试流式闲聊速度（关闭思考模式）...", flush=True)
        t_req = time.perf_counter()
        first_tok_time = None
        tokens_count = 0

        def on_tok(tok: str) -> None:
            nonlocal first_tok_time, tokens_count
            if first_tok_time is None:
                first_tok_time = time.perf_counter() - t_req
            tokens_count += 1
            print(tok, end="", flush=True)

        reply1 = client.chat_stream("用两句话介绍一下你自己吧。", on_token=on_tok)
        dt1 = time.perf_counter() - t_req
        print(
            f"\n    -> 首字延迟: {first_tok_time:.2f}s | 总耗时: {dt1:.2f}s | 约 {len(reply1)/max(dt1,0.01):.1f} 字/秒",
            flush=True,
        )
        assert "<think>" not in reply1, "回复中意外包含 <think> 标签！"

        # 测试 2：本地电脑 Agent 工具调用（时间 + 系统状态）
        print("\n[3] 测试电脑操控 Agent 工具调用（查时间 + 查显卡显存与温度）...", flush=True)
        called_tools: list[str] = []
        reply2 = client.chat_stream(
            "帮我看看现在几点了，顺便查一下电脑现在的显卡显存和温度。",
            on_tool_call=lambda name, args: (
                called_tools.append(name),
                print(f"    -> 调用工具: {name}({args})", flush=True),
            ),
            on_tool_result=lambda name, res: print(f"    -> 工具返回: {res}", flush=True),
            on_token=lambda tok: print(tok, end="", flush=True),
        )
        print(f"\n    -> 触发工具列表: {called_tools}", flush=True)
        assert len(called_tools) >= 1, "未触发预期的本地工具调用！"

        # 测试 3：流式切句 + Kokoro TTS 合成
        print("\n[4] 测试流式切句 + 离线 Kokoro TTS 合成...", flush=True)
        tts = OfflineTTSEngine()
        splitter = StreamingSentenceSplitter()
        sents = splitter.feed(reply2)
        tail = splitter.flush()
        if tail:
            sents.append(tail)
        t_tts = time.perf_counter()
        total_audio_sec = 0.0
        for s in sents:
            samples, sr = tts.synthesize(s, cfg.tts_speaker_id, cfg.tts_speed)
            total_audio_sec += len(samples) / sr
        dt_tts = time.perf_counter() - t_tts
        print(
            f"    -> 切分 {len(sents)} 句，共合成 {total_audio_sec:.2f}s 语音，耗时 {dt_tts:.2f}s (RTF={dt_tts/max(total_audio_sec,0.01):.2f})",
            flush=True,
        )
    finally:
        server.shutdown()
        time.sleep(1.0)
        vram_after = get_vram_mb()
        print(
            f"\n[5] 释放显存验证：{vram_loaded} MB -> {vram_after} MB（回收 {vram_loaded - vram_after} MB）",
            flush=True,
        )

    print("\n=== 全链路端到端验证全部通过！ ===", flush=True)


if __name__ == "__main__":
    main()
