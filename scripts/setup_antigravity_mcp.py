"""辅助脚本：一键生成/同步 Antigravity MCP 配置（直连 Python，避免 cmd.exe 中文路径编码问题）。"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def build_mcp_config_dict() -> dict:
    venv_py = ROOT / ".venv" / "Scripts" / "python.exe"
    exe_path = ROOT / "dist" / "星语语音助手" / "星语语音助手.exe"

    if venv_py.is_file():
        entry = {
            "command": str(venv_py),
            "args": ["-m", "app.mcp_server"],
            "env": {
                "PYTHONPATH": str(ROOT),
                "PYTHONUTF8": "1",
                "PYTHONIOENCODING": "utf-8",
            },
        }
    elif exe_path.is_file():
        entry = {
            "command": str(exe_path),
            "args": ["--mcp"],
        }
    else:
        entry = {
            "command": sys.executable,
            "args": ["-m", "app.mcp_server"],
            "env": {
                "PYTHONPATH": str(ROOT),
                "PYTHONUTF8": "1",
                "PYTHONIOENCODING": "utf-8",
            },
        }
    return {"mcpServers": {"xingyu-voice": entry}}


def main() -> int:
    cfg = build_mcp_config_dict()
    plugin_mcp = ROOT / ".agents" / "plugins" / "xingyu-voice" / "mcp_config.json"
    plugin_mcp.parent.mkdir(parents=True, exist_ok=True)
    plugin_mcp.write_text(json.dumps(cfg, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print("已同步更新工作区 Antigravity 插件 MCP 配置：")
    print(f"  {plugin_mcp}\n")
    print("如需全局启用（在所有 Antigravity 对话中生效），可将以下配置合并到 ~/.gemini/config/mcp_config.json：")
    print(json.dumps(cfg, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
