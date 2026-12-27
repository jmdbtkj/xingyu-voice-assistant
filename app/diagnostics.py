"""一键导出诊断日志包（自动脱敏 API Key，收集系统信息、运行日志、最近会话与配置便于远程排错）。"""

from __future__ import annotations

import datetime
import json
import os
import platform
import subprocess
import sys
import zipfile
from pathlib import Path

import psutil

from app import __app_name__, __version__
from app.config import CONFIG_PATH
from app.engine.audio_io import list_audio_devices
from app.history import SESSIONS_FILE
from app.paths import BASE_DIR, DATA_DIR, ensure_runtime_dirs, find_llama_server, list_gguf_models

APP_LOG_FILE: Path = DATA_DIR / "api_debug.log"


def write_app_log(tag: str, message: str) -> None:
    """统一写入便携目录日志 data/api_debug.log（自动限制大小防无限膨胀）。"""
    try:
        ensure_runtime_dirs()
        if APP_LOG_FILE.exists() and APP_LOG_FILE.stat().st_size > 5 * 1024 * 1024:
            # 超过 5MB 时保留后半部分
            tail = APP_LOG_FILE.read_bytes()[-1024 * 1024 :]
            APP_LOG_FILE.write_bytes(tail)
        ts = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        with open(APP_LOG_FILE, "a", encoding="utf-8") as f:
            f.write(f"[{ts}] [{tag}] {message}\n")
    except Exception:
        pass


def _mask_secret(val: str) -> str:
    s = (val or "").strip()
    if not s:
        return ""
    if len(s) <= 8:
        return "***"
    return f"{s[:4]}***{s[-4:]}"


def _collect_system_info() -> str:
    lines = [
        f"应用名称: {__app_name__}",
        f"版本号: {__version__}",
        f"导出时间: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        f"运行模式: {'打包 EXE (frozen)' if getattr(sys, 'frozen', False) else 'Python 开发环境'}",
        f"程序根目录: {BASE_DIR}",
        f"操作系统: {platform.platform()}",
        f"Python 版本: {sys.version.splitlines()[0]}",
        f"CPU 核心数: {psutil.cpu_count(logical=True)}",
        f"内存总量: {psutil.virtual_memory().total / (1024**3):.1f} GB (已用 {psutil.virtual_memory().percent:.0f}%)",
        f"内置 llama-server: {find_llama_server()}",
        f"本地 GGUF 模型: {list_gguf_models()}",
    ]

    try:
        gpu = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,memory.used,memory.total,driver_version", "--format=csv,noheader"],
            stderr=subprocess.DEVNULL,
            creationflags=subprocess.CREATE_NO_WINDOW,
            timeout=3,
            text=True,
        ).strip()
        lines.append(f"NVIDIA 显卡: {gpu}")
    except Exception as e:
        lines.append(f"NVIDIA 显卡检测: 未检测到或失败 ({e})")

    try:
        inputs, outputs = list_audio_devices()
        lines.append(f"麦克风设备 ({len(inputs)}): {[f'{d.index}:{d.name}' for d in inputs]}")
        lines.append(f"扬声器设备 ({len(outputs)}): {[f'{d.index}:{d.name}' for d in outputs]}")
    except Exception as e:
        lines.append(f"音频设备枚举失败: {e}")

    qt_vars = {k: v for k, v in os.environ.items() if k.upper().startswith(("QT_", "QML", "_MEI"))}
    lines.append(f"关键环境变量: {json.dumps(qt_vars, ensure_ascii=False)}")
    return "\n".join(lines) + "\n"


def _collect_sanitized_config() -> str:
    if not CONFIG_PATH.is_file():
        return "{}"
    try:
        data = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
        for secret_key in ("api_key", "antigravity_csrf_token"):
            if secret_key in data:
                data[secret_key] = _mask_secret(str(data[secret_key]))
        return json.dumps(data, ensure_ascii=False, indent=2)
    except Exception as e:
        return json.dumps({"error": f"读取配置失败: {e}"}, ensure_ascii=False)


def _collect_recent_sessions() -> str:
    if not SESSIONS_FILE.is_file():
        return "[]"
    try:
        sessions = json.loads(SESSIONS_FILE.read_text(encoding="utf-8"))
        trimmed = []
        for s in sessions[:3]:
            trimmed.append(
                {
                    "id": s.get("id"),
                    "title": s.get("title"),
                    "updated_at": s.get("updated_at"),
                    "messages": (s.get("messages") or [])[-30:],
                }
            )
        return json.dumps(trimmed, ensure_ascii=False, indent=2)
    except Exception as e:
        return json.dumps({"error": f"读取会话失败: {e}"}, ensure_ascii=False)


def export_diagnostic_bundle(output_path: Path | None = None) -> Path:
    """导出完整诊断日志 .zip 压缩包（默认保存到桌面），返回生成的 zip 路径。"""
    ensure_runtime_dirs()
    ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    if output_path is None:
        desktop = Path.home() / "Desktop"
        target_dir = desktop if desktop.exists() else DATA_DIR
        output_path = target_dir / f"星语助手诊断日志_{ts}.zip"
    else:
        output_path.parent.mkdir(parents=True, exist_ok=True)

    with zipfile.ZipFile(output_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("system_info.txt", _collect_system_info().encode("utf-8"))
        zf.writestr("config_sanitized.json", _collect_sanitized_config().encode("utf-8"))
        zf.writestr("sessions_recent.json", _collect_recent_sessions().encode("utf-8"))
        if APP_LOG_FILE.is_file():
            zf.write(APP_LOG_FILE, arcname="api_debug.log")
        else:
            zf.writestr("api_debug.log", "（当前暂无运行日志）\n".encode("utf-8"))

        llama_log = DATA_DIR / "llama_server.log"
        if llama_log.is_file():
            zf.write(llama_log, arcname="llama_server.log")

    return output_path
