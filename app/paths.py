"""路径定位模块：同时兼容开发环境与 PyInstaller 打包后的便携目录。"""

from __future__ import annotations

import ctypes
import os
import sys
from pathlib import Path


def get_base_dir() -> Path:
    """获取应用程序根目录（打包后为 exe 所在目录，开发环境为项目根目录）。"""
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parent.parent


def to_native_safe_path(path: Path | str) -> str:
    """将可能含中文字符的 Windows 路径转为 C++ 库（如 kaldifst/sherpa-onnx）可安全打开的纯 ASCII 路径。"""
    p = Path(path).resolve()
    s = str(p)
    if s.isascii():
        return s

    # 优先尝试使用相对于 BASE_DIR 的纯 ASCII 相对路径（最稳，不依赖磁盘是否开启 8.3 短名）
    try:
        rel = p.relative_to(BASE_DIR)
        rel_str = rel.as_posix()
        if rel_str.isascii():
            # 确保当前工作目录为 BASE_DIR
            if Path.cwd().resolve() != BASE_DIR:
                os.chdir(BASE_DIR)
            return rel_str
    except ValueError:
        pass

    # 回退使用 Windows 8.3 短路径
    try:
        buf = ctypes.create_unicode_buffer(4096)
        ret = ctypes.windll.kernel32.GetShortPathNameW(s, buf, len(buf))
        if ret > 0 and buf.value.isascii():
            return buf.value
    except Exception:
        pass

    return s


BASE_DIR: Path = get_base_dir()
BIN_DIR: Path = BASE_DIR / "bin"
LLAMA_DIR: Path = BIN_DIR / "llama"
MODELS_DIR: Path = BASE_DIR / "models"
DATA_DIR: Path = BASE_DIR / "data"

KWS_DIR: Path = MODELS_DIR / "kws"
VAD_DIR: Path = MODELS_DIR / "vad"
ASR_DIR: Path = MODELS_DIR / "asr"
TTS_DIR: Path = MODELS_DIR / "tts"
LLM_DIR: Path = MODELS_DIR / "llm"


def ensure_runtime_dirs() -> None:
    """确保所有运行时所需目录存在。"""
    for d in (BIN_DIR, LLAMA_DIR, MODELS_DIR, KWS_DIR, VAD_DIR, ASR_DIR, TTS_DIR, LLM_DIR, DATA_DIR):
        d.mkdir(parents=True, exist_ok=True)


def find_llama_server() -> Path | None:
    """查找内置的 llama-server.exe。"""
    direct = LLAMA_DIR / "llama-server.exe"
    if direct.is_file():
        return direct
    for p in LLAMA_DIR.rglob("llama-server.exe"):
        return p
    return None


def find_first_gguf(preferred_name: str = "") -> Path | None:
    """在 models/llm 中查找 GGUF 模型文件。"""
    if preferred_name:
        candidate = LLM_DIR / preferred_name
        if candidate.is_file():
            return candidate
    ggufs = sorted(LLM_DIR.glob("*.gguf"))
    return ggufs[0] if ggufs else None


def list_gguf_models() -> list[str]:
    """列出 models/llm 目录下所有可用 GGUF 模型文件名。"""
    if not LLM_DIR.exists():
        return []
    return sorted(p.name for p in LLM_DIR.glob("*.gguf"))
