"""Windows 开机自启管理（基于当前用户注册表 HKCU\\...\\Run，免管理员权限）。"""

from __future__ import annotations

import ctypes
import subprocess
import sys
import winreg
from pathlib import Path

from app.paths import BASE_DIR

RUN_KEY_PATH = r"Software\Microsoft\Windows\CurrentVersion\Run"
AUTOSTART_VALUE_NAME = "XingYuVoiceAssistant"


def build_autostart_command() -> str:
    """构造当前程序对应的 Windows 开机自启启动命令（携带 --autostart 参数）。"""
    if getattr(sys, "frozen", False):
        exe_path = Path(sys.executable).resolve()
        return f'"{exe_path}" --autostart'

    py_exe = Path(sys.executable).resolve()
    pyw_exe = py_exe.with_name("pythonw.exe")
    runner = pyw_exe if pyw_exe.is_file() else py_exe
    main_py = (BASE_DIR / "app" / "main.py").resolve()
    return f'"{runner}" "{main_py}" --autostart'


def get_autostart_command() -> str | None:
    """读取注册表中已配置的开机自启命令行；未启用则返回 None。"""
    try:
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, RUN_KEY_PATH, 0, winreg.KEY_READ) as key:
            val, _ = winreg.QueryValueEx(key, AUTOSTART_VALUE_NAME)
            text = str(val or "").strip()
            return text or None
    except FileNotFoundError:
        return None
    except OSError:
        return None


def is_autostart_enabled() -> bool:
    """检查 Windows 当前用户开机自启项是否已开启。"""
    return get_autostart_command() is not None


def set_autostart_enabled(enabled: bool) -> tuple[bool, str]:
    """开启或关闭 Windows 开机自启，返回 (是否成功, 错误信息)。"""
    try:
        with winreg.CreateKeyEx(
            winreg.HKEY_CURRENT_USER,
            RUN_KEY_PATH,
            0,
            winreg.KEY_SET_VALUE,
        ) as key:
            if enabled:
                cmd = build_autostart_command()
                winreg.SetValueEx(key, AUTOSTART_VALUE_NAME, 0, winreg.REG_SZ, cmd)
            else:
                try:
                    winreg.DeleteValue(key, AUTOSTART_VALUE_NAME)
                except FileNotFoundError:
                    pass
        return True, ""
    except OSError as exc:
        return False, str(exc)


def is_running_as_admin() -> bool:
    """检测当前进程是否已拥有 Windows 管理员权限。"""
    try:
        return bool(ctypes.windll.shell32.IsUserAnAdmin())
    except Exception:
        return False


def relaunch_as_admin(extra_args: list[str] | None = None) -> bool:
    """通过 Windows 官方 ShellExecuteW('runas') 请求以管理员身份重新启动当前程序。"""
    pass_args = [a for a in sys.argv[1:] if a != "--elevated"]
    for a in extra_args or []:
        if a not in pass_args:
            pass_args.append(a)
    if "--elevated" not in pass_args:
        pass_args.append("--elevated")

    if getattr(sys, "frozen", False):
        exe = str(Path(sys.executable).resolve())
        params = subprocess.list2cmdline(pass_args)
    else:
        py_exe = Path(sys.executable).resolve()
        pyw_exe = py_exe.with_name("pythonw.exe")
        exe = str(pyw_exe if pyw_exe.is_file() else py_exe)
        main_py = str((BASE_DIR / "app" / "main.py").resolve())
        params = subprocess.list2cmdline([main_py, *pass_args])

    try:
        ret = ctypes.windll.shell32.ShellExecuteW(
            None,
            "runas",
            exe,
            params,
            str(BASE_DIR),
            1,  # SW_SHOWNORMAL
        )
        return int(ret) > 32
    except Exception:
        return False


def sync_autostart_registry(enabled: bool) -> None:
    """启动时同步开机自启注册表路径（防止用户移动便携目录后自启路径失效）。"""
    if not enabled:
        return
    expected = build_autostart_command()
    current = get_autostart_command()
    if current != expected:
        set_autostart_enabled(True)
