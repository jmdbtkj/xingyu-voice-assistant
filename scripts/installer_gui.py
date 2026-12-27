"""星语离线语音助手 · 单文件 Windows 图形化安装向导（免管理员权限，支持快捷方式、注册表卸载项与 Antigravity MCP 配置生成）。"""

from __future__ import annotations

import argparse
import ctypes
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import winreg
import zipfile
from pathlib import Path
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

APP_NAME = "星语语音助手"
APP_DISPLAY_NAME = "星语离线语音助手"
APP_VERSION = "1.1.0"
APP_PUBLISHER = "XingYu Voice Assistant"
TARGET_EXE_NAME = "星语语音助手.exe"
UNINSTALL_REG_KEY = r"Software\Microsoft\Windows\CurrentVersion\Uninstall\XingYuVoiceAssistant"
RUN_REG_KEY = r"Software\Microsoft\Windows\CurrentVersion\Run"
AUTOSTART_VALUE_NAME = "XingYuVoiceAssistant"

FEATURE_HIGHLIGHTS = (
    "• 本地极致轻量 Qwen3-0.6B + 外部 API 双模式：仅约 397MB 超小离线模型，同时支持接入外部 OpenAI 兼容 API\n"
    "• Antigravity 双向协同：支持语音派发/查询平台任务，并内置零依赖标准 MCP Server (--mcp) 与本地协同桥接\n"
    "• 高精度低延迟语音：80Hz 去底噪 + 响度归一化 + 延迟对齐回声抑制 + 0.65s 快速端点 + 高频本地指令直达快车道\n"
    "• 首次启动自动引导下载离线模型；覆盖安装到已有目录时自动保留原有模型、配置与聊天记录"
)


def _get_payload_zip() -> Path:
    if getattr(sys, "frozen", False) and hasattr(sys, "_MEIPASS"):
        return Path(sys._MEIPASS) / "installer_payload.zip"
    return Path(__file__).resolve().parent.parent / "build" / "installer_payload.zip"


def _default_install_dir() -> Path:
    # 优先使用空间更充裕且无需 UAC 的目录
    local_app = Path(os.environ.get("LOCALAPPDATA") or (Path.home() / "AppData" / "Local"))
    d_drive = Path("D:/")
    if d_drive.exists():
        candidate = d_drive / APP_NAME
        try:
            if candidate.exists() or os.access(str(d_drive), os.W_OK):
                return candidate
        except OSError:
            pass
    return local_app / "Programs" / APP_NAME


def _stop_running_app() -> None:
    for proc_name in ("星语语音助手.exe", "llama-server.exe"):
        try:
            subprocess.run(
                ["taskkill", "/F", "/IM", proc_name],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                creationflags=subprocess.CREATE_NO_WINDOW,
                timeout=4,
            )
        except Exception:
            pass
    time.sleep(0.5)


def _run_ps1_script(script_body: str, timeout: float = 20.0) -> tuple[bool, str]:
    """将 PowerShell 脚本写入带 UTF-8 BOM 的临时文件执行，彻底避免中文路径乱码。"""
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(mode="wb", suffix=".ps1", delete=False) as tf:
            tmp_path = Path(tf.name)
            tf.write(b"\xef\xbb\xbf" + script_body.encode("utf-8"))
        proc = subprocess.run(
            [
                "powershell.exe",
                "-NoProfile",
                "-ExecutionPolicy",
                "Bypass",
                "-WindowStyle",
                "Hidden",
                "-File",
                str(tmp_path),
            ],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="ignore",
            creationflags=subprocess.CREATE_NO_WINDOW,
            timeout=timeout,
        )
        if proc.returncode != 0:
            return False, (proc.stderr or proc.stdout or f"exit={proc.returncode}").strip()
        return True, ""
    except Exception as e:
        return False, str(e)
    finally:
        if tmp_path is not None:
            try:
                tmp_path.unlink(missing_ok=True)
            except OSError:
                pass


def _ps_quote(s: str) -> str:
    return "'" + s.replace("'", "''") + "'"


def _create_shortcut(
    lnk_path: Path,
    target_path: str,
    arguments: str = "",
    working_dir: str = "",
    icon_location: str = "",
    description: str = "",
) -> tuple[bool, str]:
    lnk_path.parent.mkdir(parents=True, exist_ok=True)
    ps = "\n".join(
        [
            "$ws = New-Object -ComObject WScript.Shell",
            f"$sc = $ws.CreateShortcut({_ps_quote(str(lnk_path))})",
            f"$sc.TargetPath = {_ps_quote(target_path)}",
            f"$sc.Arguments = {_ps_quote(arguments)}",
            f"$sc.WorkingDirectory = {_ps_quote(working_dir)}",
            f"$sc.Description = {_ps_quote(description)}",
            f"$sc.IconLocation = {_ps_quote(icon_location)}" if icon_location else "",
            "$sc.Save()",
        ]
    )
    return _run_ps1_script(ps)


def _write_uninstaller(install_dir: Path) -> Path:
    """在安装目录生成带图形确认对话框的 UTF-8 BOM PowerShell 卸载脚本。"""
    uninst_ps1 = install_dir / "uninstall.ps1"
    desktop_lnk = Path.home() / "Desktop" / f"{APP_NAME}.lnk"
    start_menu_dir = (
        Path(os.environ.get("APPDATA") or (Path.home() / "AppData" / "Roaming"))
        / "Microsoft"
        / "Windows"
        / "Start Menu"
        / "Programs"
        / APP_NAME
    )

    script = f"""# 星语语音助手卸载向导
Add-Type -AssemblyName System.Windows.Forms
$title = '卸载 {APP_DISPLAY_NAME}'
$confirm = [System.Windows.Forms.MessageBox]::Show(
    "确定要卸载 {APP_DISPLAY_NAME} 吗？`n`n安装目录：{_ps_quote(str(install_dir)).strip("'")}",
    $title,
    [System.Windows.Forms.MessageBoxButtons]::YesNo,
    [System.Windows.Forms.MessageBoxIcon]::Question
)
if ($confirm -ne [System.Windows.Forms.DialogResult]::Yes) {{ exit 0 }}

$keepData = [System.Windows.Forms.MessageBox]::Show(
    "是否保留已下载的离线模型 (models/bin) 与聊天记录/配置 (data)？`n`n选择「是」将仅卸载程序本体，保留模型与配置；`n选择「否」将彻底删除整个安装目录。",
    $title,
    [System.Windows.Forms.MessageBoxButtons]::YesNo,
    [System.Windows.Forms.MessageBoxIcon]::Information
)

foreach ($p in @('星语语音助手', 'llama-server')) {{
    Get-Process -Name $p -ErrorAction SilentlyContinue | Stop-Process -Force -ErrorAction SilentlyContinue
}}
Start-Sleep -Milliseconds 600

Remove-Item -LiteralPath {_ps_quote(str(desktop_lnk))} -Force -ErrorAction SilentlyContinue
Remove-Item -LiteralPath {_ps_quote(str(start_menu_dir))} -Recurse -Force -ErrorAction SilentlyContinue
Remove-Item -Path 'HKCU:\\{UNINSTALL_REG_KEY}' -Recurse -Force -ErrorAction SilentlyContinue
Remove-ItemProperty -Path 'HKCU:\\{RUN_REG_KEY}' -Name '{AUTOSTART_VALUE_NAME}' -ErrorAction SilentlyContinue

$installDir = {_ps_quote(str(install_dir))}
if ($keepData -eq [System.Windows.Forms.DialogResult]::Yes) {{
    Get-ChildItem -LiteralPath $installDir -Force -ErrorAction SilentlyContinue | Where-Object {{
        $_.Name -notin @('models', 'bin', 'data')
    }} | ForEach-Object {{
        Remove-Item -LiteralPath $_.FullName -Recurse -Force -ErrorAction SilentlyContinue
    }}
    [System.Windows.Forms.MessageBox]::Show("已完成卸载，模型与个人配置已保留在原目录。", $title)
}} else {{
    # 通过延迟子进程删除自身所在目录
    $delCmd = "Start-Sleep -Seconds 1; Remove-Item -LiteralPath " + {_ps_quote(str(install_dir))} + " -Recurse -Force -ErrorAction SilentlyContinue"
    Start-Process powershell.exe -WindowStyle Hidden -ArgumentList @('-NoProfile','-ExecutionPolicy','Bypass','-Command', $delCmd)
    [System.Windows.Forms.MessageBox]::Show("已完成 {APP_DISPLAY_NAME} 的完全卸载。", $title)
}}
"""
    uninst_ps1.write_bytes(b"\xef\xbb\xbf" + script.encode("utf-8"))
    return uninst_ps1


def _write_antigravity_mcp_config(install_dir: Path) -> Path:
    """在安装目录生成开箱即用的 Antigravity MCP 配置（直连打包态 星语语音助手.exe --mcp）。"""
    exe_path = install_dir / TARGET_EXE_NAME
    mcp_cfg = {
        "mcpServers": {
            "xingyu-voice": {
                "command": str(exe_path),
                "args": ["--mcp"],
            }
        }
    }
    out_file = install_dir / "antigravity_mcp_config.json"
    out_file.write_text(json.dumps(mcp_cfg, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    # 同步更新随包附带的 Antigravity 插件目录中的 mcp_config.json
    plugin_mcp = install_dir / "antigravity_plugin" / "xingyu-voice" / "mcp_config.json"
    if plugin_mcp.parent.exists():
        plugin_mcp.write_text(json.dumps(mcp_cfg, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return out_file


def _register_uninstall_entry(install_dir: Path, uninst_ps1: Path, total_kb: int) -> None:
    exe_path = install_dir / TARGET_EXE_NAME
    uninst_cmd = f'powershell.exe -NoProfile -ExecutionPolicy Bypass -WindowStyle Hidden -File "{uninst_ps1}"'
    with winreg.CreateKeyEx(
        winreg.HKEY_CURRENT_USER, UNINSTALL_REG_KEY, 0, winreg.KEY_SET_VALUE
    ) as key:
        winreg.SetValueEx(key, "DisplayName", 0, winreg.REG_SZ, f"{APP_DISPLAY_NAME} {APP_VERSION}")
        winreg.SetValueEx(key, "DisplayVersion", 0, winreg.REG_SZ, APP_VERSION)
        winreg.SetValueEx(key, "Publisher", 0, winreg.REG_SZ, APP_PUBLISHER)
        winreg.SetValueEx(key, "InstallLocation", 0, winreg.REG_SZ, str(install_dir))
        winreg.SetValueEx(key, "DisplayIcon", 0, winreg.REG_SZ, f"{exe_path},0")
        winreg.SetValueEx(key, "UninstallString", 0, winreg.REG_SZ, uninst_cmd)
        winreg.SetValueEx(key, "NoModify", 0, winreg.REG_DWORD, 1)
        winreg.SetValueEx(key, "NoRepair", 0, winreg.REG_DWORD, 1)
        winreg.SetValueEx(key, "EstimatedSize", 0, winreg.REG_DWORD, max(1024, int(total_kb)))


def _set_autostart(install_dir: Path, enabled: bool) -> None:
    exe_path = install_dir / TARGET_EXE_NAME
    with winreg.CreateKeyEx(
        winreg.HKEY_CURRENT_USER, RUN_REG_KEY, 0, winreg.KEY_SET_VALUE
    ) as key:
        if enabled:
            winreg.SetValueEx(key, AUTOSTART_VALUE_NAME, 0, winreg.REG_SZ, f'"{exe_path}" --autostart')
        else:
            try:
                winreg.DeleteValue(key, AUTOSTART_VALUE_NAME)
            except FileNotFoundError:
                pass


def perform_install(
    target_dir: Path,
    payload_zip: Path,
    *,
    create_desktop_shortcut: bool = True,
    create_start_menu: bool = True,
    register_uninstall: bool = True,
    generate_mcp_config: bool = True,
    enable_autostart: bool = False,
    on_progress=None,
) -> dict[str, str]:
    """执行完整安装流程（支持图形界面回调与静默 CLI 验证）。"""
    def _prog(pct: int, msg: str) -> None:
        if on_progress:
            on_progress(pct, msg)

    _prog(5, "1/5 正在检查并关闭运行中的旧版进程...")
    _stop_running_app()

    target_dir.mkdir(parents=True, exist_ok=True)
    old_internal = target_dir / "_internal"
    if old_internal.exists():
        _prog(12, "2/5 正在清理旧版运行库 _internal（完整保留已有模型与数据）...")
        shutil.rmtree(old_internal)

    _prog(18, "3/5 正在释放新版程序与离线依赖组件...")
    total_bytes = 0
    with zipfile.ZipFile(payload_zip, "r") as zf:
        members = [m for m in zf.infolist() if not m.is_dir()]
        total = max(1, len(members))
        for idx, info in enumerate(members, start=1):
            rel_parts = Path(info.filename).parts
            dest = target_dir / Path(info.filename)
            # 若目标已存在用户数据或已下载模型，跳过覆盖保护数据不丢失
            if rel_parts and rel_parts[0].lower() in ("data", "models", "bin") and dest.exists():
                continue
            dest.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(info, "r") as src, open(dest, "wb") as dst:
                shutil.copyfileobj(src, dst)
            total_bytes += info.file_size
            if idx % 10 == 0 or idx == total:
                pct = 18 + int(idx * 64 / total)
                _prog(pct, f"3/5 正在安装文件 ({idx}/{total})：{info.filename}")

    # 确保便携运行目录齐全
    for sub in ("bin/llama", "models/kws", "models/vad", "models/asr", "models/tts", "models/llm", "data"):
        (target_dir / sub).mkdir(parents=True, exist_ok=True)

    _prog(85, "4/5 正在生成卸载程序与 Antigravity MCP 配置...")
    uninst_ps1 = _write_uninstaller(target_dir)
    mcp_file = _write_antigravity_mcp_config(target_dir) if generate_mcp_config else None

    exe_path = target_dir / TARGET_EXE_NAME
    _prog(92, "5/5 正在创建快捷方式与注册系统信息...")
    if create_desktop_shortcut:
        desktop_lnk = Path.home() / "Desktop" / f"{APP_NAME}.lnk"
        _create_shortcut(
            desktop_lnk,
            target_path=str(exe_path),
            working_dir=str(target_dir),
            icon_location=f"{exe_path},0",
            description=f"{APP_DISPLAY_NAME} {APP_VERSION}",
        )

    if create_start_menu:
        start_dir = (
            Path(os.environ.get("APPDATA") or (Path.home() / "AppData" / "Roaming"))
            / "Microsoft"
            / "Windows"
            / "Start Menu"
            / "Programs"
            / APP_NAME
        )
        _create_shortcut(
            start_dir / f"{APP_NAME}.lnk",
            target_path=str(exe_path),
            working_dir=str(target_dir),
            icon_location=f"{exe_path},0",
            description=f"{APP_DISPLAY_NAME} {APP_VERSION}",
        )
        _create_shortcut(
            start_dir / f"卸载{APP_NAME}.lnk",
            target_path="powershell.exe",
            arguments=f'-NoProfile -ExecutionPolicy Bypass -WindowStyle Hidden -File "{uninst_ps1}"',
            working_dir=str(target_dir),
            icon_location="shell32.dll,131",
            description=f"卸载 {APP_DISPLAY_NAME}",
        )

    if register_uninstall:
        try:
            _register_uninstall_entry(target_dir, uninst_ps1, total_kb=max(1, total_bytes // 1024))
        except OSError:
            pass

    if enable_autostart:
        try:
            _set_autostart(target_dir, True)
        except OSError:
            pass

    _prog(100, "✅ 安装完成！可以立即启动星语离线语音助手。")
    return {
        "install_dir": str(target_dir),
        "exe_path": str(exe_path),
        "uninstaller": str(uninst_ps1),
        "mcp_config": str(mcp_file) if mcp_file else "",
    }


class InstallerApp:
    def __init__(self) -> None:
        try:
            ctypes.windll.shcore.SetProcessDpiAwareness(1)
        except Exception:
            pass

        self.root = tk.Tk()
        self.root.title(f"{APP_DISPLAY_NAME} v{APP_VERSION} · 安装向导")
        self.root.configure(bg="#111622")
        self.root.resizable(True, True)

        # 根据当前屏幕真实 DPI 动态缩放间距与换行宽度（适配 100%~200% Windows 缩放）
        self._dpi_scale = max(1.0, float(self.root.winfo_fpixels("1i")) / 96.0)

        self._dir_var = tk.StringVar(value=str(_default_install_dir()))
        self._desktop_var = tk.BooleanVar(value=True)
        self._startmenu_var = tk.BooleanVar(value=True)
        self._reg_var = tk.BooleanVar(value=True)
        self._mcp_var = tk.BooleanVar(value=True)
        self._autostart_var = tk.BooleanVar(value=False)
        self._status_var = tk.StringVar(value="确认安装位置与附加选项后，点击右下角「立即安装」即可开始。")
        self._installing = False

        self._build_ui()
        self._fit_and_center_window()

    def _s(self, px: int) -> int:
        return max(1, int(round(px * self._dpi_scale)))

    def _fit_and_center_window(self) -> None:
        """按当前 DPI 下组件真实需求自动适配窗口尺寸并屏幕居中，彻底杜绝底部按钮被裁切。"""
        self.root.update_idletasks()
        req_w = self.root.winfo_reqwidth()
        req_h = self.root.winfo_reqheight()
        scr_w = self.root.winfo_screenwidth()
        scr_h = self.root.winfo_screenheight()

        w = min(int(scr_w * 0.90), max(self._s(660), req_w + self._s(24)))
        h = min(int(scr_h * 0.88), max(self._s(540), req_h + self._s(16)))
        x = max(0, (scr_w - w) // 2)
        y = max(0, (scr_h - h) // 2)
        self.root.geometry(f"{w}x{h}+{x}+{y}")
        self.root.minsize(min(w, self._s(580)), min(h, self._s(480)))

    def _build_ui(self) -> None:
        style = ttk.Style(self.root)
        try:
            style.theme_use("clam")
        except Exception:
            pass
        style.configure(
            "Setup.Horizontal.TProgressbar",
            troughcolor="#1C2333",
            background="#3B82F6",
            bordercolor="#2A344B",
            lightcolor="#3B82F6",
            darkcolor="#2563EB",
            thickness=self._s(14),
        )

        pad_x = self._s(22)
        pad = {"padx": pad_x}
        wrap_px = self._s(580)

        # 优先固定底部操作栏（在 Tkinter pack 布局中先 pack bottom 可保证按钮在任何 DPI 下绝对不被挤出）
        footer = tk.Frame(self.root, bg="#161C2B")
        footer.pack(fill="x", side="bottom")
        tk.Frame(footer, bg="#263147", height=1).pack(fill="x", side="top")

        btn_row = tk.Frame(footer, bg="#161C2B")
        btn_row.pack(fill="x", pady=self._s(12), **pad)

        self._close_btn = tk.Button(
            btn_row,
            text="取消",
            font=("Microsoft YaHei UI", 10),
            bg="#232B3C",
            fg="#CBD5E1",
            activebackground="#334155",
            activeforeground="#FFFFFF",
            relief="flat",
            padx=self._s(18),
            pady=self._s(7),
            cursor="hand2",
            command=self.root.destroy,
        )
        self._close_btn.pack(side="right", padx=(self._s(10), 0))

        self._install_btn = tk.Button(
            btn_row,
            text="🚀 立即安装",
            font=("Microsoft YaHei UI", 10, "bold"),
            bg="#2563EB",
            fg="#FFFFFF",
            activebackground="#1D4ED8",
            activeforeground="#FFFFFF",
            relief="flat",
            padx=self._s(24),
            pady=self._s(7),
            cursor="hand2",
            command=self._on_install,
        )
        self._install_btn.pack(side="right")

        # 主内容容器
        body = tk.Frame(self.root, bg="#111622")
        body.pack(fill="both", expand=True)

        # 顶部横幅
        header = tk.Frame(body, bg="#111622")
        header.pack(fill="x", pady=(self._s(16), self._s(6)), **pad)
        tk.Label(
            header,
            text=f"✨ {APP_DISPLAY_NAME} v{APP_VERSION} 安装向导",
            font=("Microsoft YaHei UI", 14, "bold"),
            fg="#F8FAFC",
            bg="#111622",
            anchor="w",
        ).pack(fill="x")
        tk.Label(
            header,
            text="全本地离线 Windows 桌面语音智能助手 · 支持 Google Antigravity 平台双向连接",
            font=("Microsoft YaHei UI", 9),
            fg="#94A3B8",
            bg="#111622",
            anchor="w",
        ).pack(fill="x", pady=(2, 0))

        # 特性简介卡片
        card = tk.Frame(body, bg="#192030", highlightbackground="#2A344B", highlightthickness=1)
        card.pack(fill="x", pady=(self._s(6), self._s(10)), **pad)
        tk.Label(
            card,
            text="版本核心特性：",
            font=("Microsoft YaHei UI", 9, "bold"),
            fg="#93C5FD",
            bg="#192030",
            anchor="w",
        ).pack(fill="x", padx=self._s(14), pady=(self._s(8), self._s(4)))
        tk.Label(
            card,
            text=FEATURE_HIGHLIGHTS,
            font=("Microsoft YaHei UI", 9),
            fg="#CBD5E1",
            bg="#192030",
            justify="left",
            anchor="w",
            wraplength=wrap_px,
        ).pack(fill="x", padx=self._s(14), pady=(0, self._s(10)))

        # 安装目录
        tk.Label(
            body,
            text="安装目标目录（无需管理员权限，可随时修改）：",
            font=("Microsoft YaHei UI", 9),
            fg="#94A3B8",
            bg="#111622",
            anchor="w",
        ).pack(fill="x", **pad)

        dir_row = tk.Frame(body, bg="#111622")
        dir_row.pack(fill="x", pady=(self._s(4), self._s(8)), **pad)
        self._entry = tk.Entry(
            dir_row,
            textvariable=self._dir_var,
            font=("Microsoft YaHei UI", 10),
            bg="#1C2333",
            fg="#F8FAFC",
            insertbackground="#F8FAFC",
            relief="flat",
            highlightthickness=1,
            highlightbackground="#334155",
            highlightcolor="#3B82F6",
        )
        self._entry.pack(side="left", fill="x", expand=True, ipady=self._s(5), padx=(0, self._s(8)))

        self._browse_btn = tk.Button(
            dir_row,
            text="浏览...",
            font=("Microsoft YaHei UI", 9),
            bg="#243047",
            fg="#E2E8F0",
            activebackground="#334155",
            activeforeground="#FFFFFF",
            relief="flat",
            padx=self._s(14),
            pady=self._s(5),
            cursor="hand2",
            command=self._on_browse,
        )
        self._browse_btn.pack(side="right")

        # 勾选选项区（双列紧凑布局，在任意缩放下都能一目了然）
        opt_frame = tk.Frame(body, bg="#111622")
        opt_frame.pack(fill="x", pady=(0, self._s(8)), **pad)
        opt_frame.columnconfigure(0, weight=1)
        opt_frame.columnconfigure(1, weight=1)
        cb_opts = {
            "font": ("Microsoft YaHei UI", 9),
            "fg": "#E2E8F0",
            "bg": "#111622",
            "activebackground": "#111622",
            "activeforeground": "#FFFFFF",
            "selectcolor": "#1E293B",
            "anchor": "w",
        }
        tk.Checkbutton(opt_frame, text="创建桌面快捷方式", variable=self._desktop_var, **cb_opts).grid(row=0, column=0, sticky="w", pady=1)
        tk.Checkbutton(opt_frame, text="创建开始菜单与卸载入口", variable=self._startmenu_var, **cb_opts).grid(row=0, column=1, sticky="w", pady=1)
        tk.Checkbutton(opt_frame, text="注册到 Windows「应用与功能」", variable=self._reg_var, **cb_opts).grid(row=1, column=0, sticky="w", pady=1)
        tk.Checkbutton(opt_frame, text="生成 Antigravity MCP 配置", variable=self._mcp_var, **cb_opts).grid(row=1, column=1, sticky="w", pady=1)
        tk.Checkbutton(opt_frame, text="开机自动启动（静默驻留系统托盘）", variable=self._autostart_var, **cb_opts).grid(row=2, column=0, columnspan=2, sticky="w", pady=1)

        # 进度条与状态
        self._bar = ttk.Progressbar(
            body,
            style="Setup.Horizontal.TProgressbar",
            orient="horizontal",
            mode="determinate",
            maximum=100,
        )
        self._bar.pack(fill="x", pady=(self._s(4), self._s(6)), **pad)

        tk.Label(
            body,
            textvariable=self._status_var,
            font=("Microsoft YaHei UI", 9),
            fg="#93C5FD",
            bg="#111622",
            anchor="w",
            wraplength=wrap_px,
            justify="left",
        ).pack(fill="x", pady=(0, self._s(8)), **pad)

    def _on_browse(self) -> None:
        chosen = filedialog.askdirectory(
            title=f"选择 {APP_DISPLAY_NAME} 的安装文件夹",
            initialdir=self._dir_var.get() or str(Path.home()),
        )
        if chosen:
            p = Path(chosen)
            if p.name != APP_NAME and not (p / TARGET_EXE_NAME).is_file():
                p = p / APP_NAME
            self._dir_var.set(str(p))

    def _ui_update(self, pct: int, msg: str) -> None:
        self.root.after(0, lambda: (self._bar.configure(value=pct), self._status_var.set(msg)))

    def _on_install(self) -> None:
        if self._installing:
            return
        raw_dir = self._dir_var.get().strip()
        if not raw_dir:
            messagebox.showwarning("请选择安装目录", "请填写或选择一个有效的安装路径。")
            return

        payload = _get_payload_zip()
        if not payload.is_file():
            messagebox.showerror("安装包损坏", f"未找到内置安装负载：{payload}")
            return

        target_dir = Path(raw_dir)
        self._installing = True
        self._install_btn.config(state="disabled", text="正在安装...")
        self._browse_btn.config(state="disabled")
        self._close_btn.config(state="disabled")
        self._bar["value"] = 0

        def _worker() -> None:
            try:
                info = perform_install(
                    target_dir,
                    payload,
                    create_desktop_shortcut=self._desktop_var.get(),
                    create_start_menu=self._startmenu_var.get(),
                    register_uninstall=self._reg_var.get(),
                    generate_mcp_config=self._mcp_var.get(),
                    enable_autostart=self._autostart_var.get(),
                    on_progress=self._ui_update,
                )
                self.root.after(0, lambda: self._on_success(info))
            except Exception as e:
                err = str(e)
                self.root.after(0, lambda: self._on_error(err))

        threading.Thread(target=_worker, daemon=True).start()

    def _on_success(self, info: dict[str, str]) -> None:
        self._installing = False
        self._install_btn.config(state="normal", text="✅ 安装完成")
        self._browse_btn.config(state="normal")
        self._close_btn.config(state="normal", text="关闭")

        extra = (
            f"\nAntigravity MCP 配置文件：{info['mcp_config']}"
            if info.get("mcp_config")
            else ""
        )
        launch = messagebox.askyesno(
            "安装成功",
            f"{APP_DISPLAY_NAME} v{APP_VERSION} 已成功安装到：\n{info['install_dir']}{extra}\n\n"
            "首次启动若尚未下载离线模型，程序会自动打开图形化一键下载向导。\n\n"
            "是否立即启动「星语语音助手」？",
        )
        if launch and Path(info["exe_path"]).is_file():
            try:
                os.startfile(info["exe_path"])
            except Exception:
                subprocess.Popen([info["exe_path"]], cwd=info["install_dir"])
        self.root.destroy()

    def _on_error(self, err: str) -> None:
        self._installing = False
        self._install_btn.config(state="normal", text="重试安装")
        self._browse_btn.config(state="normal")
        self._close_btn.config(state="normal")
        self._status_var.set(f"❌ 安装失败：{err}")
        messagebox.showerror("安装失败", f"安装过程出现错误：\n{err}")

    def run(self) -> None:
        self.root.mainloop()


def main() -> int:
    parser = argparse.ArgumentParser(description=f"{APP_DISPLAY_NAME} 安装程序")
    parser.add_argument("--silent-install", default="", help="静默安装到指定目录（自动化验证用）")
    parser.add_argument("--no-shortcuts", action="store_true", help="静默安装时不创建桌面与开始菜单快捷方式")
    parser.add_argument("--no-registry", action="store_true", help="静默安装时不写入卸载注册表项")
    args = parser.parse_args()

    if args.silent_install:
        payload = _get_payload_zip()
        if not payload.is_file():
            print(f"[ERROR] Missing payload: {payload}", file=sys.stderr)
            return 1
        info = perform_install(
            Path(args.silent_install).resolve(),
            payload,
            create_desktop_shortcut=not args.no_shortcuts,
            create_start_menu=not args.no_shortcuts,
            register_uninstall=not args.no_registry,
            generate_mcp_config=True,
            enable_autostart=False,
        )
        print(json.dumps(info, ensure_ascii=False))
        return 0

    InstallerApp().run()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
