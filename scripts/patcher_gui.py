"""星语离线语音助手 · 单文件启动式一键修复补丁程序（Tkinter 极轻界面，免解压）。"""

from __future__ import annotations

import ctypes
import json
import os
import shutil
import subprocess
import sys
import threading
import time
import zipfile
from pathlib import Path
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

TARGET_EXE_NAME = "星语语音助手.exe"
PATCH_VERSION = "v1.1.3 极致轻量 Qwen3-0.6B 版"
CHANGELOG = (
    "• 本地离线模型切换为千问最轻量【Qwen3-0.6B-Q4_K_M】（仅约 397MB，1GB 显存或纯 CPU 均可极速秒回）\n"
    "• 精简程序代码与依赖：移除已失效的 Gemini 桥接模块、未使用的配置字段与死代码，保留【本地离线模型】与【API 调用】双模式\n"
    "• 自动清理旧版 _internal 冗余依赖、旧 Qwen3/Qwen3.5 大模型与废弃 gemini_* 配置项（重启后自动引导拉取 Qwen3-0.6B），完整保留离线语音模型、Antigravity MCP 配置、API Key 与聊天记录"
)


def _cleanup_removed_feature_files(target_dir: Path) -> list[str]:
    """清理旧版模型与废弃配置项，保留语音模型、MCP/Antigravity 配置、API Key 与聊天记录。"""
    removed: list[str] = []

    # 1. 删除旧版非 Qwen3-0.6B 本地大模型文件（重启后自动引导拉取 Qwen3-0.6B）
    llm_dir = target_dir / "models" / "llm"
    if llm_dir.is_dir():
        for f in list(llm_dir.iterdir()):
            if f.is_file() and f.name != "Qwen3-0.6B-Q4_K_M.gguf":
                if f.suffix.lower() in (".gguf", ".part") or "Qwen3" in f.name:
                    try:
                        f.unlink()
                        removed.append(f"models/llm/{f.name}")
                    except OSError:
                        pass

    # 2. 迁移 data/config.json：移除已废弃的 gemini_* / hotkey 字段并将模型指向 Qwen3-0.6B
    cfg_path = target_dir / "data" / "config.json"
    if cfg_path.is_file():
        try:
            raw = json.loads(cfg_path.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                drop_prefixes = ("gemini_",)
                drop_exact = {"hotkey"}
                for k in list(raw.keys()):
                    if k in drop_exact or any(k.startswith(pref) for pref in drop_prefixes):
                        raw.pop(k, None)
                if raw.get("llm_mode") not in ("local", "openai_api"):
                    raw["llm_mode"] = "local"
                raw["llm_model_file"] = "Qwen3-0.6B-Q4_K_M.gguf"
                cfg_path.write_text(
                    json.dumps(raw, ensure_ascii=False, indent=2),
                    encoding="utf-8",
                )
        except Exception:
            pass

    return removed


def _get_payload_zip() -> Path:
    if getattr(sys, "frozen", False) and hasattr(sys, "_MEIPASS"):
        return Path(sys._MEIPASS) / "payload.zip"
    return Path(__file__).resolve().parent.parent / "release" / "星语语音助手_覆盖更新补丁.zip"


def _find_running_target_dir() -> Path | None:
    """若星语语音助手当前正在运行，直接定位它所在的真实目录。"""
    try:
        out = subprocess.check_output(
            [
                "powershell",
                "-NoProfile",
                "-Command",
                "(Get-Process -Name '星语语音助手' -ErrorAction SilentlyContinue | Select-Object -First 1).Path",
            ],
            stderr=subprocess.DEVNULL,
            creationflags=subprocess.CREATE_NO_WINDOW,
            timeout=3,
            text=True,
        ).strip()
        if out and Path(out).is_file():
            return Path(out).parent
    except Exception:
        pass
    return None


def _auto_detect_install_dir() -> Path | None:
    # 1. 补丁与主程序放在同一目录
    self_dir = Path(sys.executable).resolve().parent if getattr(sys, "frozen", False) else Path.cwd()
    if (self_dir / TARGET_EXE_NAME).is_file():
        return self_dir

    # 2. 正在运行中的主程序目录
    running = _find_running_target_dir()
    if running and (running / TARGET_EXE_NAME).is_file():
        return running

    # 3. 常见放置位置浅层扫描（桌面 / 下载 / 各盘根目录下一两层）
    candidates: list[Path] = [
        Path.home() / "Desktop",
        Path.home() / "Downloads",
        Path(os.environ.get("LOCALAPPDATA", "")) / "Programs",
    ]
    for drive in ("D:/", "E:/", "C:/"):
        p = Path(drive)
        if p.exists():
            candidates.append(p)

    for base in candidates:
        if not base.exists():
            continue
        try:
            if (base / TARGET_EXE_NAME).is_file():
                return base
            for child in base.iterdir():
                if not child.is_dir():
                    continue
                if (child / TARGET_EXE_NAME).is_file():
                    return child
                # 兼容解压多套一层文件夹的情况
                if any(k in child.name for k in ("星语", "语音", "AI", "助手")):
                    for grand in child.iterdir():
                        if grand.is_dir() and (grand / TARGET_EXE_NAME).is_file():
                            return grand
        except OSError:
            continue
    return None


def _is_admin() -> bool:
    try:
        return bool(ctypes.windll.shell32.IsUserAnAdmin())
    except Exception:
        return False


def _relaunch_self_as_admin() -> bool:
    try:
        if getattr(sys, "frozen", False):
            exe = str(Path(sys.executable).resolve())
            params = subprocess.list2cmdline(sys.argv[1:])
        else:
            exe = str(Path(sys.executable).resolve())
            params = subprocess.list2cmdline([str(Path(__file__).resolve()), *sys.argv[1:]])
        ret = ctypes.windll.shell32.ShellExecuteW(None, "runas", exe, params, str(Path(exe).parent), 1)
        return int(ret) > 32
    except Exception:
        return False


def _is_process_running(proc_name: str) -> bool:
    try:
        out = subprocess.check_output(
            ["tasklist", "/FI", f"IMAGENAME eq {proc_name}", "/NH"],
            stderr=subprocess.DEVNULL,
            creationflags=subprocess.CREATE_NO_WINDOW,
            timeout=3,
            text=True,
        )
        return proc_name.lower() in out.lower()
    except Exception:
        return False


def _stop_running_app() -> bool:
    """结束正在运行的星语语音助手和内置 llama-server，并确认进程已彻底退出；若因权限不足未能关闭则返回 False。"""
    targets = ("星语语音助手.exe", "llama-server.exe")
    for proc_name in targets:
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

    deadline = time.monotonic() + 2.5
    while time.monotonic() < deadline:
        if not any(_is_process_running(p) for p in targets):
            time.sleep(0.25)
            return True
        time.sleep(0.2)
    return not any(_is_process_running(p) for p in targets)


def _rmtree_with_retry(path: Path, retries: int = 5, delay: float = 0.4) -> None:
    """带只读属性清理与退避重试的目录删除，解决 Windows 释放 .pyd/.dll 句柄延迟问题。"""

    def _on_err(func, p, _exc_info) -> None:
        try:
            os.chmod(p, 0o777)
            func(p)
        except Exception:
            pass

    last_err: Exception | None = None
    for attempt in range(retries):
        try:
            shutil.rmtree(path, onerror=_on_err)
            return
        except PermissionError as e:
            last_err = e
            if attempt + 1 < retries:
                time.sleep(delay * (attempt + 1))
        except Exception as e:
            last_err = e
            if attempt + 1 < retries:
                time.sleep(delay)
    if last_err is not None:
        raise last_err


class PatcherApp:
    def __init__(self) -> None:
        # 启用高清 DPI 缩放
        try:
            ctypes.windll.shcore.SetProcessDpiAwareness(1)
        except Exception:
            pass

        self.root = tk.Tk()
        self.root.title(f"星语离线语音助手 · 一键更新补丁 ({PATCH_VERSION})")
        self.root.resizable(True, True)
        self.root.configure(bg="#141821")
        self._dpi_scale = max(1.0, float(self.root.winfo_fpixels("1i")) / 96.0)

        self._target_var = tk.StringVar()
        detected = _auto_detect_install_dir()
        if detected:
            self._target_var.set(str(detected))

        self._status_var = tk.StringVar(
            value="已自动识别到安装目录，点击下方按钮即可一键更新！"
            if detected
            else "请先点击「选择目录」定位到你原来存放「星语语音助手.exe」的文件夹。"
        )
        self._patching = False
        self._build_ui()
        self._fit_window()

    def _s(self, px: int) -> int:
        return max(1, int(round(px * self._dpi_scale)))

    def _fit_window(self) -> None:
        self.root.update_idletasks()
        scr_w = self.root.winfo_screenwidth()
        scr_h = self.root.winfo_screenheight()
        w = min(int(scr_w * 0.90), max(self._s(640), self.root.winfo_reqwidth() + self._s(24)))
        h = min(int(scr_h * 0.88), max(self._s(480), self.root.winfo_reqheight() + self._s(16)))
        x = max(0, (scr_w - w) // 2)
        y = max(0, (scr_h - h) // 2)
        self.root.geometry(f"{w}x{h}+{x}+{y}")

    def _build_ui(self) -> None:
        style = ttk.Style(self.root)
        try:
            style.theme_use("clam")
        except Exception:
            pass
        style.configure(
            "Custom.Horizontal.TProgressbar",
            troughcolor="#1F2636",
            background="#3B82F6",
            bordercolor="#2E374D",
            lightcolor="#3B82F6",
            darkcolor="#2563EB",
            thickness=16,
        )

        pad = {"padx": self._s(22)}

        # 优先固定底部按钮栏，避免高 DPI 下被挤出窗口
        footer = tk.Frame(self.root, bg="#181E2D")
        footer.pack(fill="x", side="bottom")
        tk.Frame(footer, bg="#2C354A", height=1).pack(fill="x", side="top")
        btn_row = tk.Frame(footer, bg="#181E2D")
        btn_row.pack(fill="x", pady=self._s(12), **pad)

        self._close_btn = tk.Button(
            btn_row,
            text="退出",
            font=("Microsoft YaHei UI", 10),
            bg="#242C3D",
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

        self._start_btn = tk.Button(
            btn_row,
            text="🚀 开始一键更新",
            font=("Microsoft YaHei UI", 10, "bold"),
            bg="#2563EB",
            fg="#FFFFFF",
            activebackground="#1D4ED8",
            activeforeground="#FFFFFF",
            relief="flat",
            padx=self._s(22),
            pady=self._s(7),
            cursor="hand2",
            command=self._on_start_patch,
        )
        self._start_btn.pack(side="right")

        header = tk.Frame(self.root, bg="#141821")
        header.pack(fill="x", pady=(self._s(16), self._s(6)), **pad)
        tk.Label(
            header,
            text=f"✨ 星语离线语音助手 · 一键修复更新 ({PATCH_VERSION})",
            font=("Microsoft YaHei UI", 14, "bold"),
            fg="#F1F5F9",
            bg="#141821",
            anchor="w",
        ).pack(fill="x")

        # 更新内容卡片
        card = tk.Frame(self.root, bg="#1B2130", highlightbackground="#2C354A", highlightthickness=1)
        card.pack(fill="x", pady=(6, 12), **pad)
        tk.Label(
            card,
            text="本次更新内容：",
            font=("Microsoft YaHei UI", 10, "bold"),
            fg="#93C5FD",
            bg="#1B2130",
            anchor="w",
        ).pack(fill="x", padx=14, pady=(10, 4))
        tk.Label(
            card,
            text=CHANGELOG,
            font=("Microsoft YaHei UI", 9),
            fg="#CBD5E1",
            bg="#1B2130",
            justify="left",
            anchor="w",
            wraplength=self._s(560),
        ).pack(fill="x", padx=self._s(14), pady=(0, self._s(12)))

        # 目录选择行
        tk.Label(
            self.root,
            text="目标安装目录（需包含 星语语音助手.exe）：",
            font=("Microsoft YaHei UI", 9),
            fg="#94A3B8",
            bg="#141821",
            anchor="w",
        ).pack(fill="x", **pad)

        dir_row = tk.Frame(self.root, bg="#141821")
        dir_row.pack(fill="x", pady=(4, 12), **pad)

        self._entry = tk.Entry(
            dir_row,
            textvariable=self._target_var,
            font=("Microsoft YaHei UI", 10),
            bg="#1E2535",
            fg="#F8FAFC",
            insertbackground="#F8FAFC",
            relief="flat",
            highlightthickness=1,
            highlightbackground="#334155",
            highlightcolor="#3B82F6",
        )
        self._entry.pack(side="left", fill="x", expand=True, ipady=6, padx=(0, 8))

        self._browse_btn = tk.Button(
            dir_row,
            text="选择目录...",
            font=("Microsoft YaHei UI", 9),
            bg="#263045",
            fg="#E2E8F0",
            activebackground="#334155",
            activeforeground="#FFFFFF",
            relief="flat",
            padx=12,
            pady=6,
            cursor="hand2",
            command=self._on_browse,
        )
        self._browse_btn.pack(side="right")

        # 进度条与状态文字
        self._bar = ttk.Progressbar(
            self.root,
            style="Custom.Horizontal.TProgressbar",
            orient="horizontal",
            mode="determinate",
            maximum=100,
        )
        self._bar.pack(fill="x", pady=(2, 6), **pad)

        tk.Label(
            self.root,
            textvariable=self._status_var,
            font=("Microsoft YaHei UI", 9),
            fg="#93C5FD",
            bg="#141821",
            anchor="w",
            wraplength=self._s(560),
            justify="left",
        ).pack(fill="x", pady=(0, self._s(8)), **pad)

    def _on_browse(self) -> None:
        chosen = filedialog.askdirectory(
            title="请选择包含「星语语音助手.exe」的文件夹",
            initialdir=self._target_var.get() or str(Path.home() / "Desktop"),
        )
        if chosen:
            p = Path(chosen)
            self._target_var.set(str(p))
            if (p / TARGET_EXE_NAME).is_file():
                self._status_var.set("✅ 已找到星语语音助手.exe，点击「开始一键更新」即可。")
            else:
                self._status_var.set("⚠️ 当前目录下未看到「星语语音助手.exe」，请确认是否选对了文件夹。")

    def _on_start_patch(self) -> None:
        if self._patching:
            return
        raw_dir = self._target_var.get().strip()
        if not raw_dir:
            messagebox.showwarning("请选择目录", "请先选择你电脑上存放「星语语音助手.exe」的文件夹。")
            return

        target_dir = Path(raw_dir)
        if not target_dir.is_dir():
            messagebox.showerror("目录不存在", f"找不到目录：{target_dir}")
            return

        if not (target_dir / TARGET_EXE_NAME).is_file():
            ok = messagebox.askyesno(
                "确认目录",
                f"在所选文件夹中没有检测到旧版「{TARGET_EXE_NAME}」：\n{target_dir}\n\n"
                "确认要将新版主程序释放到这个文件夹吗？",
            )
            if not ok:
                return

        payload = _get_payload_zip()
        if not payload.is_file():
            messagebox.showerror("补丁损坏", f"找不到内置更新包：{payload}")
            return

        self._patching = True
        self._start_btn.config(state="disabled", text="正在更新...")
        self._browse_btn.config(state="disabled")
        self._close_btn.config(state="disabled")
        self._bar["value"] = 0

        threading.Thread(
            target=self._run_patch_worker,
            args=(target_dir, payload),
            daemon=True,
        ).start()

    def _ui_update(self, pct: int, msg: str) -> None:
        self.root.after(0, lambda: (self._bar.configure(value=pct), self._status_var.set(msg)))

    def _run_patch_worker(self, target_dir: Path, payload_zip: Path) -> None:
        try:
            self._ui_update(5, "1/4 正在安全关闭旧版星语语音助手（防文件占用）...")
            stopped = _stop_running_app()
            if not stopped:
                raise PermissionError(
                    "无法关闭正在运行的「星语语音助手.exe」（旧版可能正在以管理员身份运行）。"
                )

            # 清理旧版 _internal 以避免残留过期依赖
            old_internal = target_dir / "_internal"
            if old_internal.exists():
                self._ui_update(12, "2/4 正在清理旧版运行库 _internal...")
                _rmtree_with_retry(old_internal)

            # 清理旧版大模型并迁移 config.json
            self._ui_update(20, "2/4 正在清理旧版模型残留并迁移配置至 Qwen3-0.6B...")
            removed_items = _cleanup_removed_feature_files(target_dir)

            self._ui_update(25, "3/4 正在写入新版主程序与核心依赖...")
            with zipfile.ZipFile(payload_zip, "r") as zf:
                members = [m for m in zf.infolist() if not m.is_dir()]
                total = max(1, len(members))
                for idx, info in enumerate(members, start=1):
                    # 安全防护：绝不覆盖 models/、bin/、data/
                    top = info.filename.split("/")[0].lower()
                    if top in ("models", "bin", "data"):
                        continue
                    dest = target_dir / Path(info.filename)
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    with zf.open(info, "r") as src, open(dest, "wb") as dst:
                        shutil.copyfileobj(src, dst)
                    if idx % 10 == 0 or idx == total:
                        pct = 25 + int(idx * 70 / total)
                        self._ui_update(pct, f"3/4 正在更新文件 ({idx}/{total})：{info.filename}")

            cleaned_tip = f"（已清理 {len(removed_items)} 项旧功能残留）" if removed_items else ""
            self._ui_update(100, f"✅ 更新完成！{cleaned_tip}语音模型、API 设置与聊天记录已完好保留。")
            self.root.after(0, lambda: self._on_patch_success(target_dir, removed_items))
        except PermissionError as e:
            err = str(e)
            self.root.after(0, lambda: self._on_patch_permission_error(err))
        except Exception as e:
            err = str(e)
            self.root.after(0, lambda: self._on_patch_error(err))

    def _on_patch_success(self, target_dir: Path, removed_items: list[str] | None = None) -> None:
        self._patching = False
        self._start_btn.config(state="normal", text="✅ 更新完成")
        self._browse_btn.config(state="normal")
        self._close_btn.config(state="normal")
        exe_path = target_dir / TARGET_EXE_NAME
        cleaned_note = (
            f"\n已自动清理 {len(removed_items)} 项旧功能文件：" + "、".join(removed_items[:5])
            if removed_items
            else ""
        )
        launch = messagebox.askyesno(
            "更新成功",
            "星语离线语音助手已成功更新至极致轻量 Qwen3-0.6B 版！\n"
            "保留「本地模型 (Qwen3-0.6B)」与「API 调用」双模式，语音模型、MCP 配置、API 配置与聊天记录均已保留。\n"
            "（若本地尚未下载 Qwen3-0.6B，启动后会自动弹出下载向导一键获取）"
            f"{cleaned_note}\n\n"
            "是否立即启动新版「星语语音助手」？",
        )
        if launch and exe_path.is_file():
            try:
                os.startfile(str(exe_path))
            except Exception:
                subprocess.Popen([str(exe_path)], cwd=str(target_dir))
        self.root.destroy()

    def _on_patch_permission_error(self, err: str) -> None:
        self._patching = False
        self._start_btn.config(state="normal", text="重试更新")
        self._browse_btn.config(state="normal")
        self._close_btn.config(state="normal")
        self._status_var.set(f"❌ 权限不足或文件被占用：{err}")
        if not _is_admin():
            ask = messagebox.askyesno(
                "需要管理员权限",
                f"更新时遇到权限限制（旧版程序可能正在以管理员身份运行）：\n\n{err}\n\n"
                "是否立即以管理员身份重新启动本补丁来完成更新？",
            )
            if ask and _relaunch_self_as_admin():
                self.root.destroy()
                return
        messagebox.showerror(
            "更新失败（文件被占用）",
            f"更新失败：{err}\n\n"
            "请先右键右下角系统托盘图标完全退出「星语语音助手」（或右键本补丁选择「以管理员身份运行」），然后再点击重试更新。",
        )

    def _on_patch_error(self, err: str) -> None:
        self._patching = False
        self._start_btn.config(state="normal", text="重试更新")
        self._browse_btn.config(state="normal")
        self._close_btn.config(state="normal")
        self._status_var.set(f"❌ 更新失败：{err}")
        messagebox.showerror(
            "更新失败",
            f"写入文件时出错：\n{err}\n\n"
            "请确认已完全退出旧版「星语语音助手」，并且目录没有被杀毒软件锁定后重试。",
        )

    def run(self) -> None:
        self.root.mainloop()


if __name__ == "__main__":
    PatcherApp().run()
