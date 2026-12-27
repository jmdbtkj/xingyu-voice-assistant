"""一键打包脚本：使用 PyInstaller 生成可发给朋友的「零配置全离线版」与「轻量在线初始化版」。

用法：
  python scripts/build_package.py --mode full   # 打包完整全离线版（含全部语音模型与 Qwen3-0.6B）
  python scripts/build_package.py --mode lite   # 打包轻量版（不含离线模型，首次启动自动引导下载）
  python scripts/build_package.py --mode both   # 同时生成两个版本（默认）
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app import __version__ as APP_VERSION

BUILD_DIR = ROOT / "build"
DIST_DIR = ROOT / "dist"
RELEASE_DIR = ROOT / "release"
APP_NAME = "星语语音助手"


def generate_app_icon(icon_path: Path) -> None:
    """用 PySide6 动态生成一个高清晰 Windows .ico 图标。"""
    from PySide6.QtCore import Qt
    from PySide6.QtGui import QColor, QGuiApplication, QPainter, QPixmap

    app = QGuiApplication.instance() or QGuiApplication([])
    pix = QPixmap(256, 256)
    pix.fill(Qt.transparent)
    p = QPainter(pix)
    p.setRenderHint(QPainter.Antialiasing)

    outer = QColor("#38BDF8")
    outer.setAlpha(90)
    p.setBrush(outer)
    p.setPen(Qt.NoPen)
    p.drawEllipse(16, 16, 224, 224)

    p.setBrush(QColor("#2563EB"))
    p.drawEllipse(46, 46, 164, 164)

    p.setBrush(QColor("#FFFFFF"))
    p.drawEllipse(96, 96, 64, 64)
    p.end()

    icon_path.parent.mkdir(parents=True, exist_ok=True)
    pix.save(str(icon_path), "ICO")


def run_pyinstaller(icon_path: Path) -> Path:
    """运行 PyInstaller 构建瘦身后的绿色 onedir 程序。"""
    excludes = [
        "PySide6.QtWebEngineCore",
        "PySide6.QtWebEngineWidgets",
        "PySide6.QtWebEngineQuick",
        "PySide6.QtPdf",
        "PySide6.QtPdfWidgets",
        "PySide6.QtQml",
        "PySide6.QtQuick",
        "PySide6.QtQuickWidgets",
        "PySide6.Qt3DCore",
        "PySide6.Qt3DRender",
        "PySide6.QtMultimedia",
        "PySide6.QtMultimediaWidgets",
        "PySide6.QtCharts",
        "PySide6.QtDataVisualization",
        "PySide6.QtBluetooth",
        "PySide6.QtNfc",
        "PySide6.QtPositioning",
        "PySide6.QtRemoteObjects",
        "PySide6.QtSensors",
        "PySide6.QtSerialPort",
        "PySide6.QtSql",
        "PySide6.QtTest",
        "PySide6.QtWebSockets",
        "tkinter",
        "unittest",
        "pydoc",
    ]

    cmd = [
        sys.executable,
        "-m",
        "PyInstaller",
        "--noconfirm",
        "--clean",
        "--onedir",
        "--windowed",
        "--name",
        APP_NAME,
        "--icon",
        str(icon_path),
        "--collect-all",
        "sherpa_onnx",
        "--collect-all",
        "pypinyin",
        "--collect-all",
        "sounddevice",
        "--hidden-import",
        "pycaw.pycaw",
        "--hidden-import",
        "comtypes",
        "--hidden-import",
        "app.mcp_server",
        "--hidden-import",
        "app.engine.local_bridge",
        "--exclude-module",
        "google",
        "--exclude-module",
        "google.genai",
        "--exclude-module",
        "pydantic",
        "--exclude-module",
        "httpx2",
    ]
    for mod in excludes:
        cmd.extend(["--exclude-module", mod])
    cmd.append(str(ROOT / "app" / "main.py"))

    print(">>> 正在执行 PyInstaller 打包（已剔除无关 Qt 模块以极致瘦身）...", flush=True)
    subprocess.run(cmd, cwd=str(ROOT), check=True)
    return DIST_DIR / APP_NAME


def copy_tree_clean(src: Path, dst: Path) -> None:
    if not src.exists():
        return
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(src, dst)


def write_readme(target_dir: Path, is_full: bool) -> None:
    content = f"""==============================
星语全本地离线桌面语音助手
==============================

【使用方式（零前置配置）】
1. 双击运行「{APP_NAME}.exe」。
2. 首次打开若系统提示麦克风权限，请点击「允许」。
{"3. 本版本为【全离线完整版】，已内置通义千问本地大模型与全套语音模型，无需联网、无需安装 Python/Ollama，打开直接可用！" if is_full else "3. 本版本为【轻量版】，首次打开会自动弹出图形化下载向导，点击「一键下载并初始化」拉取模型后即可永久离线使用。"}

【常用操作】
- 默认唤醒词：「小星」或「你好小星」（可在右上角「⚙ 设置」中随时改成任意中文名字！）
- 全局快捷键：任意界面下按 Alt + Space 立即开始语音对话。
- 随时打断：AI 正在说话时直接开口（或点红色按钮）即可打断。外放音箱用户建议在设置中切到「外放音箱模式」。
- 打游戏/跑重负载前：点右上角「🎮 游戏免打扰」或托盘右键，一键暂停监听并瞬间释放全部显卡显存！
"""
    (target_dir / "使用说明.txt").write_text(content, encoding="utf-8")


def assemble_release(base_exe_dir: Path, mode: str) -> None:
    RELEASE_DIR.mkdir(parents=True, exist_ok=True)

    if mode in ("full", "both"):
        full_dir = RELEASE_DIR / f"{APP_NAME}_全离线完整版"
        print(f"\n>>> 正在组装全离线完整版 -> {full_dir}", flush=True)
        copy_tree_clean(base_exe_dir, full_dir)
        copy_tree_clean(ROOT / "bin" / "llama", full_dir / "bin" / "llama")
        for sub in ("kws", "vad", "asr", "tts", "llm"):
            copy_tree_clean(ROOT / "models" / sub, full_dir / "models" / sub)
        (full_dir / "data").mkdir(parents=True, exist_ok=True)
        write_readme(full_dir, is_full=True)
        print(f">>> 全离线完整版组装完成：{full_dir}", flush=True)

    if mode in ("lite", "both"):
        lite_dir = RELEASE_DIR / f"{APP_NAME}_轻量版"
        print(f"\n>>> 正在组装轻量版 -> {lite_dir}", flush=True)
        copy_tree_clean(base_exe_dir, lite_dir)
        copy_tree_clean(ROOT / "bin" / "llama", lite_dir / "bin" / "llama")
        # 轻量版不含离线大模型与语音模型，首次启动自动引导一键下载
        (lite_dir / "models" / "llm").mkdir(parents=True, exist_ok=True)
        (lite_dir / "data").mkdir(parents=True, exist_ok=True)
        write_readme(lite_dir, is_full=False)
        print(f">>> 轻量版组装完成：{lite_dir}", flush=True)


def build_patch_zip(base_exe_dir: Path) -> Path:
    """生成可直接解压覆盖到旧目录的轻量修复补丁包（绝不覆盖用户的 models/bin/data）。"""
    RELEASE_DIR.mkdir(parents=True, exist_ok=True)
    patch_zip = RELEASE_DIR / f"{APP_NAME}_覆盖更新补丁.zip"
    if patch_zip.exists():
        patch_zip.unlink()

    readme_text = (
        "========================================\n"
        "星语离线语音助手 · 修复版覆盖更新补丁\n"
        "========================================\n\n"
        "【覆盖更新步骤（不会丢失已下载模型、设置和聊天记录）】\n"
        "1. 先完全退出正在运行的「星语语音助手」（右下角系统托盘右键 -> 退出程序）。\n"
        "2. 将本压缩包内的全部文件，直接解压到你原来「星语语音助手.exe」所在的同一个文件夹里。\n"
        "3. 弹出文件冲突提示时，选择「替换目标中的文件」。\n"
        "4. 重新双击「星语语音助手.exe」启动即可！\n\n"
        "【本次更新内容 (v1.1.3 极致轻量 Qwen3-0.6B 版)】\n"
        "- 本地离线模型切换为千问最轻量 Qwen3-0.6B-Q4_K_M（仅约 397 MB，1GB 显存或纯 CPU 均可极速秒回）。\n"
        "- 精简程序代码与依赖：清理已失效的 Gemini 桥接模块、废弃配置字段与无效死代码，保留「本地离线模型」与「API 调用」双模式。\n"
        "- 使用一键升级补丁时自动清理旧版 _internal 冗余依赖、旧模型与废弃配置项，完整保留语音模型、Antigravity MCP 配置、API 设置与聊天记录。\n"
    )

    print(f"\n>>> 正在生成覆盖更新补丁包 -> {patch_zip}", flush=True)
    with zipfile.ZipFile(patch_zip, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        zf.writestr("更新说明.txt", readme_text.encode("utf-8"))
        for file_path in sorted(base_exe_dir.rglob("*")):
            if file_path.is_file():
                rel = file_path.relative_to(base_exe_dir)
                zf.write(file_path, arcname=rel.as_posix())

    size_mb = patch_zip.stat().st_size / (1024 * 1024)
    print(f">>> 覆盖更新补丁包生成完成：{patch_zip} ({size_mb:.1f} MB)", flush=True)
    return patch_zip


def build_patch_exe(patch_zip: Path, icon_path: Path) -> Path:
    """将覆盖更新补丁封装为单文件启动式补丁 .exe（双击即可自动关闭旧版并覆盖更新）。"""
    RELEASE_DIR.mkdir(parents=True, exist_ok=True)
    patcher_name = f"{APP_NAME}_一键修复补丁"

    # 把 payload.zip 临时复制到 build 目录，避免中文文件名干扰 --add-data
    staged_payload = BUILD_DIR / "payload.zip"
    staged_payload.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(patch_zip, staged_payload)

    excludes = [
        "PySide6",
        "shiboken6",
        "sherpa_onnx",
        "numpy",
        "httpx",
        "sounddevice",
        "psutil",
        "pycaw",
        "comtypes",
        "pypinyin",
        "google",
        "pydantic",
        "httpx2",
        "websockets",
        "cryptography",
    ]
    cmd = [
        sys.executable,
        "-m",
        "PyInstaller",
        "--noconfirm",
        "--clean",
        "--onefile",
        "--windowed",
        "--name",
        patcher_name,
        "--icon",
        str(icon_path),
        "--distpath",
        str(RELEASE_DIR),
        "--workpath",
        str(BUILD_DIR / "patcher_work"),
        "--specpath",
        str(BUILD_DIR),
        "--add-data",
        f"{staged_payload};.",
    ]
    for mod in excludes:
        cmd.extend(["--exclude-module", mod])
    cmd.append(str(ROOT / "scripts" / "patcher_gui.py"))

    print("\n>>> 正在编译单文件启动式补丁程序 (.exe)...", flush=True)
    subprocess.run(cmd, cwd=str(ROOT), check=True)
    out_exe = RELEASE_DIR / f"{patcher_name}.exe"
    size_mb = out_exe.stat().st_size / (1024 * 1024)
    print(f">>> 启动式一键补丁生成完成：{out_exe} ({size_mb:.1f} MB)", flush=True)
    return out_exe


def build_patch_rar(patch_exe: Path) -> Path | None:
    """调用本机 WinRAR 将启动式补丁打包为方便微信/QQ 发送的 .rar 压缩包。"""
    rar_candidates = [
        Path(r"C:\Program Files\WinRAR\Rar.exe"),
        Path(r"C:\Program Files (x86)\WinRAR\Rar.exe"),
    ]
    rar_exe = next((p for p in rar_candidates if p.is_file()), None)
    if rar_exe is None:
        print("[WARN] 本机未检测到 WinRAR (Rar.exe)，跳过 .rar 压缩。", flush=True)
        return None

    out_rar = RELEASE_DIR / f"{APP_NAME}_一键修复补丁.rar"
    if out_rar.exists():
        out_rar.unlink()

    guide_file = BUILD_DIR / "更新公告.txt"
    guide_file.write_text(
        "================================================\n"
        "       星语离线语音助手 · v1.1.0 更新公告\n"
        "================================================\n\n"
        "【本次升级内容：Antigravity 平台双向直连 + 语音准确率与响应速度全面升级】\n"
        "1. 双向连接 Google Antigravity 平台：\n"
        "   - 星语 → Antigravity：在「⚙ 设置 → 大模型与 Antigravity」中可直接切换至 Antigravity 平台模式（自动适配 agy CLI 流式 / Python SDK / ConversationService），任意模式下均可语音派发/查询平台任务。\n"
        "   - Antigravity → 星语：主程序内置标准 MCP Server（支持 `星语语音助手.exe --mcp`），配合本地协同桥接让 Antigravity 直接调用离线播报、语音听写与 Windows 桌面控制工具。\n"
        "2. 语音识别准确率显著增强：\n"
        "   - 80Hz 高通滤波去底噪 + 响度归一化 + 首尾保护静音 + 全帧延迟对齐回声抑制 + 语音打断预缓冲防截首字。\n"
        "   - 默认中文优先识别防日韩粤语误判 + `<|nospeech|>/<|BGM|>` 幻觉过滤 + 拼音同音热词纠错，并支持切换到 Paraformer / FunASR-Nano / SenseVoice FP32。\n"
        "3. 全链路低延迟秒回：\n"
        "   - 端点等待默认缩短至 0.65s（可调 0.35~2.0s）、常驻音频输出流、模型并行加载与冷启动预热、非阻塞 ASR、HTTP 长连接池复用与时间/音量/播控直达快车道。\n\n"
        "【补丁安装步骤（10 秒完成，零数据丢失）】\n"
        "1. 双击运行「星语语音助手_一键修复补丁.exe」，程序会自动识别你原有的安装目录并安全关闭旧版。\n"
        "2. 点击「开始一键更新」，仅替换主程序，完全保留你已下载的 5GB 模型、API Key 和聊天记录。\n",
        encoding="utf-8",
    )

    print(f"\n>>> 正在调用 WinRAR 压缩为 RAR 补丁包 -> {out_rar}", flush=True)
    subprocess.run(
        [str(rar_exe), "a", "-ep1", "-m3", str(out_rar), str(patch_exe), str(guide_file)],
        check=True,
    )
    size_mb = out_rar.stat().st_size / (1024 * 1024)
    print(f">>> RAR 补丁包生成完成：{out_rar} ({size_mb:.1f} MB)", flush=True)
    return out_rar


def build_installer_payload(base_exe_dir: Path) -> Path:
    """组装单文件完整安装程序所需的负载包（包含主程序、使用说明、Antigravity 插件模板及已有模型/引擎）。"""
    BUILD_DIR.mkdir(parents=True, exist_ok=True)
    payload_zip = BUILD_DIR / "installer_payload.zip"
    if payload_zip.exists():
        payload_zip.unlink()

    readme_text = (
        f"==========================================\n"
        f"星语离线语音助手 v{APP_VERSION} · 使用说明\n"
        f"==========================================\n\n"
        f"【快速开始】\n"
        f"1. 双击桌面快捷方式或本目录下的「{APP_NAME}.exe」启动。\n"
        f"2. 首次启动若未检测到离线模型，会自动弹出图形化下载向导，一键从国内镜像下载后即可离线使用。\n"
        f"3. 默认唤醒词：「小星」/「你好小星」，全局快捷键：Alt + Space。\n\n"
        f"【连接 Google Antigravity 平台】\n"
        f"1. 星语 → Antigravity：在本地离线模型或外部 API 模式下，均可通过语音直接向 Antigravity 派发或查询对话任务（可在「⚙ 设置 → Agent 与 MCP 桥接」中开关）。\n"
        f"2. Antigravity → 星语（MCP）：安装目录下已自动生成 antigravity_mcp_config.json，将其中的 mcpServers 配置合并到 Antigravity 的 ~/.gemini/config/mcp_config.json 即可调用离线播报、听写与桌面控制工具。\n\n"
        f"【卸载方式】\n"
        f"可在 Windows「设置 → 应用」或「开始菜单 → 星语语音助手 → 卸载星语语音助手」卸载（卸载时可选择保留已下载模型与聊天记录）。\n"
    )

    print(f"\n>>> 正在打包安装程序负载 -> {payload_zip}", flush=True)
    with zipfile.ZipFile(payload_zip, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        zf.writestr("使用说明.txt", readme_text.encode("utf-8"))

        # 1) 主程序与 _internal 全部运行库
        for file_path in sorted(base_exe_dir.rglob("*")):
            if file_path.is_file():
                rel = file_path.relative_to(base_exe_dir)
                zf.write(file_path, arcname=rel.as_posix())

        # 2) 随包附带 Antigravity 插件模板（plugin.json + SKILL.md + mcp_config.json）
        plugin_src = ROOT / ".agents" / "plugins" / "xingyu-voice"
        if plugin_src.is_dir():
            for file_path in sorted(plugin_src.rglob("*")):
                if file_path.is_file():
                    rel = file_path.relative_to(plugin_src)
                    zf.write(file_path, arcname=f"antigravity_plugin/xingyu-voice/{rel.as_posix()}")

        # 3) 若源码根目录已放有 bin/llama 或语音模型，一并打入安装负载（大体积 GGUF 若超过 1.5GB 则保持由首次向导下载，防单文件 EXE 超过 Windows PE 2GB 限制）
        for rel_dir in ("bin/llama", "models/kws", "models/vad", "models/asr", "models/tts"):
            src_dir = ROOT / rel_dir
            if src_dir.is_dir():
                for file_path in sorted(src_dir.rglob("*")):
                    if file_path.is_file() and not file_path.name.endswith(".part"):
                        rel = file_path.relative_to(ROOT)
                        zf.write(file_path, arcname=rel.as_posix())

    size_mb = payload_zip.stat().st_size / (1024 * 1024)
    print(f">>> 安装程序负载打包完成：{payload_zip} ({size_mb:.1f} MB)", flush=True)
    return payload_zip


def build_installer_exe(payload_zip: Path, icon_path: Path) -> Path:
    """编译单文件 Windows 图形化安装向导（release/星语语音助手_安装程序_v{APP_VERSION}.exe）。"""
    RELEASE_DIR.mkdir(parents=True, exist_ok=True)
    installer_name = f"{APP_NAME}_安装程序_v{APP_VERSION}"

    excludes = [
        "PySide6",
        "shiboken6",
        "sherpa_onnx",
        "numpy",
        "httpx",
        "sounddevice",
        "psutil",
        "pycaw",
        "comtypes",
        "pypinyin",
        "google",
        "pydantic",
        "httpx2",
        "websockets",
        "cryptography",
    ]
    cmd = [
        sys.executable,
        "-m",
        "PyInstaller",
        "--noconfirm",
        "--clean",
        "--onefile",
        "--windowed",
        "--name",
        installer_name,
        "--icon",
        str(icon_path),
        "--distpath",
        str(RELEASE_DIR),
        "--workpath",
        str(BUILD_DIR / "installer_work"),
        "--specpath",
        str(BUILD_DIR),
        "--add-data",
        f"{payload_zip};.",
    ]
    for mod in excludes:
        cmd.extend(["--exclude-module", mod])
    cmd.append(str(ROOT / "scripts" / "installer_gui.py"))

    print(f"\n>>> 正在编译单文件图形化安装程序 ({installer_name}.exe)...", flush=True)
    subprocess.run(cmd, cwd=str(ROOT), check=True)
    out_exe = RELEASE_DIR / f"{installer_name}.exe"
    size_mb = out_exe.stat().st_size / (1024 * 1024)
    print(f">>> 单文件安装程序生成完成：{out_exe} ({size_mb:.1f} MB)", flush=True)
    return out_exe


def main() -> None:
    parser = argparse.ArgumentParser(description="打包星语桌面语音助手")
    parser.add_argument(
        "--mode",
        choices=["full", "lite", "both", "patch", "patch-exe", "installer"],
        default="both",
    )
    parser.add_argument("--skip-build", action="store_true", help="复用现有 dist 构建产物，直接打补丁/安装程序")
    args = parser.parse_args()

    icon_path = BUILD_DIR / "app.ico"
    if not icon_path.is_file():
        generate_app_icon(icon_path)

    if args.skip_build and (DIST_DIR / APP_NAME / f"{APP_NAME}.exe").is_file():
        base_exe_dir = DIST_DIR / APP_NAME
    else:
        base_exe_dir = run_pyinstaller(icon_path)

    if args.mode == "patch":
        build_patch_zip(base_exe_dir)
    elif args.mode == "patch-exe":
        pz = build_patch_zip(base_exe_dir)
        pexe = build_patch_exe(pz, icon_path)
        build_patch_rar(pexe)
    elif args.mode == "installer":
        payload = build_installer_payload(base_exe_dir)
        build_installer_exe(payload, icon_path)
    else:
        assemble_release(base_exe_dir, args.mode)
        pz = build_patch_zip(base_exe_dir)
        pexe = build_patch_exe(pz, icon_path)
        build_patch_rar(pexe)
        payload = build_installer_payload(base_exe_dir)
        build_installer_exe(payload, icon_path)
    print("\n=== 打包全部完成！可直接将 release 目录下的文件发给朋友使用 ===", flush=True)


if __name__ == "__main__":
    main()
