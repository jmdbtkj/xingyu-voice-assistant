"""星语全离线桌面语音助手主入口。"""

from __future__ import annotations

import os
import sys
from pathlib import Path

if not getattr(sys, "frozen", False):
    _root = str(Path(__file__).resolve().parent.parent)
    if _root not in sys.path:
        sys.path.insert(0, _root)

# 若以 --mcp 启动，在导入任何 Qt 模块前直接进入纯 Stdio MCP Server（零 GUI 开销、毫秒级握手）
if "--mcp" in sys.argv[1:]:
    from app.mcp_server import run_mcp_stdio

    raise SystemExit(run_mcp_stdio())

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication

from app import __app_name__
from app.autostart import is_running_as_admin, relaunch_as_admin, sync_autostart_registry
from app.config import AppConfig
from app.downloader import get_missing_assets
from app.paths import BASE_DIR, ensure_runtime_dirs
from app.ui.main_window import MainWindow
from app.ui.setup_wizard import SetupWizardDialog
from app.ui.theme import get_stylesheet


def _run_selftest_if_requested(argv: list[str]) -> int | None:
    """支持在真实打包后的 exe 环境中运行自检（验证 PyInstaller 环境隔离与全部核心工具）。"""
    if len(argv) < 2 or not argv[1].startswith("--selftest"):
        return None
    from app.tools import ToolRegistry, register_local_tools, register_web_tools

    reg = ToolRegistry()
    register_local_tools(reg)
    register_web_tools(reg)
    mode = argv[1]
    arg = argv[2] if len(argv) >= 3 else ""
    out_file = BASE_DIR / "data" / "selftest_out.txt"
    ensure_runtime_dirs()

    if mode == "--selftest-open":
        res = reg.execute("open_application", {"app_name": arg}, confirm_dangerous=False)
    elif mode == "--selftest-close":
        res = reg.execute("close_application", {"app_name": arg}, confirm_dangerous=False)
    elif mode == "--selftest-volume":
        res = reg.execute("control_volume", {"action": "get"}, confirm_dangerous=False)
    elif mode == "--selftest-search":
        res = reg.execute("search_web", {"query": arg}, confirm_dangerous=False)
    elif mode == "--selftest-export-logs":
        from app.diagnostics import export_diagnostic_bundle
        zp = export_diagnostic_bundle(BASE_DIR / "data" / "selftest_diag.zip")
        res = f"exported={zp}"
    else:
        res = f"Unknown selftest: {mode}"

    qt_env = os.environ.get("QT_PLUGIN_PATH", "")
    report = f"mode={mode}\narg={arg}\nfrozen={getattr(sys, 'frozen', False)}\nQT_PLUGIN_PATH={qt_env}\nresult={res}\n"
    out_file.write_text(report, encoding="utf-8")
    return 0


def main() -> int:
    ensure_runtime_dirs()
    # 锁定工作目录为程序根目录，确保中文安装路径下 C++ 语音引擎相对路径始终安全
    os.chdir(BASE_DIR)

    st_code = _run_selftest_if_requested(sys.argv)
    if st_code is not None:
        return st_code

    QApplication.setHighDpiScaleFactorRoundingPolicy(
        Qt.HighDpiScaleFactorRoundingPolicy.PassThrough
    )
    app = QApplication(sys.argv)
    app.setApplicationName(__app_name__)
    app.setQuitOnLastWindowClosed(False)

    config = AppConfig.load()
    # 若用户开启了“启动时以管理员身份运行”，且当前为普通权限，则通过标准 UAC 提权重启
    if (
        config.run_as_admin
        and not is_running_as_admin()
        and "--elevated" not in sys.argv[1:]
    ):
        if relaunch_as_admin():
            return 0

    sync_autostart_registry(config.auto_start)
    app.setStyleSheet(get_stylesheet(config.theme))

    # 检测是否缺失离线模型（轻量安装包首次启动自动弹出图形化下载向导）
    include_llm = config.llm_mode == "local"
    if get_missing_assets(include_llm=include_llm):
        wizard = SetupWizardDialog(include_llm=include_llm)
        if wizard.exec() != SetupWizardDialog.Accepted:
            return 0

    is_autostart = "--autostart" in sys.argv[1:]
    window = MainWindow(config)
    if is_autostart and config.minimize_to_tray:
        window.hide()
        window.notify_autostart_ready()
    else:
        window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
