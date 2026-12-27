"""Windows 系统托盘常驻菜单与原生全局快捷键 (Alt+Space) 监听。"""

from __future__ import annotations

import ctypes
from ctypes import wintypes

from PySide6.QtCore import QAbstractNativeEventFilter, QObject, Qt, Signal
from PySide6.QtGui import QAction, QColor, QIcon, QPainter, QPixmap
from PySide6.QtWidgets import QMenu, QSystemTrayIcon

from app.engine.assistant import AssistantState

WM_HOTKEY = 0x0312
MOD_ALT = 0x0001
MOD_NOREPEAT = 0x4000
VK_SPACE = 0x20
HOTKEY_ID = 0x5A5A


def create_status_icon(color_hex: str = "#38BDF8") -> QIcon:
    """动态绘制高清晰圆形发光托盘/窗口图标（无需外部图标资源）。"""
    pix = QPixmap(64, 64)
    pix.fill(Qt.transparent)
    p = QPainter(pix)
    p.setRenderHint(QPainter.Antialiasing)
    outer = QColor(color_hex)
    outer.setAlpha(75)
    p.setBrush(outer)
    p.setPen(Qt.NoPen)
    p.drawEllipse(4, 4, 56, 56)

    p.setBrush(QColor(color_hex))
    p.drawEllipse(13, 13, 38, 38)

    p.setBrush(QColor("#FFFFFF"))
    p.drawEllipse(25, 25, 14, 14)
    p.end()
    return QIcon(pix)


class GlobalHotkeyFilter(QAbstractNativeEventFilter):
    """捕获 Windows 全局快捷键 Alt+Space。"""

    def __init__(self, on_trigger) -> None:
        super().__init__()
        self._on_trigger = on_trigger
        self._registered = False

    def register(self) -> bool:
        try:
            ok = ctypes.windll.user32.RegisterHotKey(
                None, HOTKEY_ID, MOD_ALT | MOD_NOREPEAT, VK_SPACE
            )
            self._registered = bool(ok)
            return self._registered
        except Exception:
            return False

    def unregister(self) -> None:
        if self._registered:
            try:
                ctypes.windll.user32.UnregisterHotKey(None, HOTKEY_ID)
            except Exception:
                pass
            self._registered = False

    def nativeEventFilter(self, eventType, message):
        if eventType in (b"windows_generic_MSG", b"windows_dispatcher_MSG"):
            try:
                msg = wintypes.MSG.from_address(int(message))
                if msg.message == WM_HOTKEY and msg.wParam == HOTKEY_ID:
                    self._on_trigger()
                    return True, 0
            except Exception:
                pass
        return False, 0


class TrayController(QObject):
    show_window_sig = Signal()
    wake_sig = Signal()
    toggle_pause_sig = Signal()
    game_mode_sig = Signal()
    release_vram_sig = Signal()
    export_logs_sig = Signal()
    quit_sig = Signal()

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._tray = QSystemTrayIcon(create_status_icon("#38BDF8"), parent)
        self._tray.setToolTip("星语离线语音助手 · 后台待机中")

        menu = QMenu()
        act_show = QAction("打开主窗口", menu)
        act_show.triggered.connect(self.show_window_sig.emit)

        act_wake = QAction("🎤 立即语音唤醒 (Alt+Space)", menu)
        act_wake.triggered.connect(self.wake_sig.emit)

        self._act_pause = QAction("⏸ 暂停麦克风监听", menu)
        self._act_pause.triggered.connect(self.toggle_pause_sig.emit)

        act_game = QAction("🎮 游戏免打扰（停监听 + 立刻释放显存）", menu)
        act_game.triggered.connect(self.game_mode_sig.emit)

        act_vram = QAction("🧹 仅释放显卡显存（保持待机）", menu)
        act_vram.triggered.connect(self.release_vram_sig.emit)

        act_logs = QAction("📋 导出诊断日志（用于反馈排查问题）", menu)
        act_logs.triggered.connect(self.export_logs_sig.emit)

        act_quit = QAction("退出程序", menu)
        act_quit.triggered.connect(self.quit_sig.emit)

        menu.addAction(act_show)
        menu.addAction(act_wake)
        menu.addSeparator()
        menu.addAction(self._act_pause)
        menu.addAction(act_game)
        menu.addAction(act_vram)
        menu.addAction(act_logs)
        menu.addSeparator()
        menu.addAction(act_quit)

        self._tray.setContextMenu(menu)
        self._tray.activated.connect(self._on_activated)
        self._tray.show()

    def _on_activated(self, reason) -> None:
        if reason in (QSystemTrayIcon.Trigger, QSystemTrayIcon.DoubleClick):
            self.show_window_sig.emit()

    def update_state(self, state: AssistantState, detail: str) -> None:
        color = {
            AssistantState.IDLE: "#38BDF8",
            AssistantState.LISTENING: "#22C55E",
            AssistantState.THINKING: "#A855F7",
            AssistantState.SPEAKING: "#3B82F6",
            AssistantState.LOADING: "#F59E0B",
            AssistantState.PAUSED: "#64748B",
        }.get(state, "#38BDF8")
        self._tray.setIcon(create_status_icon(color))
        self._tray.setToolTip(f"星语语音助手 · {detail}")
        if state == AssistantState.PAUSED:
            self._act_pause.setText("▶ 恢复后台唤醒监听")
        else:
            self._act_pause.setText("⏸ 暂停麦克风监听")

    def notify(self, title: str, text: str) -> None:
        self._tray.showMessage(title, text, QSystemTrayIcon.Information, 3500)

    def hide(self) -> None:
        self._tray.hide()
