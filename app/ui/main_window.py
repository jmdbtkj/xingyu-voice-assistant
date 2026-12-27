"""主桌面窗口：会话历史侧边栏、实时声波状态栏、流式对话区、语音/文字双输入与显存管理。"""

from __future__ import annotations

import datetime
import json
import threading
from typing import Any

from PySide6.QtCore import QObject, Qt, QTimer, Signal
from PySide6.QtGui import QCloseEvent, QKeyEvent
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from app import __app_name__
from app.autostart import is_running_as_admin, relaunch_as_admin
from app.config import AppConfig
from app.diagnostics import export_diagnostic_bundle
from app.engine.assistant import AssistantCallbacks, AssistantState, VoiceAssistantEngine
from app.history import ChatMessage, SessionStore
from app.tools.local_tools import launch_via_explorer
from app.ui.settings_dialog import SettingsDialog
from app.ui.theme import get_stylesheet
from app.ui.tray import GlobalHotkeyFilter, TrayController, create_status_icon
from app.ui.widgets import MessageBubbleWidget, VoiceOrbWidget


class _EngineSignalBridge(QObject):
    state_changed = Signal(object, str)
    audio_level = Signal(float)
    wake_detected = Signal(str)
    user_message = Signal(str, str)
    assistant_start = Signal()
    assistant_token = Signal(str)
    assistant_done = Signal(str, bool)
    tool_call = Signal(str, str)
    tool_result = Signal(str, str)
    llm_status = Signal(str, str)
    system_notice = Signal(str)
    confirm_request = Signal(str, str, object)  # (tool_name, summary, result_holder)


class _ChatInputBox(QTextEdit):
    """支持 Enter 发送、Shift+Enter 换行的输入框。"""

    submit_sig = Signal()

    def keyPressEvent(self, event: QKeyEvent) -> None:
        if event.key() in (Qt.Key_Return, Qt.Key_Enter) and not (event.modifiers() & Qt.ShiftModifier):
            event.accept()
            self.submit_sig.emit()
            return
        super().keyPressEvent(event)


class MainWindow(QMainWindow):
    def __init__(self, config: AppConfig) -> None:
        super().__init__()
        self._config = config
        self._store = SessionStore()
        self._current_session_id = self._store.sessions[0].id
        self._bubbles: list[MessageBubbleWidget] = []
        self._active_assistant_bubble: MessageBubbleWidget | None = None
        self._quitting = False

        admin_tag = " [管理员]" if is_running_as_admin() else ""
        self.setWindowTitle(f"{__app_name__} · 全本地离线智能桌面助手{admin_tag}")
        self.setWindowIcon(create_status_icon("#38BDF8"))
        self.resize(1040, 700)
        self.setMinimumSize(820, 560)

        self._signals = _EngineSignalBridge()
        self._connect_signals()

        self._engine = VoiceAssistantEngine(
            config=self._config,
            callbacks=AssistantCallbacks(
                on_state_change=lambda st, d: self._signals.state_changed.emit(st, d),
                on_audio_level=lambda lv: self._signals.audio_level.emit(lv),
                on_wake_detected=lambda w: self._signals.wake_detected.emit(w),
                on_user_message=lambda txt, src: self._signals.user_message.emit(txt, src),
                on_assistant_start=lambda: self._signals.assistant_start.emit(),
                on_assistant_token=lambda tok: self._signals.assistant_token.emit(tok),
                on_assistant_done=lambda txt, intr: self._signals.assistant_done.emit(txt, intr),
                on_tool_call=lambda name, args: self._signals.tool_call.emit(
                    name, json.dumps(args, ensure_ascii=False)
                ),
                on_tool_result=lambda name, res: self._signals.tool_result.emit(name, res),
                on_llm_status=lambda st, d: self._signals.llm_status.emit(st, d),
                on_system_notice=lambda msg: self._signals.system_notice.emit(msg),
                confirm_dangerous_tool=self._confirm_dangerous_from_worker,
            ),
        )

        self._build_ui()
        self._apply_theme()
        self._refresh_session_list()
        self._load_session_into_view(self._current_session_id)

        # 系统托盘与全局热键
        self._tray = TrayController(self)
        self._tray.show_window_sig.connect(self._show_and_raise)
        self._tray.wake_sig.connect(self._on_voice_button)
        self._tray.toggle_pause_sig.connect(self._on_toggle_pause)
        self._tray.game_mode_sig.connect(self._on_game_mode)
        self._tray.release_vram_sig.connect(self._on_release_vram)
        self._tray.export_logs_sig.connect(self._on_export_logs)
        self._tray.quit_sig.connect(self._quit_app)

        self._hotkey_filter = GlobalHotkeyFilter(self._on_hotkey_triggered)
        QApplication.instance().installNativeEventFilter(self._hotkey_filter)
        self._hotkey_filter.register()

        # 后台异步加载本地离线语音模型与预热 Qwen 大模型
        threading.Thread(
            target=self._init_engine_background, name="EngineInitializer", daemon=True
        ).start()

    def _init_engine_background(self) -> None:
        try:
            self._engine.initialize(preload_llm=True)
        except Exception as e:
            self._signals.state_changed.emit(AssistantState.PAUSED, f"初始化失败：{e}")
            self._signals.system_notice.emit(f"离线引擎初始化异常：{e}")

    def _build_ui(self) -> None:
        central = QWidget()
        self.setCentralWidget(central)
        main_layout = QHBoxLayout(central)
        main_layout.setContentsMargins(0, 0, 0, 0)
        main_layout.setSpacing(0)

        # ===== 左侧会话侧边栏 =====
        sidebar = QFrame()
        sidebar.setObjectName("Sidebar")
        sidebar.setFixedWidth(240)
        side_layout = QVBoxLayout(sidebar)
        side_layout.setContentsMargins(12, 14, 12, 14)
        side_layout.setSpacing(10)

        brand = QLabel(f"✨ {__app_name__}")
        brand.setStyleSheet("font-size: 16px; font-weight: 700; padding: 2px 4px;")
        side_layout.addWidget(brand)

        new_chat_btn = QPushButton("+ 新建对话")
        new_chat_btn.setObjectName("PrimaryBtn")
        new_chat_btn.clicked.connect(self._on_new_session)
        side_layout.addWidget(new_chat_btn)

        self._session_list = QListWidget()
        self._session_list.setObjectName("SessionList")
        self._session_list.currentItemChanged.connect(self._on_session_selected)
        side_layout.addWidget(self._session_list, 1)

        del_chat_btn = QPushButton("删除当前对话")
        del_chat_btn.clicked.connect(self._on_delete_session)
        side_layout.addWidget(del_chat_btn)

        # 底部 GPU 模型状态与快捷设置
        self._llm_pill = QLabel("模型：准备中...")
        self._llm_pill.setObjectName("StatusPill")
        self._llm_pill.setWordWrap(True)
        side_layout.addWidget(self._llm_pill)

        bottom_row = QHBoxLayout()
        bottom_row.setSpacing(6)
        self._vram_btn = QPushButton("释放显存")
        self._vram_btn.setToolTip("立即释放显卡显存（保留后台唤醒，下次说话自动恢复）")
        self._vram_btn.clicked.connect(self._on_release_vram)
        settings_btn = QPushButton("⚙ 设置")
        settings_btn.clicked.connect(self._on_open_settings)
        bottom_row.addWidget(self._vram_btn)
        bottom_row.addWidget(settings_btn)
        side_layout.addLayout(bottom_row)

        export_log_btn = QPushButton("📋 导出诊断日志")
        export_log_btn.setToolTip("打包系统信息、运行日志与脱敏配置到桌面，方便发给开发者排查问题")
        export_log_btn.clicked.connect(self._on_export_logs)
        side_layout.addWidget(export_log_btn)

        main_layout.addWidget(sidebar)

        # ===== 右侧主对话区 =====
        right_box = QVBoxLayout()
        right_box.setContentsMargins(0, 0, 0, 0)
        right_box.setSpacing(0)

        # 顶部状态栏（含动画语音球）
        top_bar = QFrame()
        top_bar.setObjectName("TopBar")
        top_bar.setFixedHeight(64)
        top_layout = QHBoxLayout(top_bar)
        top_layout.setContentsMargins(16, 8, 16, 8)
        top_layout.setSpacing(12)

        self._orb = VoiceOrbWidget()
        top_layout.addWidget(self._orb)

        status_col = QVBoxLayout()
        status_col.setSpacing(2)
        self._state_title = QLabel("正在初始化离线引擎...")
        self._state_title.setStyleSheet("font-size: 14px; font-weight: 600;")
        self._state_sub = QLabel(self._format_status_subtitle())
        self._state_sub.setObjectName("MutedLabel")
        status_col.addWidget(self._state_title)
        status_col.addWidget(self._state_sub)
        top_layout.addLayout(status_col, 1)

        self._pause_btn = QPushButton("⏸ 暂停监听")
        self._pause_btn.clicked.connect(self._on_toggle_pause)
        top_layout.addWidget(self._pause_btn)

        game_btn = QPushButton("🎮 游戏免打扰")
        game_btn.setToolTip("暂停麦克风监听并立刻释放全部 GPU 显存")
        game_btn.clicked.connect(self._on_game_mode)
        top_layout.addWidget(game_btn)

        right_box.addWidget(top_bar)

        # 聊天消息滚动区
        self._scroll = QScrollArea()
        self._scroll.setWidgetResizable(True)
        self._chat_container = QWidget()
        self._chat_layout = QVBoxLayout(self._chat_container)
        self._chat_layout.setContentsMargins(12, 16, 12, 16)
        self._chat_layout.setSpacing(6)
        self._chat_layout.addStretch(1)
        self._scroll.setWidget(self._chat_container)
        right_box.addWidget(self._scroll, 1)

        # 底部输入与语音触发栏
        composer = QFrame()
        composer.setObjectName("ComposerFrame")
        comp_outer = QVBoxLayout(composer)
        comp_outer.setContentsMargins(16, 10, 16, 12)
        comp_outer.setSpacing(8)

        input_row = QHBoxLayout()
        input_row.setSpacing(10)

        self._voice_btn = QPushButton("🎤 点击说话")
        self._voice_btn.setObjectName("VoiceBtn")
        self._voice_btn.setFixedHeight(44)
        self._voice_btn.clicked.connect(self._on_voice_button)
        input_row.addWidget(self._voice_btn)

        self._input_box = _ChatInputBox()
        self._input_box.setPlaceholderText("直接喊唤醒词说话，或在这里输入文字（Enter 发送，Shift+Enter 换行）...")
        self._input_box.setFixedHeight(54)
        self._input_box.submit_sig.connect(self._on_send_text)
        input_row.addWidget(self._input_box, 1)

        send_btn = QPushButton("发送")
        send_btn.setObjectName("PrimaryBtn")
        send_btn.setFixedHeight(44)
        send_btn.setMinimumWidth(74)
        send_btn.clicked.connect(self._on_send_text)
        input_row.addWidget(send_btn)

        comp_outer.addLayout(input_row)

        opt_row = QHBoxLayout()
        self._speak_text_cb = QCheckBox("文字发送的回复也同步语音朗读")
        self._speak_text_cb.setChecked(True)
        opt_row.addWidget(self._speak_text_cb)
        opt_row.addStretch(1)
        mode_hint = QLabel("提示：播报过程中直接开口或点击红色按钮可随时打断")
        mode_hint.setObjectName("MutedLabel")
        opt_row.addWidget(mode_hint)
        comp_outer.addLayout(opt_row)

        right_box.addWidget(composer)
        main_layout.addLayout(right_box, 1)

    def _connect_signals(self) -> None:
        self._signals.state_changed.connect(self._on_state_changed)
        self._signals.audio_level.connect(self._on_audio_level)
        self._signals.wake_detected.connect(self._on_wake_detected)
        self._signals.user_message.connect(self._on_user_message)
        self._signals.assistant_start.connect(self._on_assistant_start)
        self._signals.assistant_token.connect(self._on_assistant_token)
        self._signals.assistant_done.connect(self._on_assistant_done)
        self._signals.tool_call.connect(self._on_tool_call)
        self._signals.tool_result.connect(self._on_tool_result)
        self._signals.llm_status.connect(self._on_llm_status)
        self._signals.system_notice.connect(self._on_system_notice)
        self._signals.confirm_request.connect(self._on_confirm_request)

    def _apply_theme(self) -> None:
        qss = get_stylesheet(self._config.theme)
        QApplication.instance().setStyleSheet(qss)
        for b in self._bubbles:
            b.apply_theme(self._config.theme)

    # ===== 会话列表管理 =====

    def _refresh_session_list(self) -> None:
        self._session_list.blockSignals(True)
        self._session_list.clear()
        for sess in self._store.sessions:
            item = QListWidgetItem(sess.title)
            item.setData(Qt.UserRole, sess.id)
            self._session_list.addItem(item)
            if sess.id == self._current_session_id:
                self._session_list.setCurrentItem(item)
        self._session_list.blockSignals(False)

    def _load_session_into_view(self, session_id: str) -> None:
        self._current_session_id = session_id
        self._clear_chat_bubbles()
        sess = self._store.get_session(session_id)
        if sess is None:
            return
        self._engine.llm.set_history(sess.to_llm_history())
        if not sess.messages:
            welcome = (
                f"你好！我是你的纯本地离线语音助手。\n"
                f"你可以随时喊「{' / '.join(self._config.wake_words)}」唤醒我，"
                f"或者按 Alt+Space / 在下方直接打字聊天。我还能帮你打开软件、调音量、查显卡状态、设提醒和记备忘录！"
            )
            self._add_bubble("assistant", welcome, source="system", timestamp="就绪")
        else:
            for m in sess.messages:
                self._add_bubble(m.role, m.content, source=m.source, timestamp=m.timestamp)
        self._scroll_to_bottom()

    def _clear_chat_bubbles(self) -> None:
        for b in self._bubbles:
            self._chat_layout.removeWidget(b)
            b.deleteLater()
        self._bubbles.clear()
        self._active_assistant_bubble = None

    def _add_bubble(
        self, role: str, content: str, source: str = "voice", timestamp: str = ""
    ) -> MessageBubbleWidget:
        ts = timestamp or datetime.datetime.now().strftime("%H:%M")
        bubble = MessageBubbleWidget(
            role=role,
            content=content,
            source=source,
            timestamp=ts,
            theme=self._config.theme,
        )
        # 插入在底部 stretch 之前
        self._chat_layout.insertWidget(self._chat_layout.count() - 1, bubble)
        self._bubbles.append(bubble)
        self._scroll_to_bottom()
        return bubble

    def _scroll_to_bottom(self) -> None:
        QTimer.singleShot(
            15,
            lambda: self._scroll.verticalScrollBar().setValue(
                self._scroll.verticalScrollBar().maximum()
            ),
        )

    def _on_new_session(self) -> None:
        sess = self._store.create_session()
        self._current_session_id = sess.id
        self._refresh_session_list()
        self._load_session_into_view(sess.id)

    def _on_delete_session(self) -> None:
        self._store.delete_session(self._current_session_id)
        self._current_session_id = self._store.sessions[0].id
        self._refresh_session_list()
        self._load_session_into_view(self._current_session_id)

    def _on_session_selected(self, current: QListWidgetItem | None, previous) -> None:
        if current is None:
            return
        sid = current.data(Qt.UserRole)
        if sid and sid != self._current_session_id:
            self._load_session_into_view(sid)

    # ===== 引擎事件回调（UI 线程） =====

    def _on_state_changed(self, state: AssistantState, detail: str) -> None:
        self._orb.set_state(state)
        self._state_title.setText(detail or state.value)
        self._tray.update_state(state, detail or state.value)

        if state in (AssistantState.SPEAKING, AssistantState.THINKING):
            self._voice_btn.setText("⏹ 打断 / 说话")
            self._voice_btn.setProperty("active", True)
        elif state == AssistantState.LISTENING:
            self._voice_btn.setText("🎤 正在聆听...")
            self._voice_btn.setProperty("active", True)
        else:
            self._voice_btn.setText("🎤 点击说话")
            self._voice_btn.setProperty("active", False)
        self._voice_btn.style().unpolish(self._voice_btn)
        self._voice_btn.style().polish(self._voice_btn)

        if state == AssistantState.PAUSED:
            self._pause_btn.setText("▶ 恢复监听")
        else:
            self._pause_btn.setText("⏸ 暂停监听")

    def _on_audio_level(self, level: float) -> None:
        self._orb.set_audio_level(level)

    def _on_wake_detected(self, word: str) -> None:
        self._state_title.setText(f"已听到「{word}」，我在听...")

    def _on_user_message(self, text: str, source: str) -> None:
        msg = ChatMessage(role="user", content=text, source=source)
        self._store.add_message(self._current_session_id, msg)
        self._add_bubble("user", text, source=source, timestamp=msg.timestamp)
        self._refresh_session_list()

    def _on_assistant_start(self) -> None:
        self._active_assistant_bubble = self._add_bubble("assistant", "", source="voice")

    def _on_assistant_token(self, token: str) -> None:
        if self._active_assistant_bubble is None:
            self._active_assistant_bubble = self._add_bubble("assistant", "", source="voice")
        self._active_assistant_bubble.append_text(token)
        self._scroll_to_bottom()

    def _on_assistant_done(self, full_text: str, was_interrupted: bool) -> None:
        display_text = full_text + ("（已打断）" if was_interrupted and full_text else "")
        if self._active_assistant_bubble is not None:
            if display_text.strip():
                self._active_assistant_bubble.set_text(display_text)
            else:
                # 若尚未输出任何文本即被打断或异常结束，移除预创建的空白助手气泡，避免界面残留空框
                self._chat_layout.removeWidget(self._active_assistant_bubble)
                if self._active_assistant_bubble in self._bubbles:
                    self._bubbles.remove(self._active_assistant_bubble)
                self._active_assistant_bubble.deleteLater()
        if display_text.strip():
            msg = ChatMessage(role="assistant", content=display_text, source="voice")
            self._store.add_message(self._current_session_id, msg)
        self._active_assistant_bubble = None
        self._scroll_to_bottom()

    def _on_tool_call(self, name: str, args_json: str) -> None:
        text = f"🔧 正在执行电脑工具：{name}  参数：{args_json}"
        self._add_bubble("tool", text, source="tool")

    def _on_tool_result(self, name: str, result: str) -> None:
        preview = result if len(result) <= 120 else result[:120] + "..."
        self._add_bubble("tool", f"✅ 工具 {name} 完成：{preview}", source="tool")

    def _format_status_subtitle(self) -> str:
        backend = {
            "openai_api": "API 调用",
            "local": "本地 Qwen3-0.6B",
        }.get(self._config.llm_mode, "本地 Qwen3-0.6B")
        audio_mode = "外放回声抑制" if self._config.speaker_mode == "speaker" else "耳机高敏打断"
        return f"唤醒词：{' / '.join(self._config.wake_words)}  ·  Alt+Space  ·  {backend}  ·  {audio_mode}"

    def _on_llm_status(self, status: str, detail: str) -> None:
        if self._config.llm_mode == "openai_api":
            prefix = {
                "running": "🟢 API 已就绪",
                "error": "🔴 API 异常",
            }.get(status, status)
        else:
            prefix = {
                "running": "🟢 本地模型就绪",
                "starting": "🟡 加载中",
                "stopped": "⚪ 显存已释放",
                "error": "🔴 引擎异常",
            }.get(status, status)
        self._llm_pill.setText(f"{prefix}\n{detail}" if detail else prefix)

    def _on_system_notice(self, message: str) -> None:
        self._add_bubble("system", f"🔔 {message}", source="system")
        self._tray.notify(__app_name__, message)

    def _confirm_dangerous_from_worker(
        self, tool_name: str, args: dict[str, Any], summary: str
    ) -> bool:
        holder: dict[str, Any] = {"event": threading.Event(), "approved": False}
        self._signals.confirm_request.emit(tool_name, summary, holder)
        holder["event"].wait(timeout=60.0)
        return bool(holder["approved"])

    def _on_confirm_request(self, tool_name: str, summary: str, holder: dict[str, Any]) -> None:
        self._show_and_raise()
        reply = QMessageBox.question(
            self,
            "敏感电脑操作确认",
            f"语音助手请求执行以下操作：\n\n{summary}\n\n是否允许执行？",
            QMessageBox.Yes | QMessageBox.No,
            QMessageBox.No,
        )
        holder["approved"] = reply == QMessageBox.Yes
        holder["event"].set()

    # ===== 用户交互动作 =====

    def _on_send_text(self) -> None:
        text = self._input_box.toPlainText().strip()
        if not text:
            return
        self._input_box.clear()
        self._engine.send_text_message(text, speak_reply=self._speak_text_cb.isChecked())

    def _on_voice_button(self) -> None:
        self._engine.manual_wake()

    def _on_hotkey_triggered(self) -> None:
        self._engine.manual_wake()

    def _on_toggle_pause(self) -> None:
        if self._engine.state == AssistantState.PAUSED:
            self._engine.resume_listening()
        else:
            self._engine.pause_listening(unload_vram=False)

    def _on_game_mode(self) -> None:
        self._engine.pause_listening(unload_vram=True)
        self._tray.notify(__app_name__, "已进入游戏免打扰模式：暂停监听并释放全部显卡显存。")

    def _on_release_vram(self) -> None:
        self._engine.release_vram_now()

    def _on_export_logs(self) -> None:
        try:
            zip_path = export_diagnostic_bundle()
            self._show_and_raise()
            reply = QMessageBox.information(
                self,
                "诊断日志已导出",
                f"诊断日志包已成功导出至：\n{zip_path}\n\n"
                "（你的 API Key 已自动脱敏隐藏，可放心发给朋友或开发者排查问题）\n\n"
                "是否立即打开所在文件夹？",
                QMessageBox.Yes | QMessageBox.No,
                QMessageBox.Yes,
            )
            if reply == QMessageBox.Yes:
                launch_via_explorer(str(zip_path.parent))
        except Exception as e:
            QMessageBox.warning(self, "导出失败", f"导出诊断日志时出错：{e}")

    def _on_open_settings(self) -> None:
        dlg = SettingsDialog(
            config=self._config,
            on_test_voice=lambda sid, spd, vol: self._engine.speak_test_voice(sid, spd, vol),
            parent=self,
        )
        if dlg.exec() == SettingsDialog.Accepted:
            self._config = dlg.get_config()
            self._apply_theme()
            self._engine.apply_config(self._config)
            self._state_sub.setText(self._format_status_subtitle())
            if dlg.should_relaunch_as_admin():
                if not is_running_as_admin():
                    # 若用户在保存弹窗点击了“立即重启”，先请求提权再优雅退出当前进程
                    if relaunch_as_admin():
                        self._quit_app()

    def notify_autostart_ready(self) -> None:
        self._tray.notify(
            __app_name__,
            f"已随开机自动在后台启动，喊「{' / '.join(self._config.wake_words)}」即可唤醒。",
        )

    def _show_and_raise(self) -> None:
        self.showNormal()
        self.activateWindow()
        self.raise_()

    def closeEvent(self, event: QCloseEvent) -> None:
        if not self._quitting and self._config.minimize_to_tray:
            event.ignore()
            self.hide()
            self._tray.notify(
                __app_name__,
                f"已最小化到系统托盘继续待机，喊「{' / '.join(self._config.wake_words)}」即可唤醒。",
            )
            return
        self._cleanup_and_exit()
        event.accept()

    def _quit_app(self) -> None:
        self._quitting = True
        self.close()
        QApplication.instance().quit()

    def _cleanup_and_exit(self) -> None:
        self._hotkey_filter.unregister()
        self._tray.hide()
        self._engine.shutdown()
