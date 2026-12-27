"""自定义桌面 UI 组件：实时语音声波球、流式气泡消息与工具调用卡片。"""

from __future__ import annotations

import math

from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QColor, QPainter, QPen, QRadialGradient
from PySide6.QtWidgets import QFrame, QHBoxLayout, QLabel, QSizePolicy, QVBoxLayout, QWidget

from app.engine.assistant import AssistantState


class VoiceOrbWidget(QWidget):
    """实时动画语音状态球：根据待机/聆听/思考/播报/暂停状态呈现柔和动效。"""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setFixedSize(46, 46)
        self._state = AssistantState.LOADING
        self._level = 0.0
        self._phase = 0.0
        self._timer = QTimer(self)
        self._timer.timeout.connect(self._tick)
        self._timer.start(33)

    def set_state(self, state: AssistantState) -> None:
        self._state = state
        self.update()

    def set_audio_level(self, level: float) -> None:
        self._level = self._level * 0.55 + max(0.0, min(1.0, level)) * 0.45

    def _tick(self) -> None:
        speed = {
            AssistantState.IDLE: 0.06,
            AssistantState.LISTENING: 0.16,
            AssistantState.THINKING: 0.22,
            AssistantState.SPEAKING: 0.18,
            AssistantState.LOADING: 0.14,
            AssistantState.PAUSED: 0.02,
        }.get(self._state, 0.06)
        self._phase = (self._phase + speed) % (math.pi * 2)
        if self._state != AssistantState.LISTENING:
            self._level *= 0.85
        self.update()

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)

        cx = self.width() / 2.0
        cy = self.height() / 2.0

        color_map = {
            AssistantState.IDLE: QColor("#38BDF8"),
            AssistantState.LISTENING: QColor("#22C55E"),
            AssistantState.THINKING: QColor("#A855F7"),
            AssistantState.SPEAKING: QColor("#3B82F6"),
            AssistantState.LOADING: QColor("#F59E0B"),
            AssistantState.PAUSED: QColor("#64748B"),
        }
        base = color_map.get(self._state, QColor("#3B82F6"))

        pulse = 0.5 + 0.5 * math.sin(self._phase)
        amp = self._level if self._state == AssistantState.LISTENING else (0.35 * pulse if self._state == AssistantState.SPEAKING else 0.12 * pulse)

        # 外圈光晕
        outer_r = 14.0 + amp * 8.0
        grad = QRadialGradient(cx, cy, outer_r)
        glow = QColor(base)
        glow.setAlpha(110)
        fade = QColor(base)
        fade.setAlpha(0)
        grad.setColorAt(0.2, glow)
        grad.setColorAt(1.0, fade)
        painter.setBrush(grad)
        painter.setPen(Qt.NoPen)
        painter.drawEllipse(int(cx - outer_r), int(cy - outer_r), int(outer_r * 2), int(outer_r * 2))

        # 思考态旋转弧
        if self._state in (AssistantState.THINKING, AssistantState.LOADING):
            pen = QPen(base, 2.4)
            pen.setCapStyle(Qt.RoundCap)
            painter.setPen(pen)
            painter.setBrush(Qt.NoBrush)
            r = 16
            start_deg = int(math.degrees(self._phase) * 16)
            painter.drawArc(int(cx - r), int(cy - r), r * 2, r * 2, start_deg, 110 * 16)

        # 核心实心球
        core_r = 9.5 + amp * 3.5
        painter.setBrush(base)
        painter.setPen(Qt.NoPen)
        painter.drawEllipse(int(cx - core_r), int(cy - core_r), int(core_r * 2), int(core_r * 2))


class MessageBubbleWidget(QWidget):
    """聊天气泡组件：支持用户消息、助手流式消息与工具调用紧凑胶囊。"""

    def __init__(
        self,
        role: str,
        content: str,
        source: str = "voice",
        timestamp: str = "",
        theme: str = "dark",
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._role = role
        self._theme = theme
        self._content = content

        outer = QHBoxLayout(self)
        outer.setContentsMargins(14, 5, 14, 5)
        outer.setSpacing(8)

        self._bubble = QFrame()
        self._bubble.setSizePolicy(QSizePolicy.Maximum, QSizePolicy.Preferred)
        bubble_layout = QVBoxLayout(self._bubble)
        bubble_layout.setContentsMargins(14, 10, 14, 10)
        bubble_layout.setSpacing(4)

        if role == "tool":
            self._label = QLabel(content)
            self._label.setWordWrap(True)
            self._label.setTextInteractionFlags(Qt.TextSelectableByMouse)
            bubble_layout.addWidget(self._label)
            outer.addWidget(self._bubble)
            outer.addStretch(1)
        else:
            header_parts = []
            if role == "user":
                header_parts.append("🎤 语音" if source == "voice" else "⌨️ 文字")
            elif role == "assistant":
                header_parts.append("✨ 小星")
            else:
                header_parts.append("🔔 系统")
            if timestamp:
                header_parts.append(timestamp)

            self._meta = QLabel(" · ".join(header_parts))
            self._label = QLabel(content)
            self._label.setWordWrap(True)
            self._label.setTextInteractionFlags(Qt.TextSelectableByMouse)
            self._label.setMaximumWidth(640)

            bubble_layout.addWidget(self._meta)
            bubble_layout.addWidget(self._label)

            if role == "user":
                outer.addStretch(1)
                outer.addWidget(self._bubble)
            else:
                outer.addWidget(self._bubble)
                outer.addStretch(1)

        self.apply_theme(theme)

    def append_text(self, token: str) -> None:
        self._content += token
        self._label.setText(self._content)

    def set_text(self, text: str) -> None:
        self._content = text
        self._label.setText(self._content)

    def apply_theme(self, theme: str) -> None:
        self._theme = theme
        is_dark = theme != "light"

        if self._role == "user":
            bg = "#2563EB" if is_dark else "#2563EB"
            fg = "#FFFFFF"
            meta_fg = "#DBEAFE"
            border = "none"
        elif self._role == "tool":
            bg = "#1B2434" if is_dark else "#EFF6FF"
            fg = "#7DD3FC" if is_dark else "#0369A1"
            meta_fg = fg
            border = "1px solid #2A3A54" if is_dark else "1px solid #BAE6FD"
        elif self._role == "system":
            bg = "#292218" if is_dark else "#FEF3C7"
            fg = "#FCD34D" if is_dark else "#92400E"
            meta_fg = fg
            border = "1px solid #4A3A20" if is_dark else "1px solid #FDE68A"
        else:
            bg = "#1D2230" if is_dark else "#FFFFFF"
            fg = "#E8ECF4" if is_dark else "#1E293B"
            meta_fg = "#94A3B8" if is_dark else "#64748B"
            border = "1px solid #2B3348" if is_dark else "1px solid #E2E8F0"

        radius = "10px" if self._role == "tool" else "14px"
        self._bubble.setStyleSheet(
            f"QFrame {{ background-color: {bg}; border: {border}; border-radius: {radius}; }}"
        )
        self._label.setStyleSheet(f"color: {fg}; font-size: {'12px' if self._role == 'tool' else '14px'}; background: transparent; border: none;")
        if hasattr(self, "_meta"):
            self._meta.setStyleSheet(f"color: {meta_fg}; font-size: 11px; background: transparent; border: none;")
