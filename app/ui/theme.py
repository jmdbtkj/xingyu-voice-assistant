"""现代 Win11 Fluent 风格暗色/浅色双主题 QSS 样式表。"""

from __future__ import annotations

DARK_QSS = """
QMainWindow, QDialog {
    background-color: #12151C;
    color: #E8ECF4;
    font-family: "Microsoft YaHei UI", "Segoe UI", sans-serif;
    font-size: 14px;
}
QWidget {
    color: #E8ECF4;
    font-family: "Microsoft YaHei UI", "Segoe UI", sans-serif;
}
#Sidebar {
    background-color: #171B24;
    border-right: 1px solid #252B3B;
}
#TopBar {
    background-color: #171B24;
    border-bottom: 1px solid #252B3B;
}
#ComposerFrame {
    background-color: #171B24;
    border-top: 1px solid #252B3B;
}
QListWidget#SessionList {
    background: transparent;
    border: none;
    outline: none;
    padding: 4px;
}
QListWidget#SessionList::item {
    background: transparent;
    color: #B6C0D4;
    padding: 10px 12px;
    border-radius: 10px;
    margin: 2px 4px;
}
QListWidget#SessionList::item:hover {
    background-color: #212736;
    color: #FFFFFF;
}
QListWidget#SessionList::item:selected {
    background-color: #263450;
    color: #FFFFFF;
    font-weight: 600;
}
QPushButton {
    background-color: #222838;
    color: #E8ECF4;
    border: 1px solid #30394F;
    border-radius: 9px;
    padding: 7px 14px;
    font-size: 13px;
}
QPushButton:hover {
    background-color: #2B3347;
    border-color: #465475;
}
QPushButton:pressed {
    background-color: #1D2330;
}
QPushButton#PrimaryBtn {
    background-color: #3B82F6;
    color: #FFFFFF;
    border: none;
    font-weight: 600;
}
QPushButton#PrimaryBtn:hover {
    background-color: #2563EB;
}
QPushButton#DangerBtn {
    background-color: #3A2229;
    color: #FDA4AF;
    border: 1px solid #6B2D3E;
}
QPushButton#DangerBtn:hover {
    background-color: #4D2833;
}
QPushButton#VoiceBtn {
    background-color: #2563EB;
    color: #FFFFFF;
    border: none;
    border-radius: 20px;
    font-weight: 600;
    padding: 8px 18px;
}
QPushButton#VoiceBtn:hover {
    background-color: #1D4ED8;
}
QPushButton#VoiceBtn[active="true"] {
    background-color: #EF4444;
}
QTextEdit, QLineEdit, QPlainTextEdit, QComboBox, QSpinBox, QDoubleSpinBox {
    background-color: #1C212D;
    color: #F1F5F9;
    border: 1px solid #2E374D;
    border-radius: 10px;
    padding: 7px 10px;
    selection-background-color: #3B82F6;
}
QTextEdit:focus, QLineEdit:focus, QPlainTextEdit:focus, QComboBox:focus {
    border-color: #3B82F6;
}
QComboBox::drop-down {
    border: none;
    width: 24px;
}
QComboBox QAbstractItemView {
    background-color: #1C212D;
    color: #F1F5F9;
    border: 1px solid #30394F;
    selection-background-color: #263450;
}
QScrollArea {
    background-color: #12151C;
    border: none;
}
QScrollBar:vertical {
    background: transparent;
    width: 8px;
    margin: 2px;
}
QScrollBar::handle:vertical {
    background: #2D3548;
    border-radius: 4px;
    min-height: 24px;
}
QScrollBar::handle:vertical:hover {
    background: #424E6B;
}
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {
    height: 0px;
}
QTabWidget::pane {
    border: 1px solid #252B3B;
    border-radius: 10px;
    background-color: #171B24;
    padding: 8px;
}
QTabBar::tab {
    background-color: #1C212D;
    color: #9AA6BF;
    padding: 8px 18px;
    border-top-left-radius: 8px;
    border-top-right-radius: 8px;
    margin-right: 4px;
}
QTabBar::tab:selected {
    background-color: #263450;
    color: #FFFFFF;
    font-weight: 600;
}
QCheckBox {
    spacing: 8px;
    color: #D5DCEB;
}
QProgressBar {
    background-color: #1C212D;
    border: 1px solid #2E374D;
    border-radius: 7px;
    text-align: center;
    color: #FFFFFF;
    height: 20px;
}
QProgressBar::chunk {
    background-color: #3B82F6;
    border-radius: 6px;
}
QLabel#StatusPill {
    background-color: #1F2636;
    border: 1px solid #2F3A52;
    border-radius: 12px;
    padding: 4px 12px;
    color: #93C5FD;
    font-size: 12px;
}
QLabel#MutedLabel {
    color: #8894AC;
    font-size: 12px;
}
"""

LIGHT_QSS = """
QMainWindow, QDialog {
    background-color: #F5F7FB;
    color: #1E293B;
    font-family: "Microsoft YaHei UI", "Segoe UI", sans-serif;
    font-size: 14px;
}
QWidget {
    color: #1E293B;
    font-family: "Microsoft YaHei UI", "Segoe UI", sans-serif;
}
#Sidebar {
    background-color: #FFFFFF;
    border-right: 1px solid #E2E8F0;
}
#TopBar {
    background-color: #FFFFFF;
    border-bottom: 1px solid #E2E8F0;
}
#ComposerFrame {
    background-color: #FFFFFF;
    border-top: 1px solid #E2E8F0;
}
QListWidget#SessionList {
    background: transparent;
    border: none;
    outline: none;
    padding: 4px;
}
QListWidget#SessionList::item {
    background: transparent;
    color: #475569;
    padding: 10px 12px;
    border-radius: 10px;
    margin: 2px 4px;
}
QListWidget#SessionList::item:hover {
    background-color: #F1F5F9;
    color: #0F172A;
}
QListWidget#SessionList::item:selected {
    background-color: #E0ECFF;
    color: #1D4ED8;
    font-weight: 600;
}
QPushButton {
    background-color: #F1F5F9;
    color: #1E293B;
    border: 1px solid #CBD5E1;
    border-radius: 9px;
    padding: 7px 14px;
    font-size: 13px;
}
QPushButton:hover {
    background-color: #E2E8F0;
}
QPushButton#PrimaryBtn {
    background-color: #2563EB;
    color: #FFFFFF;
    border: none;
    font-weight: 600;
}
QPushButton#PrimaryBtn:hover {
    background-color: #1D4ED8;
}
QPushButton#DangerBtn {
    background-color: #FEE2E2;
    color: #B91C1C;
    border: 1px solid #FECACA;
}
QPushButton#VoiceBtn {
    background-color: #2563EB;
    color: #FFFFFF;
    border: none;
    border-radius: 20px;
    font-weight: 600;
    padding: 8px 18px;
}
QPushButton#VoiceBtn[active="true"] {
    background-color: #DC2626;
}
QTextEdit, QLineEdit, QPlainTextEdit, QComboBox, QSpinBox, QDoubleSpinBox {
    background-color: #FFFFFF;
    color: #0F172A;
    border: 1px solid #CBD5E1;
    border-radius: 10px;
    padding: 7px 10px;
}
QTextEdit:focus, QLineEdit:focus, QPlainTextEdit:focus, QComboBox:focus {
    border-color: #2563EB;
}
QScrollArea {
    background-color: #F5F7FB;
    border: none;
}
QTabWidget::pane {
    border: 1px solid #E2E8F0;
    border-radius: 10px;
    background-color: #FFFFFF;
    padding: 8px;
}
QTabBar::tab {
    background-color: #F1F5F9;
    color: #64748B;
    padding: 8px 18px;
    border-top-left-radius: 8px;
    border-top-right-radius: 8px;
    margin-right: 4px;
}
QTabBar::tab:selected {
    background-color: #E0ECFF;
    color: #1D4ED8;
    font-weight: 600;
}
QLabel#StatusPill {
    background-color: #EFF6FF;
    border: 1px solid #BFDBFE;
    border-radius: 12px;
    padding: 4px 12px;
    color: #1D4ED8;
    font-size: 12px;
}
QLabel#MutedLabel {
    color: #64748B;
    font-size: 12px;
}
"""


def get_stylesheet(theme: str) -> str:
    return LIGHT_QSS if theme == "light" else DARK_QSS
