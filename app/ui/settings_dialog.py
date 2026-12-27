"""全功能设置面板：唤醒与高精度离线 ASR、端点速度调优、本地 Qwen3-0.6B 与 API 调用、TTS 音色试听与 Agent 权限。"""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Callable

from PySide6.QtCore import Qt, QThread, Signal
from PySide6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QComboBox,
    QDialog,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QScrollArea,
    QSlider,
    QSpinBox,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from app.autostart import is_autostart_enabled, is_running_as_admin, relaunch_as_admin, set_autostart_enabled
from app.config import AppConfig, get_assistant_name, sync_system_prompt_name
from app.engine.audio_io import list_audio_devices
from app.engine.llm_client import diagnose_api_tool_calling
from app.engine.tts import KOKORO_ZH_SPEAKERS
from app.engine.vad_asr import list_available_asr_models
from app.tools import ToolRegistry, register_local_tools
from app.tools.local_tools import scan_installed_apps


class _AppScanThread(QThread):
    done_sig = Signal(object)

    def run(self) -> None:
        try:
            items = scan_installed_apps(max_items=350)
        except Exception:
            items = []
        self.done_sig.emit(items)


class _ScannedAppsDialog(QDialog):
    """自动扫描到的本机软件列表对话框：支持实时搜索、多选批量导入与双击快速填充。"""

    def __init__(self, items: list[dict[str, str]], parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle(f"自动扫描本机软件（共找到 {len(items)} 个）")
        self.setMinimumSize(760, 500)
        self._items = items
        self._selected_pairs: list[tuple[str, str]] = []

        layout = QVBoxLayout(self)
        layout.setContentsMargins(14, 14, 14, 14)
        layout.setSpacing(10)

        top_row = QHBoxLayout()
        self._search_edit = QLineEdit()
        self._search_edit.setPlaceholderText("输入关键词实时筛选软件名或路径（如：微信、VSCode、Steam）...")
        self._search_edit.textChanged.connect(self._filter_rows)
        select_all_btn = QPushButton("全选当前")
        select_all_btn.clicked.connect(lambda: self._set_visible_checked(True))
        unselect_btn = QPushButton("取消全选")
        unselect_btn.clicked.connect(lambda: self._set_visible_checked(False))
        top_row.addWidget(self._search_edit, 1)
        top_row.addWidget(select_all_btn)
        top_row.addWidget(unselect_btn)
        layout.addLayout(top_row)

        self._table = QTableWidget(len(items), 3)
        self._table.setHorizontalHeaderLabels(["软件名称（勾选导入，导入后可改简称）", "扫描到的程序路径", "来源"])
        self._table.horizontalHeader().setSectionResizeMode(0, QHeaderView.Interactive)
        self._table.horizontalHeader().setSectionResizeMode(1, QHeaderView.Stretch)
        self._table.horizontalHeader().setSectionResizeMode(2, QHeaderView.ResizeToContents)
        self._table.setColumnWidth(0, 220)
        self._table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self._table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self._table.cellDoubleClicked.connect(self._on_double_click)

        for r, item in enumerate(items):
            name_item = QTableWidgetItem(item["name"])
            name_item.setFlags(name_item.flags() | Qt.ItemIsUserCheckable)
            name_item.setCheckState(Qt.Unchecked)
            path_item = QTableWidgetItem(item["path"])
            src_item = QTableWidgetItem(item["source"])
            self._table.setItem(r, 0, name_item)
            self._table.setItem(r, 1, path_item)
            self._table.setItem(r, 2, src_item)
        layout.addWidget(self._table, 1)

        tip = QLabel("提示：勾选多个软件点击「导入勾选」可批量加入别称表；也可以双击任意一行直接选中并导入。")
        tip.setObjectName("MutedLabel")
        layout.addWidget(tip)

        btn_row = QHBoxLayout()
        btn_row.addStretch(1)
        cancel_btn = QPushButton("取消")
        cancel_btn.clicked.connect(self.reject)
        ok_btn = QPushButton("导入勾选软件")
        ok_btn.setObjectName("PrimaryBtn")
        ok_btn.clicked.connect(self._on_confirm)
        btn_row.addWidget(cancel_btn)
        btn_row.addWidget(ok_btn)
        layout.addLayout(btn_row)

    def _filter_rows(self, keyword: str) -> None:
        kw = (keyword or "").strip().lower()
        for r in range(self._table.rowCount()):
            name = (self._table.item(r, 0).text() if self._table.item(r, 0) else "").lower()
            path = (self._table.item(r, 1).text() if self._table.item(r, 1) else "").lower()
            hide = bool(kw) and (kw not in name) and (kw not in path)
            self._table.setRowHidden(r, hide)

    def _set_visible_checked(self, checked: bool) -> None:
        state = Qt.Checked if checked else Qt.Unchecked
        for r in range(self._table.rowCount()):
            if not self._table.isRowHidden(r):
                it = self._table.item(r, 0)
                if it:
                    it.setCheckState(state)

    def _on_double_click(self, row: int, _col: int) -> None:
        n_it = self._table.item(row, 0)
        p_it = self._table.item(row, 1)
        if n_it and p_it:
            self._selected_pairs = [(n_it.text().strip(), p_it.text().strip())]
            self.accept()

    def _on_confirm(self) -> None:
        pairs: list[tuple[str, str]] = []
        for r in range(self._table.rowCount()):
            n_it = self._table.item(r, 0)
            p_it = self._table.item(r, 1)
            if n_it and p_it and n_it.checkState() == Qt.Checked:
                pairs.append((n_it.text().strip(), p_it.text().strip()))
        if not pairs:
            QMessageBox.information(self, "提示", "请先勾选至少一个软件，或直接双击某一行导入。")
            return
        self._selected_pairs = pairs
        self.accept()

    def get_selected_pairs(self) -> list[tuple[str, str]]:
        return list(self._selected_pairs)


def _wrap_scroll(inner: QWidget) -> QScrollArea:
    scroll = QScrollArea()
    scroll.setWidgetResizable(True)
    scroll.setFrameShape(QScrollArea.NoFrame)
    scroll.setWidget(inner)
    return scroll


class SettingsDialog(QDialog):
    def __init__(
        self,
        config: AppConfig,
        on_test_voice: Callable[[int, float, float], None] | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("设置 · 星语语音助手")
        self.setMinimumSize(740, 620)
        self._config = deepcopy(config)
        self._on_test_voice = on_test_voice

        root = QVBoxLayout(self)
        root.setContentsMargins(16, 16, 16, 16)
        root.setSpacing(12)

        tabs = QTabWidget()
        tabs.addTab(_wrap_scroll(self._build_voice_tab()), "唤醒与语音识别")
        tabs.addTab(_wrap_scroll(self._build_llm_tab()), "大模型与 API")
        tabs.addTab(_wrap_scroll(self._build_aliases_tab()), "软件名称修改")
        tabs.addTab(_wrap_scroll(self._build_agent_tab()), "Agent 与 MCP 桥接")
        tabs.addTab(_wrap_scroll(self._build_general_tab()), "界面与常规")
        root.addWidget(tabs)

        btn_row = QHBoxLayout()
        btn_row.addStretch(1)
        cancel_btn = QPushButton("取消")
        cancel_btn.clicked.connect(self.reject)
        save_btn = QPushButton("保存并立即生效")
        save_btn.setObjectName("PrimaryBtn")
        save_btn.clicked.connect(self._on_save)
        btn_row.addWidget(cancel_btn)
        btn_row.addWidget(save_btn)
        root.addLayout(btn_row)

    def _build_voice_tab(self) -> QWidget:
        w = QWidget()
        form = QFormLayout(w)
        form.setSpacing(10)

        self._wake_edit = QLineEdit("，".join(self._config.wake_words))
        self._wake_edit.setPlaceholderText("输入任意中文名字，多个用逗号隔开，例如：小星，你好小星，贾维斯")
        self._wake_edit.textChanged.connect(self._on_wake_words_changed)
        form.addRow("自定义中文唤醒词：", self._wake_edit)

        self._kws_thresh = QDoubleSpinBox()
        self._kws_thresh.setRange(0.05, 0.90)
        self._kws_thresh.setSingleStep(0.05)
        self._kws_thresh.setValue(self._config.kws_threshold)
        self._kws_thresh.setToolTip("越低越灵敏（更容易唤醒），越高越不容易误触发，推荐 0.20~0.35")
        form.addRow("唤醒灵敏度阈值：", self._kws_thresh)

        inputs, outputs = list_audio_devices()
        self._mic_combo = QComboBox()
        self._mic_combo.addItem("系统默认麦克风", None)
        for dev in inputs:
            self._mic_combo.addItem(dev.name, dev.index)
        idx = self._mic_combo.findData(self._config.audio_input_device)
        if idx >= 0:
            self._mic_combo.setCurrentIndex(idx)
        form.addRow("麦克风输入设备：", self._mic_combo)

        self._spk_combo = QComboBox()
        self._spk_combo.addItem("系统默认扬声器 / 耳机", None)
        for dev in outputs:
            self._spk_combo.addItem(dev.name, dev.index)
        idx = self._spk_combo.findData(self._config.audio_output_device)
        if idx >= 0:
            self._spk_combo.setCurrentIndex(idx)
        form.addRow("语音输出设备：", self._spk_combo)

        self._mode_combo = QComboBox()
        self._mode_combo.addItem("耳机模式（高灵敏度随时说话打断）", "headphone")
        self._mode_combo.addItem("外放音箱模式（延迟对齐回声抑制防自我打断）", "speaker")
        idx = self._mode_combo.findData(self._config.speaker_mode)
        if idx >= 0:
            self._mode_combo.setCurrentIndex(idx)
        form.addRow("听音场景模式：", self._mode_combo)

        self._barge_in_cb = QCheckBox("允许在 AI 播报语音时直接开口打断（内置预缓冲防丢首字）")
        self._barge_in_cb.setChecked(self._config.barge_in_enabled)
        form.addRow("语音打断：", self._barge_in_cb)

        # === ASR 准确率与响应速度调优 ===
        self._asr_lang_combo = QComboBox()
        self._asr_lang_combo.addItem("中文优先（推荐 · 兼顾中英混说，显著减少误判日韩粤语）", "zh")
        self._asr_lang_combo.addItem("多语种自动检测（auto）", "auto")
        self._asr_lang_combo.addItem("English 优先（en）", "en")
        self._asr_lang_combo.addItem("粤语优先（yue）", "yue")
        self._asr_lang_combo.addItem("日语优先（ja）", "ja")
        self._asr_lang_combo.addItem("韩语优先（ko）", "ko")
        idx = self._asr_lang_combo.findData(getattr(self._config, "asr_language", "zh"))
        if idx >= 0:
            self._asr_lang_combo.setCurrentIndex(idx)
        form.addRow("语音识别语言：", self._asr_lang_combo)

        asr_row = QHBoxLayout()
        self._asr_model_combo = QComboBox()
        self._asr_model_combo.addItem("自动择优（推荐）", "auto")
        self._asr_model_combo.addItem("SenseVoice-Small（全能快速）", "sense_voice")
        self._asr_model_combo.addItem("Paraformer-zh（普通话高精度）", "paraformer")
        self._asr_model_combo.addItem("FunASR-Nano（支持原生热词）", "funasr_nano")
        self._asr_model_combo.addItem("Qwen3-ASR（支持原生热词）", "qwen3_asr")
        idx = self._asr_model_combo.findData(getattr(self._config, "asr_model_type", "auto"))
        if idx >= 0:
            self._asr_model_combo.setCurrentIndex(idx)

        self._asr_prec_combo = QComboBox()
        self._asr_prec_combo.addItem("自动精度", "auto")
        self._asr_prec_combo.addItem("Int8 极速", "int8")
        self._asr_prec_combo.addItem("FP32 高精度", "fp32")
        idx = self._asr_prec_combo.findData(getattr(self._config, "asr_precision", "auto"))
        if idx >= 0:
            self._asr_prec_combo.setCurrentIndex(idx)
        asr_row.addWidget(self._asr_model_combo, 2)
        asr_row.addWidget(self._asr_prec_combo, 1)
        form.addRow("离线 ASR 模型与精度：", asr_row)

        avail_asr = list_available_asr_models()
        avail_txt = (
            "已检测到本地模型：" + " / ".join(m["name"] for m in avail_asr[:3])
            if avail_asr
            else "当前 models/asr 目录暂无模型文件，运行 scripts/download_assets.py 即可拉取"
        )
        asr_hint = QLabel(avail_txt)
        asr_hint.setWordWrap(True)
        asr_hint.setObjectName("MutedLabel")
        form.addRow("", asr_hint)

        vad_row = QHBoxLayout()
        self._silence_spin = QDoubleSpinBox()
        self._silence_spin.setRange(0.35, 2.00)
        self._silence_spin.setSingleStep(0.05)
        self._silence_spin.setSuffix(" 秒")
        self._silence_spin.setValue(float(getattr(self._config, "silence_timeout_sec", 0.50)))
        self._silence_spin.setToolTip("说完话后的静默判定时长：0.50s 极速响应 / 0.65s 均衡推荐 / 1.00s 慢语速宽松")

        self._vad_thresh_spin = QDoubleSpinBox()
        self._vad_thresh_spin.setRange(0.20, 0.85)
        self._vad_thresh_spin.setSingleStep(0.03)
        self._vad_thresh_spin.setPrefix("VAD阈值 ")
        self._vad_thresh_spin.setValue(float(getattr(self._config, "vad_threshold", 0.42)))
        self._vad_thresh_spin.setToolTip("越低越容易拾取轻声说话，嘈杂环境可适当提高至 0.50~0.60")
        vad_row.addWidget(self._silence_spin, 1)
        vad_row.addWidget(self._vad_thresh_spin, 1)
        form.addRow("端点响应速度与灵敏度：", vad_row)

        self._asr_enhance_cb = QCheckBox("开启音频增强前处理（80Hz 去底噪 + 响度归一化 + 首尾防吞字）")
        self._asr_enhance_cb.setChecked(bool(getattr(self._config, "asr_enable_audio_enhance", True)))
        form.addRow("语音识别增强：", self._asr_enhance_cb)

        self._fast_local_cb = QCheckBox("开启高频本地指令直达快车道（查时间、调音量、控播音乐毫秒级免经模型响应）")
        self._fast_local_cb.setChecked(bool(getattr(self._config, "enable_fast_local_commands", True)))
        form.addRow("极速指令响应：", self._fast_local_cb)

        self._hotwords_edit = QLineEdit("，".join(getattr(self._config, "asr_hotwords", []) or []))
        self._hotwords_edit.setPlaceholderText("逗号隔开，支持专有名词与「误识别=正确词」，如：星语，Antigravity，扣扣音乐=QQ音乐")
        form.addRow("识别热词与同音纠错：", self._hotwords_edit)

        self._conv_timeout = QDoubleSpinBox()
        self._conv_timeout.setRange(4.0, 60.0)
        self._conv_timeout.setSingleStep(1.0)
        self._conv_timeout.setSuffix(" 秒")
        self._conv_timeout.setValue(self._config.conversation_timeout_sec)
        form.addRow("连续对话沉默休眠：", self._conv_timeout)

        # TTS 音色与试听
        tts_row = QHBoxLayout()
        self._voice_combo = QComboBox()
        for sid, label in KOKORO_ZH_SPEAKERS:
            self._voice_combo.addItem(label, sid)
        idx = self._voice_combo.findData(self._config.tts_speaker_id)
        if idx >= 0:
            self._voice_combo.setCurrentIndex(idx)
        test_btn = QPushButton("🔊 试听音色")
        test_btn.clicked.connect(self._on_click_test_voice)
        tts_row.addWidget(self._voice_combo, 1)
        tts_row.addWidget(test_btn)
        form.addRow("离线朗读音色：", tts_row)

        self._speed_spin = QDoubleSpinBox()
        self._speed_spin.setRange(0.7, 1.6)
        self._speed_spin.setSingleStep(0.05)
        self._speed_spin.setValue(self._config.tts_speed)
        form.addRow("朗读语速：", self._speed_spin)

        vol_row = QHBoxLayout()
        self._vol_slider = QSlider(Qt.Horizontal)
        self._vol_slider.setRange(20, 200)
        self._vol_slider.setSingleStep(10)
        self._vol_slider.setPageStep(10)
        init_vol_pct = max(20, min(200, int(round(self._config.tts_volume * 100))))
        self._vol_slider.setValue(init_vol_pct)
        self._vol_label = QLabel(f"{init_vol_pct}%")
        self._vol_label.setMinimumWidth(46)
        self._vol_slider.valueChanged.connect(lambda v: self._vol_label.setText(f"{v}%"))
        vol_row.addWidget(self._vol_slider, 1)
        vol_row.addWidget(self._vol_label)
        form.addRow("播报音量：", vol_row)

        self._beep_cb = QCheckBox("唤醒与自动休眠时播放轻柔提示音")
        self._beep_cb.setChecked(self._config.play_beep)
        form.addRow("提示音：", self._beep_cb)

        self._wake_reply_cb = QCheckBox("语音唤醒时自动回复激活语音（如“我在”、“我在呢”、“请说”）")
        self._wake_reply_cb.setChecked(self._config.wake_reply_enabled)
        form.addRow("唤醒语音回应：", self._wake_reply_cb)

        self._wake_reply_edit = QLineEdit("，".join(self._config.wake_reply_phrases))
        self._wake_reply_edit.setPlaceholderText("多个用逗号隔开，自动轮换回复，例如：我在，我在呢，请说，嗯，我在")
        self._wake_reply_edit.setEnabled(self._config.wake_reply_enabled)
        self._wake_reply_cb.toggled.connect(self._wake_reply_edit.setEnabled)
        form.addRow("唤醒回应语：", self._wake_reply_edit)

        return w

    def _build_llm_tab(self) -> QWidget:
        w = QWidget()
        form = QFormLayout(w)
        form.setSpacing(10)

        self._llm_mode_combo = QComboBox()
        self._llm_mode_combo.addItem("本地离线模型（Qwen3-0.6B · 极致轻量）", "local")
        self._llm_mode_combo.addItem("API 调用（外部大模型接口）", "openai_api")
        cur_mode = self._config.llm_mode if self._config.llm_mode in ("local", "openai_api") else "local"
        idx = self._llm_mode_combo.findData(cur_mode)
        if idx >= 0:
            self._llm_mode_combo.setCurrentIndex(idx)
        form.addRow("大模型运行模式：", self._llm_mode_combo)

        # === 本地轻量模型配置（默认 Qwen3-0.6B）===
        local_model_lbl = QLabel("Qwen3-0.6B-Q4_K_M.gguf（约 397 MB · 极致轻量本地离线推理）")
        local_model_lbl.setObjectName("MutedLabel")
        form.addRow("本地离线模型：", local_model_lbl)

        self._idle_unload_spin = QSpinBox()
        self._idle_unload_spin.setRange(0, 120)
        self._idle_unload_spin.setSuffix(" 分钟（0 表示常驻显存）")
        self._idle_unload_spin.setValue(self._config.llm_idle_unload_minutes)
        form.addRow("闲置自动释放显存：", self._idle_unload_spin)

        self._ctx_spin = QSpinBox()
        self._ctx_spin.setRange(2048, 16384)
        self._ctx_spin.setSingleStep(1024)
        self._ctx_spin.setValue(self._config.llm_ctx_size)
        form.addRow("上下文长度：", self._ctx_spin)

        self._thinking_cb = QCheckBox("开启 Qwen3 深度思考（关闭时语音回复更快，推荐关闭）")
        self._thinking_cb.setChecked(self._config.llm_enable_thinking)
        form.addRow("推理模式：", self._thinking_cb)

        # === 外部 API 调用配置 ===
        self._api_url_edit = QLineEdit(self._config.api_base_url)
        self._api_url_edit.setPlaceholderText("例如：https://api.deepseek.com/v1")
        form.addRow("API 地址：", self._api_url_edit)

        self._api_key_edit = QLineEdit(self._config.api_key)
        self._api_key_edit.setEchoMode(QLineEdit.Password)
        self._api_key_edit.setPlaceholderText("仅在切换到 API 调用模式时需要填写")
        form.addRow("API Key：", self._api_key_edit)

        self._api_model_edit = QLineEdit(self._config.api_model)
        self._api_model_edit.setPlaceholderText("例如：deepseek-chat / gemini-4-hydrogen")
        form.addRow("API 模型名：", self._api_model_edit)

        tool_mode_row = QHBoxLayout()
        self._tool_mode_combo = QComboBox()
        self._tool_mode_combo.addItem("自动检测（推荐 · 优先原生，不支持则自动切兼容指令）", "auto")
        self._tool_mode_combo.addItem("兼容指令模式（适用所有云端 API / 中转站）", "prompt")
        self._tool_mode_combo.addItem("仅原生 Function Calling", "native")
        idx = self._tool_mode_combo.findData(self._config.llm_tool_call_mode)
        if idx >= 0:
            self._tool_mode_combo.setCurrentIndex(idx)
        self._test_api_btn = QPushButton("🔍 测试 API 与工具")
        self._test_api_btn.clicked.connect(self._on_test_api)
        tool_mode_row.addWidget(self._tool_mode_combo, 1)
        tool_mode_row.addWidget(self._test_api_btn)
        form.addRow("电脑工具调用协议：", tool_mode_row)

        self._prompt_edit = QPlainTextEdit(self._config.effective_system_prompt)
        self._prompt_edit.setMaximumHeight(90)
        form.addRow("助手人设提示词：", self._prompt_edit)

        return w

    def _on_wake_words_changed(self, text: str) -> None:
        if not hasattr(self, "_prompt_edit"):
            return
        raw_words = text.replace("，", ",").replace("、", ",")
        words = [x.strip() for x in raw_words.split(",") if x.strip()]
        if not words:
            return
        new_name = get_assistant_name(words)
        cur_prompt = self._prompt_edit.toPlainText()
        updated = sync_system_prompt_name(cur_prompt, new_name)
        if updated != cur_prompt:
            self._prompt_edit.setPlainText(updated)

    @staticmethod
    def _infer_orig_app_name(target: str, fallback: str = "") -> str:
        t = (target or "").strip().strip('"')
        if t and ("\\" in t or "/" in t or t.lower().endswith((".exe", ".lnk", ".bat", ".cmd"))):
            stem = Path(t).stem.strip()
            if stem:
                return stem
        return t or (fallback or "").strip()

    def _build_aliases_tab(self) -> QWidget:
        w = QWidget()
        layout = QVBoxLayout(w)
        layout.setSpacing(10)

        intro_row = QHBoxLayout()
        intro = QLabel(
            "软件名称修改与别称设置：第一列显示软件原有名称（不可修改），双击第二列可编辑自定义的语音别称或简称（多个用逗号隔开）。\n"
            "点击右侧「🔍 自动扫描本机软件」可一键扫描本机程序路径并批量导入；设置后直接喊「打开/启动 + 别称」即可毫秒级启动。"
        )
        intro.setWordWrap(True)
        intro.setObjectName("MutedLabel")
        self._scan_apps_btn = QPushButton("🔍 自动扫描本机软件")
        self._scan_apps_btn.setObjectName("PrimaryBtn")
        self._scan_apps_btn.clicked.connect(self._on_scan_installed_apps)
        intro_row.addWidget(intro, 1)
        intro_row.addWidget(self._scan_apps_btn)
        layout.addLayout(intro_row)

        self._alias_table = QTableWidget(0, 3)
        self._alias_table.setHorizontalHeaderLabels(
            ["软件原有名称（不可修改）", "软件别称 / 简称（双击编辑）", "目标软件名或程序路径"]
        )
        self._alias_table.horizontalHeader().setSectionResizeMode(0, QHeaderView.Interactive)
        self._alias_table.horizontalHeader().setSectionResizeMode(1, QHeaderView.Interactive)
        self._alias_table.horizontalHeader().setSectionResizeMode(2, QHeaderView.Stretch)
        self._alias_table.setColumnWidth(0, 175)
        self._alias_table.setColumnWidth(1, 175)
        self._alias_table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self._alias_table.setMinimumHeight(240)

        saved_entries = getattr(self._config, "custom_app_entries", None) or []
        if saved_entries:
            for entry in saved_entries:
                if not isinstance(entry, dict):
                    continue
                orig = str(entry.get("orig_name") or "").strip()
                al = str(entry.get("aliases") or "").strip()
                tgt = str(entry.get("target") or "").strip()
                if tgt:
                    self._append_alias_row(orig or self._infer_orig_app_name(tgt, al), al, tgt)
        else:
            # 兼容旧版 custom_app_aliases（无 custom_app_entries 时按 target 聚合迁移）
            grouped: dict[str, tuple[str, list[str]]] = {}
            for alias, target in (getattr(self._config, "custom_app_aliases", None) or {}).items():
                ak = str(alias or "").strip()
                av = str(target or "").strip()
                if not ak or not av:
                    continue
                tkey = av.lower()
                if tkey not in grouped:
                    orig = self._infer_orig_app_name(av, ak)
                    grouped[tkey] = (orig, [])
                orig_name, al_list = grouped[tkey]
                if ak.lower() != orig_name.lower() and ak not in al_list:
                    al_list.append(ak)
            for tkey, (orig_name, al_list) in grouped.items():
                # 找到原始大小写的 target
                raw_target = next(
                    (str(v).strip() for v in (self._config.custom_app_aliases or {}).values() if str(v).strip().lower() == tkey),
                    tkey,
                )
                self._append_alias_row(orig_name, "，".join(al_list), raw_target)
        layout.addWidget(self._alias_table, 1)

        add_row = QHBoxLayout()
        add_row.setSpacing(6)
        self._alias_key_edit = QLineEdit()
        self._alias_key_edit.setPlaceholderText("别称/简称（多个逗号隔开），如：写代码，编程")
        self._alias_val_edit = QLineEdit()
        self._alias_val_edit.setPlaceholderText("目标软件名或程序路径，如：VSCode 或 D:\\...\\app.exe")
        browse_btn = QPushButton("📁 浏览")
        browse_btn.setToolTip("选择本机 .exe / .lnk / .bat 程序路径")
        browse_btn.clicked.connect(self._on_browse_alias_target)
        add_btn = QPushButton("+ 添加/更新")
        add_btn.setObjectName("PrimaryBtn")
        add_btn.clicked.connect(self._on_add_alias_row)
        del_btn = QPushButton("删除选中")
        del_btn.clicked.connect(self._on_delete_alias_row)
        add_row.addWidget(self._alias_key_edit, 1)
        add_row.addWidget(self._alias_val_edit, 2)
        add_row.addWidget(browse_btn)
        add_row.addWidget(add_btn)
        add_row.addWidget(del_btn)
        layout.addLayout(add_row)
        return w

    def _make_readonly_item(self, text: str) -> QTableWidgetItem:
        item = QTableWidgetItem(text)
        item.setFlags(item.flags() & ~Qt.ItemIsEditable)
        return item

    def _append_alias_row(self, orig_name: str, aliases_text: str, target: str) -> None:
        row = self._alias_table.rowCount()
        self._alias_table.insertRow(row)
        self._alias_table.setItem(row, 0, self._make_readonly_item(orig_name))
        self._alias_table.setItem(row, 1, QTableWidgetItem(aliases_text))
        self._alias_table.setItem(row, 2, QTableWidgetItem(target))

    def _on_scan_installed_apps(self) -> None:
        self._scan_apps_btn.setEnabled(False)
        self._scan_apps_btn.setText("扫描中...")
        self._scan_thread = _AppScanThread(self)
        self._scan_thread.done_sig.connect(self._on_scan_installed_apps_done)
        self._scan_thread.start()

    def _on_scan_installed_apps_done(self, items: object) -> None:
        self._scan_apps_btn.setEnabled(True)
        self._scan_apps_btn.setText("🔍 自动扫描本机软件")
        apps = items if isinstance(items, list) else []
        if not apps:
            QMessageBox.information(self, "扫描结果", "未扫描到可导入的本机软件，请尝试手动浏览选择 .exe 路径。")
            return
        dlg = _ScannedAppsDialog(apps, parent=self)
        if dlg.exec() == QDialog.Accepted:
            pairs = dlg.get_selected_pairs()
            if len(pairs) == 1:
                orig_name, target = pairs[0]
                self._upsert_alias_row(orig_name, "", target)
                self._alias_key_edit.clear()
                self._alias_val_edit.setText(target)
            else:
                for orig_name, target in pairs:
                    self._upsert_alias_row(orig_name, "", target)

    def _upsert_alias_row(self, orig_name: str, aliases_text: str, target: str) -> None:
        norm_tgt = target.strip().lower()
        norm_orig = orig_name.strip().lower()
        for r in range(self._alias_table.rowCount()):
            o_item = self._alias_table.item(r, 0)
            a_item = self._alias_table.item(r, 1)
            t_item = self._alias_table.item(r, 2)
            cur_orig = (o_item.text().strip().lower() if o_item else "")
            cur_tgt = (t_item.text().strip().lower() if t_item else "")
            if (norm_tgt and cur_tgt == norm_tgt) or (norm_orig and cur_orig == norm_orig):
                if aliases_text.strip():
                    existing = (a_item.text().strip() if a_item else "")
                    merged = [
                        x.strip()
                        for x in (existing.replace("，", ",").replace("、", ",") + "," + aliases_text.replace("，", ",").replace("、", ",")).split(",")
                        if x.strip()
                    ]
                    dedup = list(dict.fromkeys(merged))
                    self._alias_table.setItem(r, 1, QTableWidgetItem("，".join(dedup)))
                self._alias_table.setItem(r, 2, QTableWidgetItem(target))
                return
        self._append_alias_row(orig_name, aliases_text, target)

    def _on_browse_alias_target(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            "选择要启动的程序或快捷方式",
            "",
            "可执行程序与快捷方式 (*.exe *.lnk *.bat *.cmd);;所有文件 (*.*)",
        )
        if path:
            self._alias_val_edit.setText(path)

    def _on_add_alias_row(self) -> None:
        raw_aliases = self._alias_key_edit.text().replace("，", ",").replace("、", ",")
        aliases = [x.strip() for x in raw_aliases.split(",") if x.strip()]
        target = self._alias_val_edit.text().strip().strip('"')
        if not target:
            QMessageBox.information(self, "提示", "请先填写或浏览选择「目标软件名或程序路径」。")
            return
        orig_name = self._infer_orig_app_name(target, aliases[0] if aliases else target)
        self._upsert_alias_row(orig_name, "，".join(aliases), target)
        self._alias_key_edit.clear()
        self._alias_val_edit.clear()

    def _on_delete_alias_row(self) -> None:
        rows = sorted({idx.row() for idx in self._alias_table.selectedIndexes()}, reverse=True)
        for r in rows:
            self._alias_table.removeRow(r)

    def _collect_alias_entries_and_map(self) -> tuple[list[dict[str, str]], dict[str, str]]:
        entries: list[dict[str, str]] = []
        alias_map: dict[str, str] = {}
        for r in range(self._alias_table.rowCount()):
            o_item = self._alias_table.item(r, 0)
            a_item = self._alias_table.item(r, 1)
            t_item = self._alias_table.item(r, 2)
            orig = o_item.text().strip() if o_item else ""
            al_raw = a_item.text().strip() if a_item else ""
            tgt = t_item.text().strip().strip('"') if t_item else ""
            if not tgt:
                continue
            if not orig:
                orig = self._infer_orig_app_name(tgt, al_raw)
            entries.append({"orig_name": orig, "aliases": al_raw, "target": tgt})
            # 既保留原名映射（可直接按原名启动），也展开第二列所有自定义别称/简称
            if orig:
                alias_map[orig] = tgt
            for part in al_raw.replace("，", ",").replace("、", ",").split(","):
                p = part.strip()
                if p:
                    alias_map[p] = tgt
        return entries, alias_map

    def _build_agent_tab(self) -> QWidget:
        w = QWidget()
        layout = QVBoxLayout(w)
        layout.setSpacing(12)

        self._local_tools_cb = QCheckBox("启用离线电脑操控工具（打开软件、QQ音乐播控、调音量、查显卡/电量、备忘录、定时提醒、锁屏）")
        self._local_tools_cb.setChecked(self._config.enable_local_tools)

        self._web_tools_cb = QCheckBox("启用可选联网工具（查实时天气、网页搜索、浏览器打开网址；断网自动提示）")
        self._web_tools_cb.setChecked(self._config.enable_web_tools)

        self._auto_web_cb = QCheckBox("智能自主判断联网查证（问到天气、明星艺人、影视作品、实时新闻或百科事实时自动联网检索，防止胡编乱造）")
        self._auto_web_cb.setChecked(getattr(self._config, "auto_web_search", True))

        self._ag_tools_cb = QCheckBox("启用 Antigravity 平台任务工具（语音随时说“让 Antigravity 帮我写/查...”派发或查询平台对话）")
        self._ag_tools_cb.setChecked(bool(getattr(self._config, "enable_antigravity_tools", True)))

        bridge_row = QHBoxLayout()
        self._bridge_cb = QCheckBox("启用本地 MCP 协同桥接服务（仅监听 127.0.0.1，供 Antigravity MCP 复用已加载语音引擎）")
        self._bridge_cb.setChecked(bool(getattr(self._config, "enable_local_bridge", True)))
        self._bridge_port_spin = QSpinBox()
        self._bridge_port_spin.setRange(1024, 65535)
        self._bridge_port_spin.setValue(int(getattr(self._config, "local_bridge_port", 18088) or 18088))
        self._bridge_port_spin.setPrefix("端口 ")
        self._bridge_port_spin.setEnabled(self._bridge_cb.isChecked())
        self._bridge_cb.toggled.connect(self._bridge_port_spin.setEnabled)
        bridge_row.addWidget(self._bridge_cb, 1)
        bridge_row.addWidget(self._bridge_port_spin)

        self._confirm_danger_cb = QCheckBox("执行高危电脑操作（关机、息屏、重启、锁屏、睡眠、关闭软件）前二次确认（支持直接语音说“确认/取消”）")
        self._confirm_danger_cb.setChecked(self._config.confirm_dangerous_tools)

        tip = QLabel(
            "提示：支持本地控制 + Antigravity 双向协同：\n"
            "• 语音控制电脑：“帮我打开计算器” / “把音量调到 40” / “播放周杰伦的晴天” / “下一首”\n"
            "• 语音联动 Antigravity：“让 Antigravity 帮我检查项目测试” / “查看 Antigravity 最近的对话”\n"
            "• 在 Antigravity 中启用工作区插件 .agents/plugins/xingyu-voice（或运行 scripts/setup_antigravity_mcp.py），即可直接调用 xingyu_speak / xingyu_listen / xingyu_desktop_tool 等 MCP 工具。"
        )
        tip.setWordWrap(True)
        tip.setObjectName("MutedLabel")

        layout.addWidget(self._local_tools_cb)
        layout.addWidget(self._web_tools_cb)
        layout.addWidget(self._auto_web_cb)
        layout.addWidget(self._ag_tools_cb)
        layout.addLayout(bridge_row)
        layout.addWidget(self._confirm_danger_cb)
        layout.addWidget(tip)
        layout.addStretch(1)
        return w

    def _build_general_tab(self) -> QWidget:
        w = QWidget()
        form = QFormLayout(w)
        form.setSpacing(12)

        self._theme_combo = QComboBox()
        self._theme_combo.addItem("深邃暗色主题（推荐）", "dark")
        self._theme_combo.addItem("清爽浅色主题", "light")
        idx = self._theme_combo.findData(self._config.theme)
        if idx >= 0:
            self._theme_combo.setCurrentIndex(idx)
        form.addRow("界面主题：", self._theme_combo)

        self._tray_cb = QCheckBox("点击窗口右上角关闭时最小化到系统托盘继续后台监听")
        self._tray_cb.setChecked(self._config.minimize_to_tray)
        form.addRow("后台常驻：", self._tray_cb)

        self._auto_listen_cb = QCheckBox("启动软件后自动开启麦克风待机监听")
        self._auto_listen_cb.setChecked(self._config.auto_listen_on_start)
        form.addRow("启动监听：", self._auto_listen_cb)

        self._auto_start_cb = QCheckBox("开机自动启动（随 Windows 登录自动在后台托盘待机）")
        self._auto_start_cb.setChecked(is_autostart_enabled())
        form.addRow("开机自启：", self._auto_start_cb)

        admin_box = QVBoxLayout()
        admin_box.setSpacing(6)
        self._run_as_admin_cb = QCheckBox("启动时请求以管理员身份运行（启动需提权软件时不再重复弹 UAC）")
        self._run_as_admin_cb.setChecked(bool(getattr(self._config, "run_as_admin", False)))
        admin_now = is_running_as_admin()
        admin_sub_row = QHBoxLayout()
        admin_sub_row.setSpacing(10)
        self._admin_status_lbl = QLabel("当前状态：管理员权限" if admin_now else "当前状态：普通权限")
        self._admin_status_lbl.setObjectName("MutedLabel")
        self._relaunch_admin_btn = QPushButton("🛡 立即以管理员重启")
        self._relaunch_admin_btn.setVisible(not admin_now)
        self._relaunch_admin_btn.clicked.connect(self._on_relaunch_as_admin_now)
        admin_sub_row.addWidget(self._admin_status_lbl)
        admin_sub_row.addWidget(self._relaunch_admin_btn)
        admin_sub_row.addStretch(1)
        admin_box.addWidget(self._run_as_admin_cb)
        admin_box.addLayout(admin_sub_row)
        form.addRow("管理员权限：", admin_box)

        hk_lbl = QLabel("Alt + Space（任意窗口下按下即可立刻唤醒语音对话）")
        hk_lbl.setObjectName("MutedLabel")
        form.addRow("全局唤醒快捷键：", hk_lbl)

        return w

    def _on_click_test_voice(self) -> None:
        if self._on_test_voice:
            sid = int(self._voice_combo.currentData())
            spd = float(self._speed_spin.value())
            vol = self._vol_slider.value() / 100.0
            self._on_test_voice(sid, spd, vol)

    def _on_test_api(self) -> None:
        self._test_api_btn.setEnabled(False)
        self._test_api_btn.setText("测试中...")
        self.repaint()
        try:
            reg = ToolRegistry()
            register_local_tools(reg)
            ok, rec_mode, msg = diagnose_api_tool_calling(
                api_base_url=self._api_url_edit.text(),
                api_key=self._api_key_edit.text(),
                api_model=self._api_model_edit.text(),
                tool_registry=reg,
            )
            if ok and rec_mode in ("native", "prompt"):
                idx = self._tool_mode_combo.findData(rec_mode)
                if idx >= 0:
                    self._tool_mode_combo.setCurrentIndex(idx)
                QMessageBox.information(self, "API 与工具调用检测", msg)
            else:
                QMessageBox.warning(self, "API 与工具调用检测", msg)
        finally:
            self._test_api_btn.setEnabled(True)
            self._test_api_btn.setText("🔍 测试 API 与工具")

    def _on_save(self) -> None:
        raw_words = self._wake_edit.text().replace("，", ",").replace("、", ",")
        words = [x.strip() for x in raw_words.split(",") if x.strip()]
        if not words:
            words = ["小星"]

        self._config.wake_words = words
        self._config.kws_threshold = float(self._kws_thresh.value())
        self._config.audio_input_device = self._mic_combo.currentData()
        self._config.audio_output_device = self._spk_combo.currentData()
        self._config.speaker_mode = str(self._mode_combo.currentData())
        self._config.barge_in_enabled = self._barge_in_cb.isChecked()
        self._config.asr_language = str(self._asr_lang_combo.currentData())
        self._config.asr_model_type = str(self._asr_model_combo.currentData())
        self._config.asr_precision = str(self._asr_prec_combo.currentData())
        self._config.silence_timeout_sec = float(self._silence_spin.value())
        self._config.vad_threshold = float(self._vad_thresh_spin.value())
        self._config.asr_enable_audio_enhance = self._asr_enhance_cb.isChecked()
        self._config.enable_fast_local_commands = self._fast_local_cb.isChecked()
        raw_hw = self._hotwords_edit.text().replace("，", ",").replace("、", ",")
        self._config.asr_hotwords = [x.strip() for x in raw_hw.split(",") if x.strip()]
        self._config.conversation_timeout_sec = float(self._conv_timeout.value())
        self._config.tts_speaker_id = int(self._voice_combo.currentData())
        self._config.tts_speed = float(self._speed_spin.value())
        self._config.tts_volume = round(self._vol_slider.value() / 100.0, 2)
        self._config.play_beep = self._beep_cb.isChecked()
        self._config.wake_reply_enabled = self._wake_reply_cb.isChecked()
        raw_replies = self._wake_reply_edit.text().replace("，", ",").replace("、", ",")
        reply_phrases = [x.strip() for x in raw_replies.split(",") if x.strip()]
        self._config.wake_reply_phrases = reply_phrases or ["我在", "我在呢", "请说", "嗯，我在"]

        self._config.llm_mode = str(self._llm_mode_combo.currentData())
        self._config.llm_model_file = "Qwen3-0.6B-Q4_K_M.gguf"
        self._config.llm_idle_unload_minutes = int(self._idle_unload_spin.value())
        self._config.llm_ctx_size = int(self._ctx_spin.value())
        self._config.llm_enable_thinking = self._thinking_cb.isChecked()
        self._config.api_base_url = self._api_url_edit.text().strip()
        self._config.api_key = self._api_key_edit.text().strip()
        self._config.api_model = self._api_model_edit.text().strip()
        self._config.llm_tool_call_mode = str(self._tool_mode_combo.currentData())
        self._config.system_prompt = sync_system_prompt_name(
            self._prompt_edit.toPlainText().strip(),
            get_assistant_name(words),
        )

        self._config.enable_local_tools = self._local_tools_cb.isChecked()
        self._config.enable_web_tools = self._web_tools_cb.isChecked()
        self._config.auto_web_search = self._auto_web_cb.isChecked()
        self._config.enable_antigravity_tools = self._ag_tools_cb.isChecked()
        self._config.enable_local_bridge = self._bridge_cb.isChecked()
        self._config.local_bridge_port = int(self._bridge_port_spin.value())
        self._config.confirm_dangerous_tools = self._confirm_danger_cb.isChecked()
        entries, alias_map = self._collect_alias_entries_and_map()
        self._config.custom_app_entries = entries
        self._config.custom_app_aliases = alias_map

        self._config.theme = str(self._theme_combo.currentData())
        self._config.minimize_to_tray = self._tray_cb.isChecked()
        self._config.auto_listen_on_start = self._auto_listen_cb.isChecked()
        self._config.run_as_admin = self._run_as_admin_cb.isChecked()
        want_autostart = self._auto_start_cb.isChecked()
        ok_as, err_as = set_autostart_enabled(want_autostart)
        if not ok_as:
            QMessageBox.warning(
                self,
                "开机自启设置提示",
                f"写入 Windows 开机自启项失败（可能被安全软件拦截）：\n{err_as}",
            )
            self._config.auto_start = is_autostart_enabled()
        else:
            self._config.auto_start = want_autostart

        self._config.save()
        if self._config.run_as_admin and not is_running_as_admin():
            ask = QMessageBox.question(
                self,
                "以管理员身份重启",
                "已开启「启动时请求以管理员身份运行」。\n是否立即以管理员身份重启星语语音助手使其马上生效？",
                QMessageBox.Yes | QMessageBox.No,
                QMessageBox.Yes,
            )
            if ask == QMessageBox.Yes:
                self._request_relaunch_admin = True
        self.accept()

    def _on_relaunch_as_admin_now(self) -> None:
        self._config.run_as_admin = True
        self._run_as_admin_cb.setChecked(True)
        self._config.save()
        self._request_relaunch_admin = True
        self.accept()

    def should_relaunch_as_admin(self) -> bool:
        return bool(getattr(self, "_request_relaunch_admin", False))

    def get_config(self) -> AppConfig:
        return self._config
