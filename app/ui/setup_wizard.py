"""首次启动离线模型一键初始化向导（用于轻量安装包首次运行时自动拉取缺失模型）。"""

from __future__ import annotations

import threading
import time

from PySide6.QtCore import QThread, Signal
from PySide6.QtWidgets import (
    QDialog,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QVBoxLayout,
)

from app.downloader import AssetSpec, download_asset, get_missing_assets
from app.paths import BASE_DIR


class _DownloadThread(QThread):
    # 使用 object 传递 Python 任意精度整数，避免 Qt 32位 int 在 >2GB 文件时溢出成负数
    progress_sig = Signal(str, object, object, str)
    finished_sig = Signal(bool, str)

    def __init__(self, specs: list[AssetSpec]) -> None:
        super().__init__()
        self._specs = specs
        self._cancel = threading.Event()
        self._last_emit: dict[str, float] = {}

    def cancel(self) -> None:
        self._cancel.set()

    def _emit_throttled(self, aid: str, dl: int, tot: int, st: str) -> None:
        now = time.monotonic()
        if st == "下载中" and now - self._last_emit.get(aid, 0.0) < 0.1:
            return
        self._last_emit[aid] = now
        self.progress_sig.emit(aid, int(dl), int(tot), st)

    def run(self) -> None:
        try:
            for spec in self._specs:
                if self._cancel.is_set():
                    self.finished_sig.emit(False, "已取消下载")
                    return
                download_asset(
                    spec,
                    on_progress=self._emit_throttled,
                    cancel_check=self._cancel.is_set,
                )
            self.finished_sig.emit(True, "所有离线模型与引擎已全部就绪！")
        except InterruptedError:
            self.finished_sig.emit(False, "下载已暂停（支持断点续传，下次打开可继续）")
        except Exception as e:
            self.finished_sig.emit(False, f"下载出错：{e}")


class SetupWizardDialog(QDialog):
    """检测到本地模型缺失时自动弹出的一键下载向导。"""

    def __init__(self, include_llm: bool = True, parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle("星语语音助手 · 首次离线初始化")
        self.setMinimumWidth(560)
        self.setModal(True)

        self._missing = get_missing_assets(include_llm=include_llm)
        self._thread: _DownloadThread | None = None
        self._rows: dict[str, tuple[QLabel, QProgressBar]] = {}

        layout = QVBoxLayout(self)
        layout.setSpacing(12)
        layout.setContentsMargins(22, 20, 22, 20)

        total_mb = sum(s.size_mb for s in self._missing)
        title = QLabel("欢迎使用星语全离线桌面语音助手")
        title.setStyleSheet("font-size: 18px; font-weight: 700;")
        desc = QLabel(
            f"检测到本地缺少 {len(self._missing)} 项离线组件（预计共需下载 {total_mb / 1024:.2f} GB）。\n"
            f"所有文件仅保存到当前程序目录：{BASE_DIR}\n"
            "点击下方按钮即可自动从国内高速镜像下载并配置完成，支持断点续传，下载完成后即可永久离线使用。"
        )
        desc.setWordWrap(True)
        desc.setObjectName("MutedLabel")

        layout.addWidget(title)
        layout.addWidget(desc)

        for spec in self._missing:
            row_box = QVBoxLayout()
            row_box.setSpacing(4)
            lbl = QLabel(f"• {spec.name}（约 {spec.size_mb:.0f} MB） - 等待下载")
            bar = QProgressBar()
            bar.setRange(0, 100)
            bar.setValue(0)
            row_box.addWidget(lbl)
            row_box.addWidget(bar)
            layout.addLayout(row_box)
            self._rows[spec.id] = (lbl, bar)

        self._status_lbl = QLabel("准备就绪，请点击「一键下载并初始化」。")
        self._status_lbl.setObjectName("MutedLabel")
        layout.addWidget(self._status_lbl)

        btn_row = QHBoxLayout()
        btn_row.addStretch(1)
        self._cancel_btn = QPushButton("退出")
        self._cancel_btn.clicked.connect(self._on_cancel)
        self._start_btn = QPushButton("一键下载并初始化")
        self._start_btn.setObjectName("PrimaryBtn")
        self._start_btn.clicked.connect(self._on_start)
        btn_row.addWidget(self._cancel_btn)
        btn_row.addWidget(self._start_btn)
        layout.addLayout(btn_row)

    def _on_start(self) -> None:
        self._start_btn.setEnabled(False)
        self._cancel_btn.setText("取消下载")
        self._status_lbl.setText("正在高速下载离线组件，请稍候...")
        self._thread = _DownloadThread(self._missing)
        self._thread.progress_sig.connect(self._on_progress)
        self._thread.finished_sig.connect(self._on_finished)
        self._thread.start()

    def _on_progress(self, asset_id: str, downloaded: object, total: object, status: str) -> None:
        if asset_id not in self._rows:
            return
        dl_bytes = max(0, int(downloaded))
        tot_bytes = max(0, int(total))
        lbl, bar = self._rows[asset_id]
        pct = max(0, min(100, int(dl_bytes * 100 // tot_bytes))) if tot_bytes > 0 else 0
        bar.setValue(pct)
        dl_mb = dl_bytes / (1024 * 1024)
        tot_mb = tot_bytes / (1024 * 1024)
        spec_name = next((s.name for s in self._missing if s.id == asset_id), asset_id)
        lbl.setText(f"• {spec_name} - {status} ({dl_mb:.1f} / {tot_mb:.1f} MB)")

    def _on_finished(self, ok: bool, message: str) -> None:
        self._status_lbl.setText(message)
        if ok:
            self.accept()
        else:
            self._start_btn.setEnabled(True)
            self._cancel_btn.setText("退出")
            QMessageBox.warning(self, "初始化未完成", message)

    def _on_cancel(self) -> None:
        if self._thread and self._thread.isRunning():
            self._thread.cancel()
            self._thread.wait(3000)
        self.reject()
