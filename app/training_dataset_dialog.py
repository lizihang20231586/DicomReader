# -*- coding: utf-8 -*-
"""AI 训练数据自动导出设置弹窗（大白话因果说明 + 弹窗内即时同步反馈）与后台同步线程。"""
from __future__ import annotations

import json
from pathlib import Path

from PySide6.QtCore import QThread, QUrl, Signal
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QVBoxLayout,
)

from app.privacy import PrivacyLabel, PrivacyLineEdit
from spine_reader.config import save_training_dataset_settings, training_dataset_settings
from spine_reader.measurements import MeasurementStore
from spine_reader.spinodyne import SpinodyneCache
from spine_reader.training_dataset import (
    STATE_FILENAME,
    DatasetSyncReport,
    TrainingDatasetExporter,
    validate_dataset_root,
)


class DatasetVolumeSyncWorker(QThread):
    """保存单条测量记录后在后台静默执行的单序列增量同步线程。"""

    finished_ok = Signal(object)   # DatasetSyncReport
    failed = Signal(str)

    def __init__(
        self,
        vol,
        store: MeasurementStore,
        *,
        data_root: str | Path | None = None,
        spinodyne_cache: SpinodyneCache | None = None,
        exporter: TrainingDatasetExporter | None = None,
        parent=None,
    ):
        super().__init__(parent)
        self._vol = vol
        self._store = store
        self._data_root = data_root
        self._exporter = exporter if exporter is not None else TrainingDatasetExporter(
            spinodyne_cache=spinodyne_cache,
        )

    def run(self):
        if self.isInterruptionRequested():
            return
        try:
            report = self._exporter.sync_volume(
                self._vol, self._store, data_root=self._data_root,
            )
            if not self.isInterruptionRequested():
                self.finished_ok.emit(report)
        except Exception as exc:  # noqa: BLE001
            if not self.isInterruptionRequested():
                self.failed.emit(str(exc))


class DatasetFullSyncWorker(QThread):
    """设置弹窗内全量扫描并导出训练数据的后台线程。"""

    progress = Signal(int, int, str)
    finished_ok = Signal(object)   # DatasetSyncReport
    failed = Signal(str)

    def __init__(
        self,
        exporter: TrainingDatasetExporter,
        store: MeasurementStore,
        *,
        data_root: str | Path | None = None,
        parent=None,
    ):
        super().__init__(parent)
        self._exporter = exporter
        self._store = store
        self._data_root = data_root

    def run(self):
        try:
            report = self._exporter.sync_all(
                self._store,
                data_root=self._data_root,
                progress_callback=lambda cur, tot, msg: self.progress.emit(cur, tot, msg),
                should_cancel=self.isInterruptionRequested,
            )
            if not self.isInterruptionRequested():
                self.finished_ok.emit(report)
        except Exception as exc:  # noqa: BLE001
            self.failed.emit(str(exc))


def read_dataset_stats(dataset_root: str | Path) -> dict:
    """轻量读取训练数据文件夹里的现有样本数，不扫描 DICOM。"""
    root = Path(dataset_root)
    state_file = root / STATE_FILENAME
    if not state_file.is_file():
        return {"initialized": False, "cases": 0, "patients": 0, "label_mode": "binary"}
    try:
        state = json.loads(state_file.read_text(encoding="utf-8"))
        cases = state.get("cases") or {}
        patients = {v.get("anon_patient_id") for v in cases.values() if isinstance(v, dict)}
        return {
            "initialized": True,
            "cases": len(cases),
            "patients": len(patients),
            "label_mode": state.get("label_mode") or "binary",
            "include_legacy": bool(state.get("include_legacy", True)),
            "include_spine_prior": bool(state.get("include_spine_prior", True)),
        }
    except (OSError, ValueError):
        return {"initialized": False, "cases": 0, "patients": 0, "label_mode": "binary"}


def read_dataset_summary_text(dataset_root: str | Path) -> str:
    stats = read_dataset_stats(dataset_root)
    if not stats["initialized"]:
        return "当前文件夹里还没有训练数据（点下方按钮会自动建好）。"
    return f"当前文件夹已存好：{stats['cases']} 例突出物勾画（共 {stats['patients']} 位病人）"


def _effect_label() -> QLabel:
    lbl = QLabel()
    lbl.setWordWrap(True)
    lbl.setStyleSheet(
        "color: #334155; background-color: #F8FAFC; border-left: 3px solid #0F766E; "
        "padding: 6px 9px; border-radius: 4px; font-size: 12px;"
    )
    return lbl


def _section_card() -> tuple[QFrame, QVBoxLayout]:
    card = QFrame()
    card.setProperty("card", True)
    lay = QVBoxLayout(card)
    lay.setContentsMargins(12, 10, 12, 10)
    lay.setSpacing(6)
    return card, lay


class TrainingDatasetDialog(QDialog):
    """AI 训练数据导出设置窗口：全部采用直白通俗说明，并提供清晰的即时同步结果反馈。"""

    def __init__(
        self,
        store: MeasurementStore,
        *,
        data_root: str | Path | None = None,
        spinodyne_cache: SpinodyneCache | None = None,
        anonymized: bool = False,
        parent=None,
    ):
        super().__init__(parent)
        self.setObjectName("trainingDatasetDialog")
        self.setWindowTitle("顺手积累 AI 训练数据 —— 设置与同步")
        self.setMinimumWidth(590)
        self._store = store
        self._data_root = data_root
        self._spinodyne_cache = spinodyne_cache
        self._worker: DatasetFullSyncWorker | None = None
        self._close_after_sync = False
        self.last_report: DatasetSyncReport | None = None

        cfg = training_dataset_settings()
        self._initial_cfg = dict(cfg)

        outer = QVBoxLayout(self)
        outer.setContentsMargins(16, 14, 16, 14)
        outer.setSpacing(9)

        intro = QLabel(
            "把平时画的<b>明显突出物</b>顺手存成一份 AI 训练数据。<br>"
            "<b>只需设好一次</b>，以后照常看片点「保存记录」就行，不会改动你的正式测量表。"
        )
        intro.setWordWrap(True)
        outer.addWidget(intro)

        # 1. 保存位置
        dir_card, dir_lay = _section_card()
        dir_title = QLabel("1. 训练数据存到哪个文件夹")
        dir_title.setProperty("role", "section")
        dir_lay.addWidget(dir_title)

        dir_row = QHBoxLayout()
        self.root_edit = PrivacyLineEdit(cfg["dataset_root"])
        self.root_edit.setPlaceholderText("选择一个单独的空文件夹存放训练数据")
        self.browse_btn = QPushButton("换个位置…")
        self.browse_btn.clicked.connect(self._browse_root)
        self.open_dir_btn = QPushButton("打开文件夹")
        self.open_dir_btn.clicked.connect(self._open_root_dir)
        dir_row.addWidget(self.root_edit, 1)
        dir_row.addWidget(self.browse_btn)
        dir_row.addWidget(self.open_dir_btn)
        dir_lay.addLayout(dir_row)

        dir_effect = _effect_label()
        dir_effect.setText(
            "说明：导出的图像和勾画会自动去掉病人姓名、住院号等隐私信息，可以直接拿去训练模型"
            "（没画完的草稿和 0 体积记录不会放进去）。"
        )
        dir_lay.addWidget(dir_effect)

        self.summary_label = PrivacyLabel()
        self.summary_label.setStyleSheet(
            "color: #0F5132; background: #ECFDF5; border: 1px solid #A7F3D0; "
            "border-radius: 5px; padding: 5px 9px; font-weight: 600; font-size: 12px;"
        )
        dir_lay.addWidget(self.summary_label)
        outer.addWidget(dir_card)

        # 2. 自动保存开关
        auto_card, auto_lay = _section_card()
        self.auto_sync_chk = QCheckBox("每次点「保存记录」时，自动存一份到训练文件夹（推荐）")
        self.auto_sync_chk.setChecked(cfg["auto_sync"])
        auto_lay.addWidget(self.auto_sync_chk)
        self.auto_sync_effect = _effect_label()
        auto_lay.addWidget(self.auto_sync_effect)
        outer.addWidget(auto_card)

        # 3. 标记方式
        mode_card, mode_lay = _section_card()
        mode_row = QHBoxLayout()
        mode_title = QLabel("突出物怎么标记：")
        mode_title.setProperty("role", "section")
        self.label_mode_combo = QComboBox()
        self.label_mode_combo.addItem("只分「突出物」和「背景」两类 [推荐]", "binary")
        self.label_mode_combo.addItem("按节段分开标（L1/2、L4/5、L5/S1 等各算一类）", "multi_level")
        idx = self.label_mode_combo.findData(cfg["label_mode"])
        self.label_mode_combo.setCurrentIndex(max(0, idx))
        mode_row.addWidget(mode_title)
        mode_row.addWidget(self.label_mode_combo, 1)
        mode_lay.addLayout(mode_row)
        self.label_mode_effect = _effect_label()
        mode_lay.addWidget(self.label_mode_effect)
        outer.addWidget(mode_card)

        # 4. 旧数据与附加轮廓
        extra_card, extra_lay = _section_card()
        self.legacy_chk = QCheckBox("把以前用 Slicer 画过的旧病例也加进来")
        self.legacy_chk.setChecked(cfg["include_legacy"])
        self.legacy_effect = _effect_label()
        extra_lay.addWidget(self.legacy_chk)
        extra_lay.addWidget(self.legacy_effect)

        self.prior_chk = QCheckBox("如果这例跑过 AI，顺手把椎骨和椎间盘轮廓也存一份")
        self.prior_chk.setChecked(cfg["include_spine_prior"])
        self.prior_effect = _effect_label()
        extra_lay.addWidget(self.prior_chk)
        extra_lay.addWidget(self.prior_effect)
        outer.addWidget(extra_card)

        # 进度条与窗口内醒目操作结果反馈条
        self.progress_bar = QProgressBar()
        self.progress_bar.setVisible(False)
        outer.addWidget(self.progress_bar)

        self.status_note = PrivacyLabel()
        self.status_note.setWordWrap(True)
        self.status_note.setVisible(False)
        outer.addWidget(self.status_note)

        # 底部按钮：左边可单独点「立即同步全部」留在窗口内看统计反馈；右边「确定并开启」一键保存生效
        btn_row = QHBoxLayout()
        self.sync_only_btn = QPushButton("立即重新同步全部勾画")
        self.sync_only_btn.setProperty("role", "accent")
        self.sync_only_btn.setMinimumHeight(34)
        self.sync_only_btn.setToolTip("不关闭窗口，马上把现有的全部勾画同步一遍，并在上方显示最新统计。")
        self.sync_only_btn.clicked.connect(self._sync_in_place)

        self.sync_now_btn = QPushButton("保存并生效")
        self.sync_now_btn.setProperty("role", "primary")
        self.sync_now_btn.setDefault(True)
        self.sync_now_btn.setMinimumHeight(34)
        self.sync_now_btn.setMinimumWidth(140)
        self.sync_now_btn.setToolTip("保存设置并同步现有勾画，关闭窗口后在主界面显示开启状态。")
        self.sync_now_btn.clicked.connect(self._save_and_sync_all)

        self.cancel_btn = QPushButton("关闭")
        self.cancel_btn.setMinimumHeight(34)
        self.cancel_btn.clicked.connect(self._on_cancel_or_close)

        btn_row.addWidget(self.sync_only_btn)
        btn_row.addStretch(1)
        btn_row.addWidget(self.sync_now_btn)
        btn_row.addWidget(self.cancel_btn)
        outer.addLayout(btn_row)

        self.root_edit.textChanged.connect(self._refresh_summary_text)
        self.auto_sync_chk.toggled.connect(self._refresh_consequence_labels)
        self.label_mode_combo.currentIndexChanged.connect(self._refresh_consequence_labels)
        self.legacy_chk.toggled.connect(self._refresh_consequence_labels)
        self.prior_chk.toggled.connect(self._refresh_consequence_labels)

        self._refresh_consequence_labels()
        self._refresh_summary_text()
        self.set_anonymized(anonymized)

    def set_anonymized(self, enabled: bool) -> None:
        self._anonymized = bool(enabled)
        self.root_edit.set_anonymized(enabled)
        self.summary_label.set_anonymized(enabled)
        self.status_note.set_anonymized(enabled)

    def _show_feedback_banner(self, text: str, *, kind: str = "ok") -> None:
        if kind == "error":
            style = (
                "color: #991B1B; background: #FEF2F2; border: 1px solid #FECACA; "
                "border-left: 4px solid #DC2626; border-radius: 6px; padding: 8px 10px; font-weight: 600;"
            )
        elif kind == "busy":
            style = (
                "color: #1E40AF; background: #EFF6FF; border: 1px solid #BFDBFE; "
                "border-left: 4px solid #2563EB; border-radius: 6px; padding: 8px 10px; font-weight: 600;"
            )
        else:
            style = (
                "color: #065F46; background: #D1FAE5; border: 1px solid #6EE7B7; "
                "border-left: 4px solid #059669; border-radius: 6px; padding: 8px 10px; font-weight: 700;"
            )
        self.status_note.setStyleSheet(style)
        self.status_note.setText(text)
        self.status_note.setVisible(bool(text))

    def _refresh_summary_text(self) -> None:
        text = self.root_edit.text().strip()
        if not text:
            self.summary_label.setText("请先选择一个保存文件夹。")
            return
        self.summary_label.setText(read_dataset_summary_text(text))

    def _refresh_consequence_labels(self) -> None:
        if self.auto_sync_chk.isChecked():
            self.auto_sync_effect.setText(
                "勾选效果：以后每次点「保存记录」，软件自动把这例勾画存进上面的文件夹（重画修改也会自动覆盖），不用再管它。"
            )
        else:
            self.auto_sync_effect.setText(
                "不勾选效果：平时保存勾画时不生成训练文件；只有你打开本窗口点「立即重新同步全部勾画」时才集中导出。"
            )

        if self.label_mode_combo.currentData() == "binary":
            self.label_mode_effect.setText(
                "当前效果：所有画出来的明显突出物统一标为 1，其余背景和不明显的轻度膨出都标为 0。只训练“自动找突出物”选这个最稳。"
            )
        else:
            self.label_mode_effect.setText(
                "当前效果：不同节段的突出物用不同数字（1~6）分开标记。想让 AI 同时学会“找突出物 + 认出是哪一节”时选这个。"
            )

        if self.legacy_chk.isChecked():
            self.legacy_effect.setText(
                "勾选效果：以前在 Slicer 里画好的旧病例也会一起收进训练文件夹，样本更多（同一节段如果重画过，自动按新画的算）。"
            )
        else:
            self.legacy_effect.setText(
                "不勾选效果：只收在本软件里保存的新勾画；之前如果导过 Slicer 旧病例，同步时会自动移除。"
            )

        if self.prior_chk.isChecked():
            self.prior_effect.setText(
                "勾选效果：如果这例片子之前跑过 AI 预勾画，顺手把椎骨和椎间盘轮廓也存一份备用；没跑过 AI 的直接跳过，不会联网。"
            )
        else:
            self.prior_effect.setText(
                "不勾选效果：只存原片和医生画的突出物轮廓，最省硬盘空间。"
            )

    def _browse_root(self) -> None:
        current = self.root_edit.text().strip() or str(self._store.root.parent)
        chosen = QFileDialog.getExistingDirectory(self, "选择 AI 训练数据保存文件夹", current)
        if chosen:
            self.root_edit.setText(chosen)

    def _open_root_dir(self) -> None:
        target = Path(self.root_edit.text().strip())
        if not target.exists():
            QMessageBox.information(self, "文件夹还没生成", "请先点下方「保存并生效」或「立即重新同步全部勾画」生成文件夹。")
            return
        if not QDesktopServices.openUrl(QUrl.fromLocalFile(str(target.resolve()))):
            QMessageBox.warning(self, "无法打开文件夹", str(target))

    def _validate_and_persist_settings(self) -> dict | None:
        raw_root = self.root_edit.text().strip()
        try:
            validated_root = validate_dataset_root(raw_root, self._store, self._data_root)
            saved = save_training_dataset_settings(
                dataset_root=validated_root,
                auto_sync=self.auto_sync_chk.isChecked(),
                label_mode=self.label_mode_combo.currentData(),
                include_legacy=self.legacy_chk.isChecked(),
                include_spine_prior=self.prior_chk.isChecked(),
            )
            return saved
        except (OSError, ValueError) as exc:
            QMessageBox.warning(self, "文件夹不能用", str(exc))
            return None

    def _set_busy(self, busy: bool) -> None:
        for widget in (
            self.root_edit, self.browse_btn, self.auto_sync_chk,
            self.label_mode_combo, self.legacy_chk, self.prior_chk,
            self.sync_only_btn, self.sync_now_btn,
        ):
            widget.setEnabled(not busy)
        self.progress_bar.setVisible(busy)
        self.cancel_btn.setText("取消同步" if busy else "关闭")

    def _save_only(self) -> None:
        """保留供程序调用的快速保存接口。"""
        saved = self._validate_and_persist_settings()
        if saved is None:
            return
        Path(saved["dataset_root"]).mkdir(parents=True, exist_ok=True)
        self.accept()

    def _start_sync_worker(self, *, close_when_done: bool) -> None:
        if self._worker is not None:
            return
        saved = self._validate_and_persist_settings()
        if saved is None:
            return
        self._close_after_sync = close_when_done
        exporter = TrainingDatasetExporter(
            dataset_root=saved["dataset_root"],
            label_mode=saved["label_mode"],
            include_legacy=saved["include_legacy"],
            include_spine_prior=saved["include_spine_prior"],
            spinodyne_cache=self._spinodyne_cache,
        )
        self._set_busy(True)
        self.progress_bar.setRange(0, 0)
        self._show_feedback_banner("正在整理并同步训练数据，请稍候…", kind="busy")
        worker = DatasetFullSyncWorker(
            exporter, self._store, data_root=self._data_root, parent=self,
        )
        self._worker = worker
        worker.progress.connect(self._on_progress)
        worker.finished_ok.connect(self._on_sync_done)
        worker.failed.connect(self._on_sync_failed)
        worker.finished.connect(self._cleanup_worker)
        worker.start()

    def _sync_in_place(self) -> None:
        """在窗口内执行全量同步，完成后停留在窗口内清晰展示最新统计。"""
        self._start_sync_worker(close_when_done=False)

    def _save_and_sync_all(self) -> None:
        """保存设置并同步现有勾画，随后关闭窗口并在主界面触发显著状态变更与左下角提示。"""
        self._start_sync_worker(close_when_done=True)

    def _on_progress(self, current: int, total: int, message: str) -> None:
        if total > 0:
            self.progress_bar.setRange(0, total)
            self.progress_bar.setValue(min(current, total))
        self._show_feedback_banner(message, kind="busy")

    def _on_sync_done(self, report: DatasetSyncReport) -> None:
        self.last_report = report
        self._set_busy(False)
        self._refresh_summary_text()
        msg = (
            f"✓ 已完成同步！文件夹内共存好 {report.total_cases} 例勾画（{report.total_patients} 位病人）"
            f" —— 本次新导出/更新 {report.written_cases} 例，已有未变 {report.skipped_unchanged} 例。"
        )
        if report.removed_cases:
            msg += f" 已清理旧记录 {report.removed_cases} 例。"
        self._show_feedback_banner(msg, kind="ok")
        if self._close_after_sync:
            self.accept()

    def _on_sync_failed(self, err: str) -> None:
        self._set_busy(False)
        self._show_feedback_banner(f"同步未完成：{err}", kind="error")
        if "取消" not in err:
            QMessageBox.warning(self, "训练数据同步未完成", err)

    def _cleanup_worker(self) -> None:
        if self._worker is not None:
            self._worker.deleteLater()
            self._worker = None

    def _on_cancel_or_close(self) -> None:
        if self._worker is not None:
            self._worker.requestInterruption()
            self._show_feedback_banner("正在取消同步…", kind="busy")
            return
        if self.last_report is not None:
            self.accept()
        else:
            self.reject()

    def closeEvent(self, event) -> None:  # noqa: N802
        if self._worker is not None:
            self._worker.requestInterruption()
            self._worker.wait(5000)
        super().closeEvent(event)
