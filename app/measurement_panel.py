# -*- coding: utf-8 -*-
"""Local annotation tools, revision selection, and evidence for a zero measurement."""
from __future__ import annotations

from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
from PySide6.QtCore import QSignalBlocker, Qt, QThread, QUrl, Signal, Slot
from PySide6.QtGui import QDesktopServices, QIcon
from PySide6.QtWidgets import (
    QButtonGroup, QCheckBox, QComboBox, QDialog, QDialogButtonBox, QDoubleSpinBox,
    QFileDialog, QFormLayout, QFrame, QGridLayout, QHBoxLayout, QLabel, QLineEdit,
    QMessageBox, QPushButton, QVBoxLayout, QWidget,
)

from app.icons import brand_badge_pixmap
from app.privacy import HIDDEN, PrivacyButton, PrivacyLabel, PrivacyLineEdit
from app.spinodyne_dialog import (
    SpinodyneMetricsDialog, SpinodyneSettingsDialog, SpinodyneWorker,
)
from app.training_dataset_dialog import (
    DatasetVolumeSyncWorker, TrainingDatasetDialog, read_dataset_stats,
)
from app.viewer import SliceCanvas
from spine_reader.config import DATA_ROOT, save_measurement_location, training_dataset_settings
from spine_reader.exam_series import discover_exam_series, is_original_sagittal_t2
from spine_reader.load import load_series
from spine_reader.measurements import MeasurementStore, measure_mask
from spine_reader.spinodyne import SpinodyneCache, SpinodyneCachedResult

LEVELS = ("T12/L1", "L1/2", "L2/3", "L3/4", "L4/5", "L5/S1")


def prompt_measurement_rater() -> str:
    dialog = QDialog()
    dialog.setObjectName("measurementLogin")
    dialog.setWindowTitle("重吸收阅片器 DicomReader")
    dialog.setMinimumWidth(470)
    icon_path = Path(__file__).resolve().parent.parent / "阅片器.ico"
    if icon_path.is_file():
        dialog.setWindowIcon(QIcon(str(icon_path)))

    outer = QVBoxLayout(dialog)
    outer.setContentsMargins(18, 18, 18, 18)

    card = QFrame(dialog)
    card.setObjectName("loginCard")
    card_layout = QVBoxLayout(card)
    card_layout.setContentsMargins(28, 24, 28, 24)
    card_layout.setSpacing(12)

    header = QHBoxLayout()
    header.setSpacing(14)
    badge = QLabel()
    badge.setPixmap(brand_badge_pixmap(44))
    badge.setFixedSize(44, 44)
    header.addWidget(badge)

    brand_col = QVBoxLayout()
    brand_col.setContentsMargins(0, 0, 0, 0)
    brand_col.setSpacing(2)
    brand = QLabel("DicomReader")
    brand.setObjectName("readerBrand")
    brand_sub = QLabel("腰椎间盘重吸收科研阅片工作站")
    brand_sub.setObjectName("loginBrandSub")
    brand_col.addWidget(brand)
    brand_col.addWidget(brand_sub)
    header.addLayout(brand_col, 1)
    card_layout.addLayout(header)

    divider = QFrame()
    divider.setObjectName("loginDivider")
    card_layout.addWidget(divider)
    card_layout.addSpacing(2)

    title = QLabel("测量者登记")
    title.setObjectName("loginTitle")
    hint = QLabel("保存体积测量时会使用本次输入的姓名。")
    hint.setObjectName("loginHint")
    hint.setWordWrap(True)
    card_layout.addWidget(title)
    card_layout.addWidget(hint)
    card_layout.addSpacing(4)

    field_label = QLabel("测量者姓名")
    field_label.setProperty("role", "section")
    name = QLineEdit()
    name.setClearButtonEnabled(True)
    name.setPlaceholderText("输入本次测量者姓名")
    name.setAccessibleName("测量者姓名")
    name.setMinimumHeight(40)
    card_layout.addWidget(field_label)
    card_layout.addWidget(name)

    tips = QLabel("快捷键：Ctrl+F 查找患者 · Ctrl+H 灰度直方图 · Ctrl+M 写入结果表 · Ctrl+Z 撤销")
    tips.setObjectName("loginShortcutHint")
    tips.setWordWrap(True)
    card_layout.addWidget(tips)
    card_layout.addSpacing(4)

    buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
    enter = buttons.button(QDialogButtonBox.Ok)
    enter.setText("进入阅片器")
    enter.setProperty("role", "primary")
    enter.setMinimumHeight(34)
    enter.setMinimumWidth(118)
    enter.setDefault(True)
    enter.setEnabled(False)
    later = buttons.button(QDialogButtonBox.Cancel)
    later.setText("稍后填写")
    later.setMinimumHeight(34)
    later.setMinimumWidth(92)
    buttons.accepted.connect(dialog.accept)
    buttons.rejected.connect(dialog.reject)
    name.textChanged.connect(lambda text: enter.setEnabled(bool(text.strip())))
    card_layout.addWidget(buttons)

    outer.addWidget(card)
    name.setFocus()
    return name.text().strip() if dialog.exec() == QDialog.Accepted else ""


def _study_date(value: str) -> date | None:
    try:
        return date.fromisoformat(value)
    except (TypeError, ValueError):
        return None


def _label(text: str = "") -> QLabel:
    label = PrivacyLabel(text)
    label.setWordWrap(True)
    return label


def _level_picker() -> QComboBox:
    picker = QComboBox()
    picker.addItem("选择节段", "")
    for level in LEVELS:
        picker.addItem(level, level)
    return picker


def _positive(record: dict) -> bool:
    try:
        return record.get("kind") == "positive" and float(record.get("volume_mm3") or 0) > 0
    except (ValueError, TypeError):
        return False


def _verified_positives(store, volume, refs):
    entries, rejected, checked_groups = [], 0, set()
    for ref in refs:
        if not _positive(ref.record):
            continue
        group = (ref.record.get("level"), ref.record.get("rater"))
        if group in checked_groups:
            continue
        try:
            saved = store.open(volume, ref)
            if saved and _positive(saved.record):
                entries.append(saved)
                checked_groups.add(group)
        except (ValueError, OSError, RuntimeError):
            rejected += 1
    return entries, rejected


class PriorScanWorker(QThread):
    def __init__(self, exams, level, store, parent=None):
        super().__init__(parent)
        self.exams = exams
        self.level = level
        self.store = store
        self.sources = []
        self.errors = 0

    def run(self):
        for exam in self.exams:
            if self.isInterruptionRequested():
                break
            try:
                selections = discover_exam_series(exam)
                for header in selections["series"]:
                    if self.isInterruptionRequested():
                        return
                    if not (header["original"] and header["t2"]
                            and header["plane"] == "sagittal"
                            and header["study_uid"] == exam["study_uid"]):
                        continue
                    identity = {key: header.get(key, "") for key in
                                ("study_uid", "series_uid", "patient_id", "study_date")}
                    levels = []
                    try:
                        problems = []
                        refs = self.store.list_records(SimpleNamespace(meta=identity), errors=problems)
                        self.errors += len(problems)
                        if any(_positive(ref.record) for ref in refs):
                            vol = load_series(header["series_dir"], with_pixels=False)
                            entries, rejected = _verified_positives(self.store, vol, refs)
                            self.errors += rejected
                            levels = sorted({entry.record["level"] for entry in entries})
                    except (OSError, ValueError, RuntimeError):
                        self.errors += 1
                    self.sources.append((header, levels, header is selections["sagittal"]))
            except (OSError, ValueError, RuntimeError):
                self.errors += 1
        self.sources.sort(key=lambda item: (
            self.level not in item[1], not bool(item[1]),
            -(_study_date(item[0].get("study_date")) or date.min).toordinal(),
            not item[2], item[0]["series_dir"],
        ))


class PriorVolumeWorker(QThread):
    def __init__(self, header, store, parent=None):
        super().__init__(parent)
        self.header = header
        self.store = store
        self.volume = None
        self.positives = []
        self.rejected = 0
        self.error = ""

    def run(self):
        try:
            vol = load_series(self.header["series_dir"])
            if (not is_original_sagittal_t2(vol)
                    or any(vol.meta.get(key) != self.header[key]
                           for key in ("study_uid", "series_uid", "study_date"))):
                raise ValueError("早期序列与目录中的原始矢状 T2 不一致")
            self.volume = vol
            try:
                problems = []
                self.positives, self.rejected = _verified_positives(
                    self.store, vol, self.store.list_records(vol, errors=problems))
                self.rejected += len(problems)
            except (ValueError, OSError, RuntimeError):
                self.rejected = 1
        except (ValueError, OSError, RuntimeError) as exc:
            self.volume = None
            self.error = str(exc)


class PriorEvidenceDialog(QDialog):
    """Review earlier films in a separate canvas while leaving the current edit intact."""

    def __init__(self, current, exams, level, store, parent=None):
        super().__init__(parent)
        self.setWindowTitle("登记末访完全重吸收")
        self.resize(870, 750)
        self.store = store
        self.volume = None
        self.evidence = None
        self._closing = False
        self._worker = None
        self._known_levels = {}
        self._opened_positives = []
        self._rejected = 0
        self.current = current
        self.source = QComboBox()
        self.source.setToolTip("选择本次检查之前的原始矢状 T2，用来核对同一节段曾有突出。")
        self.open_source = QPushButton("打开早期影像")
        self.open_source.setToolTip("打开选中的早期检查。打开后可滚动鼠标翻层。")
        self.open_source.clicked.connect(self._open_source)
        self.source.currentIndexChanged.connect(self._clear_source)
        self.records = QComboBox()
        self.records.setToolTip("有同节段的既往勾画时可直接选用，否则在早期原片上指定证据切片。")
        self.records.currentIndexChanged.connect(self._show_record)
        self.level_picker = _level_picker()
        self.level_picker.setToolTip("选择曾有突出、且本次已完全重吸收的节段。")
        self.level_picker.setCurrentIndex(max(0, self.level_picker.findData(level)))
        self.canvas = SliceCanvas(self)
        self.canvas.slice_changed.connect(self._evidence_slice_changed)
        self.note = _label("正在查找早期原始矢状 T2…")
        self.identity = _label()
        self.same_patient = QCheckBox("已核对两次检查属于同一患者")
        self.same_patient.setToolTip("对照上方两次检查的姓名、出生日期等身份信息。")
        self.same_level = QCheckBox()
        self.is_final = QCheckBox("本次为研究末访")
        self.resorption = QCheckBox("已查看本次影像，确认该节段突出物完全重吸收")
        self.action_hint = _label()
        self.action_hint.setProperty("tone", "muted")
        for box in (self.same_patient, self.same_level, self.is_final, self.resorption):
            box.toggled.connect(self._update_action)
        self.buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        self.buttons.button(QDialogButtonBox.Ok).setText("保存 0 mm³")
        self.buttons.button(QDialogButtonBox.Ok).setProperty("role", "primary")
        self.buttons.button(QDialogButtonBox.Cancel).setText("取消")
        self.buttons.accepted.connect(self._accept_evidence)
        self.buttons.rejected.connect(self.reject)

        form = QFormLayout()
        source_row = QHBoxLayout()
        source_row.addWidget(self.source, 1)
        source_row.addWidget(self.open_source)
        form.addRow("早期检查", source_row)
        form.addRow("突出节段", self.level_picker)
        form.addRow("既往依据", self.records)
        layout = QVBoxLayout(self)
        intro = _label("本次是研究末访，且原突出节段已完全重吸收时，可将体积登记为 0 mm³。"
                       "先打开早期影像并找到能看到既往突出的切片，再核对下方项目。")
        layout.addWidget(intro)
        layout.addLayout(form)
        layout.addWidget(self.note)
        layout.addWidget(self.identity)
        layout.addWidget(self.canvas, 1)
        check_card = QFrame()
        check_card.setProperty("card", True)
        checks = QVBoxLayout(check_card)
        checks.setContentsMargins(12, 8, 12, 9)
        checks.setSpacing(3)
        check_title = QLabel("保存前核对")
        check_title.setProperty("role", "section")
        checks.addWidget(check_title)
        for box in (self.same_patient, self.same_level, self.is_final, self.resorption):
            checks.addWidget(box)
        checks.addWidget(self.action_hint)
        layout.addWidget(check_card)
        layout.addWidget(self.buttons)
        self._worker = PriorScanWorker(exams, level, store, self)
        self._worker.finished.connect(self._scanned)
        self._worker.start()
        self.level_picker.currentIndexChanged.connect(self._level_changed)
        self._level_changed()
        self._update_action()

    @property
    def level(self):
        return self.level_picker.currentData()

    def _level_changed(self, *_):
        self.same_level.setText(f"当前早期切片可见 {self.level} 的既往突出"
                                if self.level else "当前早期切片可见所选节段的既往突出")
        self.same_level.setToolTip("翻到能看到既往突出的切片后勾选。更换这张切片时需要重新确认。")
        self.same_level.setChecked(False)
        if self.volume:
            self._populate_prior_records()
        self._update_action()

    def set_anonymized(self, enabled):
        self._anonymized = bool(enabled)
        self.identity.set_anonymized(enabled)
        self.note.set_anonymized(enabled)
        self.canvas.set_anonymized(enabled)
        for picker in (self.source, self.records):
            for index in range(picker.count()):
                original = picker.itemData(index, Qt.UserRole + 20)
                if original is None:
                    original = picker.itemText(index)
                    picker.setItemData(index, original, Qt.UserRole + 20)
                label = f"既往资料 {index + 1}" if enabled else original
                picker.setItemText(index, label)

    def _scanned(self):
        worker, self._worker = self._worker, None
        if self._closing:
            worker.deleteLater()
            super().reject()
            return
        with QSignalBlocker(self.source):
            for header, levels, _ in worker.sources:
                self._known_levels[header["series_uid"]] = set(levels)
                hint = " · 既往 " + "、".join(levels) if levels else ""
                self.source.addItem(
                    f"{header['study_date']} · {header['series_description']}{hint}", header)
        known_levels = set().union(*self._known_levels.values())
        if not self.level and len(known_levels) == 1:
            index = self.level_picker.findData(next(iter(known_levels)))
            if index > 0:
                self.level_picker.setCurrentIndex(index)
        errors = f"（{worker.errors} 次早期检查读取失败）" if worker.errors else ""
        self.note.setText(("请选择并打开早期影像。" if self.source.count()
                           else "未找到可核对的早期原始矢状 T2。") + errors)
        worker.deleteLater()
        self._update_action()
        self.set_anonymized(getattr(self, "_anonymized", False))

    def _clear_source(self, *_):
        self.volume = None
        self._opened_positives = []
        self.canvas.set_volume(None)
        self.canvas.set_mask(None)
        self.records.clear()
        self.identity.clear()
        self.note.clear()
        self.same_patient.setChecked(False)
        self.same_level.setChecked(False)
        self._update_action()

    def _open_source(self):
        header = self.source.currentData()
        if not header or self._worker:
            return
        self._clear_source()
        self.note.setText("正在读取早期影像并校验保存的勾画…")
        self._worker = PriorVolumeWorker(header, self.store, self)
        self._worker.finished.connect(self._loaded)
        self._worker.start()
        self._update_action()

    def _loaded(self):
        worker, self._worker = self._worker, None
        if self._closing:
            worker.deleteLater()
            super().reject()
            return
        self.volume = worker.volume
        if self.volume is None:
            self.note.setText(worker.error or "早期影像未加载。")
        else:
            cur, old = self.current.meta, self.volume.meta
            self.identity.setText(
                f"早期 {old.get('patient_name') or '—'} · ID {old.get('patient_id') or '—'} · "
                f"出生 {old.get('patient_birth_date') or '—'}\n"
                f"本次 {cur.get('patient_name') or '—'} · ID {cur.get('patient_id') or '—'} · "
                f"出生 {cur.get('patient_birth_date') or '—'}")
            self.canvas.set_volume(self.volume)
            self._opened_positives = worker.positives
            self._rejected = worker.rejected
            self._known_levels[old["series_uid"]] = {
                saved.record["level"] for saved in worker.positives}
            self._populate_prior_records()
        worker.deleteLater()
        self._update_action()

    def _populate_prior_records(self):
        level = self.level
        has_match = any(saved.record.get("level") == level for saved in self._opened_positives)
        has_other_source = any(level in levels for levels in self._known_levels.values())
        with QSignalBlocker(self.records):
            self.records.clear()
            for saved in sorted(self._opened_positives, key=lambda entry: entry.record.get("level") != level):
                record = saved.record
                self.records.addItem(
                    f"{record.get('level')} · {record.get('rater') or '测量者未记录'} · "
                    f"{float(record['volume_mm3']):.2f} mm³", saved)
            if level and not has_other_source:
                self.records.addItem(f"人工核对早期原片并指定 {level} 的证据切片", None)
                self.records.setCurrentIndex(self.records.count() - 1)
        if not level:
            message = "请根据既往影像和勾画选择责任节段。"
        elif has_other_source and not has_match:
            message = "本序列没有这个节段的既往勾画。"
        elif has_match:
            message = "已叠加同节段的既往勾画。可滚动鼠标翻层。"
        else:
            message = "滚动鼠标，找到能看到既往突出的切片。"
        if self._rejected:
            message += " 部分早期勾画未通过回载校验。"
        self.note.setText(message)
        self.set_anonymized(getattr(self, "_anonymized", False))
        self._show_record()

    def _show_record(self, *_):
        if self.volume is None:
            return
        self.same_level.setChecked(False)
        saved = self.records.currentData()
        self.canvas.set_mask(saved.mask if saved else None)
        if saved:
            layers = np.flatnonzero(np.any(saved.mask, axis=(1, 2)))
            if layers.size:
                self.canvas.goto_slice(int(layers[len(layers) // 2]))
        else:
            self.canvas.goto_slice(len(self.volume.slices) // 2)
        self._update_action()

    def _evidence_candidate(self):
        if self._worker is not None:
            return None, "请等早期检查检索或影像读取完成。"
        if self.source.count() == 0:
            return None, "没有可核对的早期矢状 T2，本次无法登记体积为 0。"
        if self.volume is None:
            return None, "请选择一项早期检查，然后点击「打开早期影像」。"
        if not self.level:
            return None, "请选择曾有突出的节段。"
        if self.records.currentIndex() < 0:
            return None, f"请打开列表中标有「既往 {self.level}」的早期检查。"
        layer = self.canvas.current_slice()
        frame = self.volume.slices[layer]
        saved = self.records.currentData()
        if not frame.valid or not frame.sop_uid:
            return None, f"早期第 {layer + 1} 层缺少有效的定位信息，请翻到另一张证据切片。"
        if saved and saved.record.get("level") != self.level:
            if any(entry.record.get("level") == self.level for entry in self._opened_positives):
                return None, f"请在「既往依据」中选择 {self.level} 的勾画。"
            return None, f"请打开列表中标有「既往 {self.level}」的早期检查。"
        if saved and not np.any(saved.mask[layer]):
            return None, f"早期第 {layer + 1} 层没有该节段的勾画，请滚动至有彩色勾画的切片。"
        return (frame, saved), ""

    def _evidence_slice_changed(self, _k):
        self.same_level.setChecked(False)
        self._update_action()

    def _update_action(self, *_):
        busy = self._worker is not None
        self.source.setEnabled(not busy and self.source.count() > 0)
        self.open_source.setEnabled(not busy and self.source.count() > 0)
        self.records.setEnabled(not busy and self.records.count() > 0)
        candidate, reason = self._evidence_candidate()
        required = ((self.same_patient, "同一患者"), (self.same_level, "早期证据切片"),
                    (self.is_final, "研究末访"), (self.resorption, "完全重吸收"))
        missing = [text for box, text in required if not box.isChecked()]
        if not reason and missing:
            reason = "请勾选剩余核对项（" + "、".join(missing) + "）。"
        self.buttons.button(QDialogButtonBox.Ok).setEnabled(candidate is not None and not missing)
        self.action_hint.setText(reason or "核对完成。现在可以保存 0 mm³。")

    def _accept_evidence(self):
        candidate, _ = self._evidence_candidate()
        if not candidate or not self.buttons.button(QDialogButtonBox.Ok).isEnabled():
            return
        frame, saved = candidate
        self.evidence = {
            "earlier_study_uid": self.volume.meta["study_uid"],
            "earlier_series_uid": self.volume.meta["series_uid"],
            "earlier_study_date": self.volume.meta["study_date"],
            "earlier_sop_uid": frame.sop_uid,
            "earlier_level": self.level,
            "earlier_revision_id": saved.record.get("revision_id") if saved else None,
            "earlier_volume_mm3": saved.record.get("volume_mm3") if saved else None,
            "confirmed_earlier_herniation": saved is None,
            "is_final": True,
            "confirmed_resorption": True,
            "confirmed_same_patient": True,
        }
        self.accept()

    def reject(self):
        if self._worker is None:
            super().reject()
        else:
            self._closing = True
            self._worker.requestInterruption()
            self.note.setText("正在关闭早期影像…")


class MeasurementPanel(QWidget):
    mask_changed = Signal(object)
    tool_changed = Signal(str)
    brush_diameter_changed = Signal(float)
    restore_slice_requested = Signal(int)
    cancel_preview_requested = Signal()
    histogram_requested = Signal()
    roi_mode_requested = Signal(bool)
    roi_undo_requested = Signal()
    ai_overlay_changed = Signal(object)
    ai_overlay_toggled = Signal(bool)
    # AI 推理在后台为某次检查运行时通知主窗口：开始时发出任务信息，
    # 线程结束时发出状态（finished / failed / cancelled）。主窗口据此在病人列表里标记并弹窗。
    ai_job_started = Signal(object)
    ai_job_ended = Signal(str, object)
    ai_job_phase_changed = Signal(object)
    ai_batch_changed = Signal()
    ai_idle = Signal()
    AI_MAX_ACTIVE = 3

    def __init__(self, parent=None, *, store=None, rater="", data_root=None):
        super().__init__(parent)
        self._anonymized = False
        self.setObjectName("measurementPanel")
        self.store = store if store is not None else MeasurementStore()
        self.data_root = data_root
        self.volume = None
        self.exam = {}
        self.patient = {}
        self.mask = None
        self._preview = None
        self._roi_active = False
        self._k = 0
        self._undo = []
        self._dirty = False
        self._entry = None
        self._ref_index = 0
        self._refs = []
        self._ai_cache = SpinodyneCache()
        self._ai_cached: SpinodyneCachedResult | None = None
        self._ai_workers = {}
        self._dataset_workers: set[DatasetVolumeSyncWorker] = set()
        self._ai_assisted = False
        self._ai_queue = []
        self._ai_closing = False
        self._ai_service_error_reported = False
        self._ai_metrics_dialog: SpinodyneMetricsDialog | None = None

        self.history = QComboBox()
        self.history.setMinimumContentsLength(10)
        self.history.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.history.setToolTip("打开这组影像已有的勾画，或选择「新建勾画」从空白开始。")
        self.history.currentIndexChanged.connect(self._switch_record)
        self.level = _level_picker()
        self.level.setToolTip("选择本次要记录的椎间盘节段。")
        self.rater = PrivacyLineEdit(rater.strip())
        self.rater.setPlaceholderText("填写本次测量者")
        self.rater.setToolTip("用于本次打开软件后保存的记录，可在这里更改。")
        self.level.currentIndexChanged.connect(self._metadata_changed)
        self.info = _label()
        self.info.setObjectName("measurementInfo")
        self.note = _label()
        self.note.setProperty("tone", "muted")
        self.actions = QButtonGroup(self)
        self.tools = {}
        self.undo_button = QPushButton("撤销勾画")
        self.undo_button.setToolTip("撤回上一笔体积勾画，也可按 Ctrl+Z。")
        self.undo_button.clicked.connect(self.undo)
        self.clear_slice_button = QPushButton("清空本层")
        self.clear_slice_button.setProperty("role", "danger")
        self.clear_slice_button.setToolTip("清空当前切片的勾画（支持 Ctrl+Z 撤销）")
        self.clear_slice_button.clicked.connect(self.clear_current_slice)
        self.save_button = QPushButton("保存记录")
        self.save_button.setToolTip("保存各层的突出物勾画和体积，并更新 Excel 总表。")
        self.save_button.setProperty("role", "primary")
        self.save_button.clicked.connect(self._save_clicked)
        self.summary_button = QPushButton("打开总表")
        self.summary_button.setToolTip("从当前保存目录的测量记录更新并打开 Excel 总表")
        self.summary_button.clicked.connect(self._open_summary)
        self.save_path_button = PrivacyButton("保存路径…")
        self.save_path_button.setProperty("role", "quiet")
        self.save_path_button.setToolTip(f"更改测量记录的保存文件夹。\n当前目录 {self.store.root}")
        self.save_path_button.clicked.connect(self._choose_save_path)
        self.zero_button = QPushButton("登记完全重吸收…")
        self.zero_button.setProperty("role", "accent")
        self.zero_button.setToolTip("本次研究末访确认突出物已完全重吸收时使用。"
                                    "需核对同一患者的早期原片及节段，保存该节段体积为 0 mm³。")
        self.zero_button.clicked.connect(self._save_zero)
        self.dataset_badge = QLabel()
        self.dataset_status_label = _label()
        self.dataset_status_label.setProperty("tone", "muted")
        self.dataset_settings_button = PrivacyButton(
            "开启自动存为 AI 训练数据…",
            anonymous_tip="把平时画的突出物自动存成 AI 训练数据。",
        )
        self.dataset_settings_button.setMinimumHeight(34)
        self.dataset_settings_button.clicked.connect(self._open_dataset_settings)
        self.roi_poly_button = QPushButton("圈选 ROI")
        self.roi_poly_button.setCheckable(True)
        self.roi_poly_button.setToolTip("圈选要测灰度的区域。逐点点击后按回车，或按住左键沿边缘圈一圈。再次点击退出。")
        self.roi_poly_button.toggled.connect(self.roi_mode_requested)
        self.roi_undo_button = QPushButton("撤销 ROI")
        self.roi_undo_button.setToolTip("撤回当前窗格上一次 ROI 操作，也可按 Ctrl+Z。")
        self.roi_undo_button.clicked.connect(self.roi_undo_requested)
        self.roi_undo_button.setEnabled(False)
        self.histogram_button = QPushButton("测灰度 (Ctrl+H)")
        self.histogram_button.setToolTip("查看当前 ROI 的灰度。可从这里把脑脊液 ROI 设为同层 RSI 基准。")
        self.histogram_button.clicked.connect(self.histogram_requested)
        self.diameter = QDoubleSpinBox()
        self.diameter.setRange(0.5, 20.0)
        self.diameter.setSingleStep(0.25)
        self.diameter.setValue(1.8)
        self.diameter.setSuffix(" mm")
        self.diameter.setToolTip("设置补涂画笔和橡皮擦在影像上的直径。")
        self.diameter.valueChanged.connect(self.brush_diameter_changed)

        meta_card = QFrame()
        meta_card.setProperty("card", True)
        meta_layout = QVBoxLayout(meta_card)
        meta_layout.setContentsMargins(11, 10, 11, 10)
        meta_layout.setSpacing(8)
        meta_title = QLabel("记录与节段参数")
        meta_title.setProperty("role", "section")
        meta_layout.addWidget(meta_title)

        form = QFormLayout()
        form.setLabelAlignment(Qt.AlignRight | Qt.AlignVCenter)
        form.setVerticalSpacing(7)
        form.setHorizontalSpacing(10)
        form.addRow("记录", self.history)
        form.addRow("节段", self.level)
        form.addRow("测量者", self.rater)
        form.addRow("擦除/笔径", self.diameter)
        meta_layout.addLayout(form)

        tools_card = QFrame()
        tools_card.setProperty("card", True)
        tools_layout = QVBoxLayout(tools_card)
        tools_layout.setContentsMargins(11, 10, 11, 10)
        tools_layout.setSpacing(8)
        tools_title = QLabel("突出物体积")
        tools_title.setProperty("role", "section")
        tools_layout.addWidget(tools_title)

        grid = QGridLayout()
        grid.setSpacing(6)
        for index, (key, title) in enumerate((
                ("browse", "浏览"), ("draw", "描边填充"), ("brush", "画笔补涂"), ("erase", "擦除"))):
            button = QPushButton(title)
            button.setCheckable(True)
            button.clicked.connect(lambda checked=False, mode=key: self.tool_changed.emit(mode))
            self.actions.addButton(button)
            self.tools[key] = button
            grid.addWidget(button, index // 2, index % 2)
        self.tools["browse"].setToolTip("退出勾画工具。用滚轮翻层，按住左键移动影像。")
        self.tools["draw"].setToolTip("沿突出物边缘圈一圈，闭合后填满内部。可以按住拖画，也可以逐点点击后按回车。")
        self.tools["brush"].setToolTip("像涂色一样补上漏画的地方，按设定的笔径涂过哪里就补哪里。")
        self.tools["erase"].setToolTip("像橡皮擦一样擦掉涂多的区域，擦除范围由笔径决定。")
        self.tools["browse"].setChecked(True)
        grid.addWidget(self.undo_button, 2, 0)
        grid.addWidget(self.clear_slice_button, 2, 1)
        grid.addWidget(self.save_button, 3, 0)
        grid.addWidget(self.summary_button, 3, 1)
        tools_layout.addLayout(grid)

        divider = QFrame()
        divider.setProperty("divider", True)
        tools_layout.addWidget(divider)
        tools_layout.addWidget(self.zero_button)

        self.dataset_card = QFrame()
        self.dataset_card.setProperty("card", True)
        ds_layout = QVBoxLayout(self.dataset_card)
        ds_layout.setContentsMargins(11, 10, 11, 10)
        ds_layout.setSpacing(7)
        ds_head = QHBoxLayout()
        ds_title = QLabel("顺手积累 AI 训练数据")
        ds_title.setProperty("role", "section")
        ds_head.addWidget(ds_title)
        ds_head.addStretch(1)
        ds_head.addWidget(self.dataset_badge)
        ds_layout.addLayout(ds_head)
        ds_layout.addWidget(self.dataset_status_label)
        ds_layout.addWidget(self.dataset_settings_button)
        self._refresh_dataset_button_tip()

        self.roi_card = QFrame()
        self.roi_card.setProperty("card", True)
        roi_layout = QVBoxLayout(self.roi_card)
        roi_layout.setContentsMargins(11, 10, 11, 10)
        roi_layout.setSpacing(8)
        roi_title = QLabel("灰度与 RSI")
        roi_title.setProperty("role", "section")
        roi_layout.addWidget(roi_title)
        roi_hint = _label("先圈脑脊液设为基准，再圈同层突出物。")
        roi_hint.setProperty("tone", "muted")
        roi_layout.addWidget(roi_hint)
        roi_grid = QGridLayout()
        roi_grid.setSpacing(6)
        roi_grid.addWidget(self.roi_poly_button, 0, 0)
        roi_grid.addWidget(self.histogram_button, 0, 1)
        roi_grid.addWidget(self.roi_undo_button, 1, 0, 1, 2)
        roi_layout.addLayout(roi_grid)

        self.ai_card = QFrame()
        self.ai_card.setProperty("card", True)
        ai_layout = QVBoxLayout(self.ai_card)
        ai_layout.setContentsMargins(11, 10, 11, 10)
        ai_layout.setSpacing(7)
        ai_title = QLabel("Spinodyne AI 辅助")
        ai_title.setProperty("role", "section")
        ai_layout.addWidget(ai_title)
        self.ai_status_label = _label("AI 原始结果独立存放，不混入医生总表。")
        self.ai_status_label.setProperty("tone", "muted")
        ai_layout.addWidget(self.ai_status_label)
        self.ai_run_button = QPushButton("服务器 AI 预勾画")
        self.ai_run_button.setProperty("role", "accent")
        self.ai_run_button.setToolTip(
            "将当前原始矢状 T2 导出为匿名 NIfTI，经 Future Terminal SSH 隧道送服务器推理，"
            "AI 原始结果独立归档，并载入画布供你微调后以医生名义保存。"
        )
        self._ai_run_tip = self.ai_run_button.toolTip()
        self.ai_run_button.clicked.connect(self._run_or_cancel_ai)
        self.ai_load_button = QPushButton("转为可编辑勾画")
        self.ai_load_button.setToolTip(
            "按当前所选节段（未选则取 AI 检出的最强节段）把 AI 突出物复制到医生编辑画布，供画笔/擦除微调后保存。"
        )
        self.ai_load_button.clicked.connect(self._load_cached_ai_mask)
        self.ai_metrics_button = QPushButton("AI 指标")
        self.ai_metrics_button.setToolTip("查看服务器返回的椎体高度、椎间盘高度/DHI/HDR、LL/SS/LSA 等定量指标。")
        self.ai_metrics_button.clicked.connect(self._show_ai_metrics)
        self.ai_delete_button = QPushButton("删除 AI 标注")
        self.ai_delete_button.setProperty("role", "danger")
        self.ai_delete_button.setToolTip("仅删除当前序列的 AI 原始标注缓存与汇总行，不影响医生正式测量记录。")
        self.ai_delete_button.clicked.connect(self._delete_ai_cache)
        self.ai_settings_button = QPushButton("AI 设置…")
        self.ai_settings_button.setProperty("role", "quiet")
        self.ai_settings_button.setToolTip("配置 Spinodyne 服务地址、Token 与 AI 标注结果保存目录。")
        self.ai_settings_button.clicked.connect(self._open_ai_settings)
        ai_grid = QGridLayout()
        ai_grid.setSpacing(6)
        ai_grid.addWidget(self.ai_run_button, 0, 0, 1, 2)
        ai_grid.addWidget(self.ai_load_button, 1, 0)
        ai_grid.addWidget(self.ai_metrics_button, 1, 1)
        ai_grid.addWidget(self.ai_delete_button, 2, 0)
        ai_grid.addWidget(self.ai_settings_button, 2, 1)
        ai_layout.addLayout(ai_grid)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(11, 11, 11, 11)
        layout.setSpacing(10)
        layout.addWidget(meta_card)
        layout.addWidget(self.info)
        self._tool_sections = QVBoxLayout()
        self._tool_sections.setSpacing(10)
        self._tool_sections.addWidget(tools_card)
        self._tool_sections.addWidget(self.dataset_card)
        self._tool_sections.addWidget(self.ai_card)
        self._tool_sections.addWidget(self.roi_card)
        layout.addLayout(self._tool_sections)
        layout.addWidget(self.note)
        layout.addStretch(1)
        self._refresh()

    def set_context(self, sagittal_volume, exam, patient):
        vol = sagittal_volume if is_original_sagittal_t2(sagittal_volume) else None
        if vol is self.volume:
            return
        self.volume = vol
        self.exam = exam or {}
        self.patient = patient or {}
        self._k = len(vol.slices) // 2 if vol else 0
        self._ai_assisted = False
        self._refresh_ai_cache()
        self.note.clear()
        self.note.setToolTip("")
        listing_error = self._populate_history()
        index = 1 if self._refs else 0
        if not self._load_record(index):
            message = self.note.text()
            self._load_record(0)
            self.note.setText(message + ("\n" + listing_error if listing_error else ""))
        elif listing_error:
            self.note.setText(listing_error)

    def set_anonymized(self, enabled):
        self._anonymized = bool(enabled)
        self.note.set_anonymized(enabled)
        self.ai_status_label.set_anonymized(enabled)
        self.rater.set_anonymized(enabled)
        self.save_path_button.set_anonymized(enabled)
        self.dataset_status_label.set_anonymized(enabled)
        self.dataset_settings_button.set_anonymized(enabled)
        self._update_history_privacy()
        if self._ai_metrics_dialog is not None:
            self._ai_metrics_dialog.set_anonymized(enabled)
        for dialog in self.findChildren(PriorEvidenceDialog):
            dialog.set_anonymized(enabled)
        for dialog in self.findChildren(TrainingDatasetDialog):
            dialog.set_anonymized(enabled)

    def _update_history_privacy(self):
        for index in range(self.history.count()):
            original = self.history.itemData(index, Qt.UserRole + 20)
            if original is None:
                original = self.history.itemText(index)
                self.history.setItemData(index, original, Qt.UserRole + 20)
            self.history.setItemText(index, f"记录 {index}" if self._anonymized and index else original)

    def _refresh_ai_cache(self):
        self._ai_cached = None
        overlay = None
        if self.volume is not None:
            try:
                self._ai_cached = self._ai_cache.get(self.volume)
                if self._ai_cached is not None:
                    overlay = self._ai_cached.load_overlay(self.volume)
            except Exception:
                self._ai_cached = None
                overlay = None
        self.ai_overlay_changed.emit(overlay)
        if self._ai_metrics_dialog is not None and self._ai_metrics_dialog.isVisible():
            if self._ai_cached is not None:
                self._ai_metrics_dialog.set_result(self._ai_cached)
            else:
                self._ai_metrics_dialog.close()
        self._sync_ai_controls()

    def _current_ai_job(self):
        return next((job for job in (*self._ai_workers.values(), *self._ai_queue)
                     if self._ai_job_is_current(job)), None)

    def _ai_pending_count(self):
        return len(self._ai_workers) + len(self._ai_queue)

    @staticmethod
    def _public_ai_job(job):
        """发给主窗口的任务信息，不带影像数据本身。"""
        return {key: job[key] for key in ("patient", "exam", "series_uid", "series_dir", "queued", "batch", "phase")
                if key in job}

    def has_ai_job(self, source):
        def matches(job):
            return ((source.get("series_dir") and job["series_dir"] == source["series_dir"])
                    or (source.get("series_uid") and job["series_uid"] == source["series_uid"]
                        and (job["exam"] or {}).get("study_uid") == (source.get("exam") or {}).get("study_uid")))
        return any(matches(job) for job in (*self._ai_workers.values(), *self._ai_queue))

    def ai_queue_counts(self):
        return len(self._ai_workers), len(self._ai_queue)

    def enqueue_ai_batch(self, sources, *, client):
        if self._ai_closing:
            return 0
        jobs = []
        for source in sources:
            if self.has_ai_job(source):
                continue
            job = {**source, "patient": dict(source["patient"]), "exam": dict(source["exam"]),
                   "queued": True, "batch": True, "client": client, "cache": self._ai_cache}
            self._ai_queue.append(job)
            jobs.append(self._public_ai_job(job))
        for job in jobs:
            self.ai_job_started.emit(job)
        if jobs:
            self._fill_ai_slots()
        return len(jobs)

    def _fill_ai_slots(self):
        while not self._ai_closing and self._ai_queue and len(self._ai_workers) < self.AI_MAX_ACTIVE:
            self._start_ai_job(self._ai_queue.pop(0))
        self._refresh()
        self.ai_batch_changed.emit()

    def _sync_ai_controls(self):
        """AI 按钮的文字和提示取决于当前这位患者的任务状态；状态文字汇总队列情况。"""
        current = self._current_ai_job()
        self.ai_run_button.setEnabled(bool(not self._ai_closing and (
            (current and not current.get("cancel_requested"))
            or (current is None and self.volume is not None and self._preview is None))))
        if current is not None and current.get("queued"):
            self.ai_run_button.setText("取消排队")
            self.ai_run_button.setToolTip("这位患者的 AI 任务还在排队，没有发给服务器。点此按钮取消排队。")
        elif current is not None:
            self.ai_run_button.setText("正在取消…" if current.get("cancel_requested") else "取消 AI 推理")
            self.ai_run_button.setToolTip(
                "停止等待这次检查的 AI 结果。已经提交的任务仍会在服务器上继续处理。")
        else:
            self.ai_run_button.setText("服务器 AI 预勾画")
            tip = self._ai_run_tip
            pending = self._ai_pending_count()
            if pending:
                tip += f"\n目前还有 {pending} 个 AI 任务；阅片器最多同时跟踪 {self.AI_MAX_ACTIVE} 个。"
            self.ai_run_button.setToolTip(tip)

        if current is not None and not current.get("queued"):
            self.ai_status_label.setText(current["progress"])
            return
        if self.volume is None:
            text = "打开原始矢状 T2 后可调用服务器 AI 预勾画。"
        elif self._ai_cached is None:
            text = "尚未运行 AI（原始结果独立存档，不混入医生总表）。"
        else:
            detected = "、".join(self._ai_cached.detected_levels) or "未检出阳性"
            lv = self._ai_cached.meta.get("ai_level_volumes_mm3") or {}
            parts = [f"已缓存 AI 原稿：{detected}"]
            for lvl in ("L4/5", "L5/S1"):
                if lv.get(lvl):
                    parts.append(f"{lvl} {lv[lvl]:.0f} mm³")
            text = " · ".join(parts)
        if current is not None:
            ahead = self._ai_queue.index(current) + len(self._ai_workers)
            text += f"\n已加入 AI 队列，前面还有 {ahead} 个任务，轮到时自动开始。"
        others = self._ai_pending_count() - (1 if current is not None else 0)
        if others:
            text += f"\n另有 {others} 个 AI 任务在排队或运行，病人列表里有闪烁标记。"
        self.ai_status_label.setText(text)

    def _run_or_cancel_ai(self):
        if self._ai_closing:
            return
        current = self._current_ai_job()
        if current is not None and not current.get("queued"):
            for worker, job in self._ai_workers.items():
                if job is current:
                    job.update(cancel_requested=True, progress="正在取消本地等待…")
                    worker.requestInterruption()
                    break
            self._sync_ai_controls()
            return
        if current is not None:
            # 已经在本地队列里：再点一次是取消排队，这个任务还没有发给服务器。
            self._ai_queue.remove(current)
            self.ai_job_ended.emit("cancelled", self._public_ai_job(current))
            self.ai_batch_changed.emit()
            self._refresh()
            return
        volume = self.volume
        if volume is None:
            return
        if self._ai_cached is not None:
            ans = QMessageBox.question(
                self,
                "已有本地 AI 缓存",
                "本序列已有缓存的 Spinodyne AI 原始结果。\n\n"
                "选「Yes」重新上传服务器推理（约 3.5 分钟）；\n"
                "选「No」直接从本地缓存载入 AI 原稿。",
                QMessageBox.Yes | QMessageBox.No | QMessageBox.Cancel,
                QMessageBox.No,
            )
            if ans == QMessageBox.Cancel:
                return
            if ans == QMessageBox.No:
                self._load_cached_ai_mask()
                return
        job = {
            "patient": dict(self.patient or {}),
            "exam": dict(self.exam or {}),
            "series_uid": str(self.volume.meta.get("series_uid") or ""),
            "series_dir": str(self.volume.series_dir or ""),
            "volume": self.volume,
            "queued": True,
        }
        if self.volume is not volume or self._ai_closing or self.has_ai_job(job):
            return
        self._ai_queue.append(job)
        self.ai_job_started.emit(self._public_ai_job(job))
        self._fill_ai_slots()

    def _start_ai_job(self, job):
        """把队列之外的一个任务真正发给服务器。"""
        job.update(queued=False, state="running", phase="preparing", progress="正在准备 AI 影像…")
        if job.get("batch"):
            worker = SpinodyneWorker(None, source=job, skip_cached=True,
                                     client=job["client"], cache=job["cache"], parent=self)
            worker.skipped.connect(self._on_ai_skipped)
        else:
            worker = SpinodyneWorker(job["volume"], cache=self._ai_cache, parent=self)
        worker.progress.connect(self._on_ai_progress)
        worker.finished_ok.connect(self._on_ai_finished)
        worker.failed.connect(self._on_ai_failed)
        worker.finished.connect(self._on_ai_thread_done)
        self._ai_workers[worker] = job
        self.ai_job_started.emit(self._public_ai_job(job))      # 从排队转为运行
        worker.start()

    def _ai_job_is_current(self, job):
        """当前显示的就是正在推理的那个序列。离开再回来时影像对象会变，所以按序列目录比。"""
        return (self.volume is not None and job["series_dir"] == str(self.volume.series_dir or ""))

    @Slot(str)
    def _on_ai_progress(self, message):
        job = self._ai_workers.get(self.sender())
        if job is None or self._ai_closing or job.get("cancel_requested"):
            return
        job["progress"] = message
        phase = next((phase for prefix, phase in (("服务器排队中", "server_queued"), ("服务器推理中", "server_running"),
                     ("正在通过", "uploading"), ("推理完成", "downloading")) if message.startswith(prefix)), job["phase"])
        if phase != job["phase"]:
            job["phase"] = phase
            self.ai_job_phase_changed.emit(self._public_ai_job(job))
        if self._ai_job_is_current(job):
            self.ai_status_label.setText(message)

    @staticmethod
    def _ai_error_blocks_queue(err: str) -> bool:
        """连接不上服务器或被拒绝访问时，队列里的任务发出去也会失败。"""
        return "无法连接" in err or any(f"HTTP {code}" in err for code in (401, 403, 500, 502, 503, 504))

    def _drop_ai_queue(self):
        queued, self._ai_queue = self._ai_queue, []
        for job in queued:
            self.ai_job_ended.emit("cancelled", self._public_ai_job(job))
        self.ai_batch_changed.emit()
        return len(queued)

    def _ai_job_name(self, job):
        """任务对应患者的称呼，遵守匿名显示。"""
        patient = job.get("patient") or {}
        return "匿名患者" if self._anonymized else str(patient.get("patient_name") or patient.get("display_name") or "")

    @Slot(object)
    def _on_ai_finished(self, cached: SpinodyneCachedResult):
        job = self._ai_workers.get(self.sender())
        if job is None or self._ai_closing or job.get("cancel_requested"):
            return
        job["state"] = "finished"
        if self._ai_job_is_current(job):
            self._ai_cached = cached
            overlay = None
            try:
                overlay = cached.load_overlay(self.volume)
            except Exception:
                overlay = None
            self.ai_overlay_changed.emit(overlay)
            # 自动打开独立「AI标注」显示模式，不改动/不覆盖医生勾画与 ROI/RSI
            self.ai_overlay_toggled.emit(True)
            if (not job.get("batch") and overlay and overlay.get("ldh_mask") is not None
                    and np.any(overlay["ldh_mask"])):
                active_k = int(np.argmax(np.count_nonzero(overlay["ldh_mask"], axis=(1, 2))))
                self._k = active_k
                self.restore_slice_requested.emit(active_k)
            detected = "、".join(cached.detected_levels) or "未检出阳性突出"
            self.note.setText(
                f"Spinodyne AI 推理完成（检出：{detected}），已自动开启顶部「AI标注」叠加显示。"
                "如需在 AI 基础上微调并保存医生体积，请点「转为可编辑勾画」。"
            )
        # 已经切到别的病人时不再在这里弹窗：主窗口根据 ai_job_ended 提示是哪位患者完成了。

    @Slot(str)
    def _on_ai_skipped(self, _reason: str):
        job = self._ai_workers.get(self.sender())
        if job is not None and not self._ai_closing and not job.get("cancel_requested"):
            job["state"] = "skipped"

    @Slot(str)
    def _on_ai_failed(self, err: str):
        job = self._ai_workers.get(self.sender())
        if job is None:
            return
        if self._ai_closing or job.get("cancel_requested") or "已取消" in err:
            job["state"] = "cancelled"
            return
        job.update(state="failed", progress=f"AI 推理未完成：{err}")
        if self._ai_job_is_current(job):
            self.ai_status_label.setText(job["progress"])
        blocked = self._ai_error_blocks_queue(err)
        if blocked and self._ai_service_error_reported:
            return
        if blocked:
            self._ai_service_error_reported = True
        dropped = self._drop_ai_queue() if self._ai_queue and blocked else 0
        if not self._ai_job_is_current(job):
            name = self._ai_job_name(job)
            err = (f"{name} 的 AI 推理未完成。\n\n" if name else "") + err
        if dropped:
            err += f"\n\n服务器当前不可用，排队中的另外 {dropped} 个任务已取消，没有发给服务器。"
        if job.get("batch") and not blocked:
            return
        QMessageBox.warning(self, "Spinodyne 推理失败", err)

    @Slot()
    def _on_ai_thread_done(self):
        worker = self.sender()
        job = self._ai_workers.pop(worker, None)
        if job is None:
            return
        worker.deleteLater()
        state = job["state"]
        self.ai_job_ended.emit(state if state != "running" else "cancelled", self._public_ai_job(job))
        self._fill_ai_slots()
        if not self._ai_workers:
            self._ai_service_error_reported = False
            if not self._dataset_workers:
                self.ai_idle.emit()

    def _apply_ai_mask_to_canvas(self, cached: SpinodyneCachedResult):
        if self.volume is None or self.mask is None:
            return
        selected_level = self.level.currentData() or ""
        target_level = selected_level or cached.primary_level
        try:
            ai_mask, exact = cached.load_mask(self.volume, level=target_level)
        except Exception as exc:  # noqa: BLE001
            QMessageBox.warning(self, "AI 掩码载入失败", str(exc))
            return
        if not np.any(ai_mask) and target_level:
            # 指定节段为空时回退展示全部阳性掩码，避免用户误以为模型完全没出结果
            ai_mask, exact = cached.load_mask(self.volume, level="")
        if not np.any(ai_mask):
            self.note.setText("Spinodyne 未在当前序列检出阳性突出物（可点「AI 指标」查看椎体/间盘参数）。")
            return
        if np.any(self.mask) and not self._ai_assisted:
            ans = QMessageBox.question(
                self,
                "覆盖当前画布勾画？",
                "当前画布已有勾画。是否用 Spinodyne AI 原稿替换当前画布以便微调？\n"
                "（未点「保存记录」前，不会修改已保存的历史/医生记录。）",
                QMessageBox.Yes | QMessageBox.No,
                QMessageBox.Yes,
            )
            if ans != QMessageBox.Yes:
                return
        self._preview = None
        self._undo.clear()
        self.mask = ai_mask.astype(bool)
        self._dirty = True
        self._ai_assisted = True
        if target_level:
            idx = self.level.findData(target_level)
            if idx > 0:
                with QSignalBlocker(self.level):
                    self.level.setCurrentIndex(idx)
        active_k = int(np.argmax(np.count_nonzero(self.mask, axis=(1, 2))))
        self._k = active_k
        self.mask_changed.emit(self.mask)
        self.restore_slice_requested.emit(active_k)
        grid_note = "网格直配" if exact else "物理重采样对齐"
        self.note.setText(
            f"已载入 Spinodyne AI 原稿（{target_level or '全节段'}，{grid_note}）。"
            "可用画笔/擦除微调后点「保存记录」存为医生终稿。"
        )
        self._refresh()

    def _load_cached_ai_mask(self):
        if self._ai_cached is None or self.volume is None:
            return
        self._apply_ai_mask_to_canvas(self._ai_cached)

    def _show_ai_metrics(self):
        if self._ai_cached is None:
            return
        if self._ai_metrics_dialog is None:
            self._ai_metrics_dialog = SpinodyneMetricsDialog(self._ai_cached, self.window())
        else:
            self._ai_metrics_dialog.set_result(self._ai_cached)
        self._ai_metrics_dialog.set_anonymized(self._anonymized)
        self._ai_metrics_dialog.show()
        self._ai_metrics_dialog.raise_()
        self._ai_metrics_dialog.activateWindow()

    def _delete_ai_cache(self):
        if self.volume is None or self._ai_cached is None:
            return
        ans = QMessageBox.question(
            self,
            "删除 AI 标注？",
            "确定删除当前序列的 Spinodyne AI 原始标注和指标缓存吗？\n"
            "（仅删除 AI 缓存目录中的本序列结果与 ai_summary.csv 对应行，不会影响医生正式测量记录。）",
            QMessageBox.Yes | QMessageBox.No,
            QMessageBox.No,
        )
        if ans != QMessageBox.Yes:
            return
        try:
            self._ai_cache.delete(self.volume)
        except Exception as exc:  # noqa: BLE001
            QMessageBox.warning(self, "删除失败", str(exc))
            return
        self._ai_cached = None
        self.ai_overlay_changed.emit(None)
        self.ai_overlay_toggled.emit(False)
        self.note.setText("已删除当前序列的 AI 标注缓存（医生记录未受影响）。")
        self._refresh()

    def _open_ai_settings(self):
        dlg = SpinodyneSettingsDialog(self)
        accepted = dlg.exec() == QDialog.Accepted
        dlg.deleteLater()
        if accepted:
            self._ai_cache = SpinodyneCache()
            self._refresh_ai_cache()
            self._refresh()
            self.note.setText(f"AI 设置已更新，结果保存目录：{self._ai_cache.root}")

    def _refresh_dataset_button_tip(self):
        cfg = training_dataset_settings()
        stats = read_dataset_stats(cfg["dataset_root"])
        cases = stats["cases"]
        patients = stats["patients"]
        if cfg.get("configured") and cfg.get("auto_sync"):
            self.dataset_badge.setText("● 自动保存中")
            self.dataset_badge.setStyleSheet(
                "background: #DCFCE7; color: #166534; border: 1px solid #86EFAC; "
                "border-radius: 9px; padding: 2px 8px; font-size: 11px; font-weight: 700;"
            )
            self.dataset_status_label.setText(
                f"已存好 {cases} 例（{patients} 位病人）· 点「保存记录」会自动存一份"
            )
            self.dataset_settings_button.setText(f"设置 / 同步 AI 训练数据（已存 {cases} 例）…")
            self.dataset_settings_button.setProperty("role", "accent")
            self.dataset_settings_button.setToolTip(
                f"当前已开启自动存为 AI 训练数据（已存 {cases} 例 / {patients} 位病人）。\n"
                f"保存文件夹：{cfg.get('dataset_root')}"
            )
        elif cfg.get("configured"):
            self.dataset_badge.setText("手动导出")
            self.dataset_badge.setStyleSheet(
                "background: #E0F2FE; color: #075985; border: 1px solid #7DD3FC; "
                "border-radius: 9px; padding: 2px 8px; font-size: 11px; font-weight: 700;"
            )
            self.dataset_status_label.setText(
                f"已存好 {cases} 例（{patients} 位病人）· 平时不自动存，点下方可手动同步"
            )
            self.dataset_settings_button.setText(f"手动同步 / 设置 AI 训练数据（已存 {cases} 例）…")
            self.dataset_settings_button.setProperty("role", "accent")
            self.dataset_settings_button.setToolTip(
                f"当前为手动导出模式（已存 {cases} 例 / {patients} 位病人）。\n"
                f"保存文件夹：{cfg.get('dataset_root')}"
            )
        else:
            self.dataset_badge.setText("待开启")
            self.dataset_badge.setStyleSheet(
                "background: #FEF3C7; color: #92400E; border: 1px solid #FDE68A; "
                "border-radius: 9px; padding: 2px 8px; font-size: 11px; font-weight: 700;"
            )
            hint = f"（目录已有 {cases} 例）" if cases else ""
            self.dataset_status_label.setText(
                f"开启后，平时画的突出物会自动顺手存成一份 AI 训练数据{hint}"
            )
            self.dataset_settings_button.setText("开启自动存为 AI 训练数据…")
            self.dataset_settings_button.setProperty("role", "primary")
            self.dataset_settings_button.setToolTip(
                "点此设好文件夹，以后每次点「保存记录」就会自动帮你攒下一份 AI 训练数据。"
            )
        self.dataset_settings_button.style().unpolish(self.dataset_settings_button)
        self.dataset_settings_button.style().polish(self.dataset_settings_button)

    def _open_dataset_settings(self):
        dlg = TrainingDatasetDialog(
            self.store,
            data_root=self.data_root or DATA_ROOT,
            spinodyne_cache=self._ai_cache,
            anonymized=self._anonymized,
            parent=self,
        )
        accepted = dlg.exec() == QDialog.Accepted
        report = dlg.last_report
        dlg.deleteLater()
        if accepted:
            self._refresh_dataset_button_tip()
            cfg = training_dataset_settings()
            stats = read_dataset_stats(cfg["dataset_root"])
            cases = report.total_cases if report is not None else stats["cases"]
            patients = report.total_patients if report is not None else stats["patients"]
            if cfg.get("auto_sync"):
                summary = f"当前已存好 {cases} 例（{patients} 位病人），以后点「保存记录」会自动存一份。"
            else:
                summary = f"当前已存好 {cases} 例（{patients} 位病人），已设为手动同步模式。"
            self.note.setText(f"✓ AI 训练数据设置已生效：{summary}")
            self.note.setToolTip(str(cfg.get("dataset_root") or ""))
            win = self.window()
            if hasattr(win, "show_corner_toast"):
                win.show_corner_toast(
                    "AI 训练数据设置已生效",
                    summary,
                    accent="#059669",
                    duration_ms=4800,
                )

    def _trigger_auto_dataset_sync(self, vol):
        if vol is None or self._ai_closing:
            return
        cfg = training_dataset_settings()
        if not (cfg.get("configured") and cfg.get("auto_sync")):
            return
        worker = DatasetVolumeSyncWorker(
            vol,
            self.store,
            data_root=self.data_root or DATA_ROOT,
            spinodyne_cache=self._ai_cache,
            parent=self,
        )
        self._dataset_workers.add(worker)
        worker.finished_ok.connect(self._on_dataset_auto_synced)
        worker.failed.connect(self._on_dataset_auto_failed)
        worker.finished.connect(self._on_dataset_worker_done)
        worker.start()

    @Slot(object)
    def _on_dataset_auto_synced(self, report):
        if self._ai_closing:
            return
        self._refresh_dataset_button_tip()
        win = self.window()
        status_bar = win.statusBar() if hasattr(win, "statusBar") else None
        if report.last_case_id:
            if status_bar is not None:
                status_bar.showMessage(
                    f"已顺手存入 AI 训练数据：{report.last_case_id}（当前共 {report.total_cases} 例）",
                    5000,
                )
            if hasattr(win, "show_corner_toast"):
                win.show_corner_toast(
                    f"已顺手存入 AI 训练数据（共 {report.total_cases} 例）",
                    f"本例编号 {report.last_case_id} 已自动更新到训练文件夹。",
                    accent="#059669",
                    duration_ms=3600,
                )
        elif report.removed_cases and status_bar is not None:
            status_bar.showMessage(
                f"已从 AI 训练数据移除非阳性记录（当前共 {report.total_cases} 例）",
                5000,
            )

    @Slot(str)
    def _on_dataset_auto_failed(self, err: str):
        if self._ai_closing:
            return
        win = self.window()
        status_bar = win.statusBar() if hasattr(win, "statusBar") else None
        if status_bar is not None:
            status_bar.showMessage(f"训练集后台同步跳过：{err}", 6000)

    @Slot()
    def _on_dataset_worker_done(self):
        worker = self.sender()
        self._dataset_workers.discard(worker)
        if worker is not None:
            worker.deleteLater()
        if not self._dataset_workers and not self._ai_workers:
            self.ai_idle.emit()

    def stop_background_workers(self):
        self._ai_closing = True
        self._ai_queue.clear()              # 还没发给服务器的任务随窗口关闭一起放弃
        for worker in self._ai_workers:
            worker.requestInterruption()
        for worker in list(self._dataset_workers):
            worker.requestInterruption()
        return not self._ai_workers and not self._dataset_workers

    def closeEvent(self, event):  # noqa: N802
        self._ai_closing = True
        for worker in list(self._dataset_workers):
            worker.requestInterruption()
            worker.wait(3000)
        super().closeEvent(event)

    def _populate_history(self):
        self._refs = []
        errors = []
        if self.volume:
            try:
                self._refs = self.store.list_records(self.volume, errors=errors)
            except (OSError, ValueError, RuntimeError) as exc:
                errors.append(str(exc))
        with QSignalBlocker(self.history):
            self.history.clear()
            self.history.addItem("新建勾画")
            for ref in self._refs:
                record = ref.record
                flag = "历史" if ref.legacy else {
                    "positive": "测量", "draft": "草稿", "zero": "完全重吸收",
                }.get(record.get("kind"), "测量")
                time = str(record.get("saved_at") or record.get("export_time") or "").replace("T", " ")
                self.history.addItem(
                    f"{record.get('level') or '—'} · {record.get('rater') or '测量者未记录'}"
                    f" · {flag} · {time[:19]}")
        self._update_history_privacy()
        return "\n".join(errors)

    def _load_record(self, index):
        opened = None
        if index > 0 and self.volume:
            try:
                opened = self.store.open(self.volume, self._refs[index - 1])
                if opened is None:
                    raise ValueError("没有找到该修订")
            except (OSError, ValueError, RuntimeError) as exc:
                self.note.setText(f"勾画回载失败：{exc}")
                return False
        self._entry = opened
        self._preview = None
        self.mask = (opened.mask.copy() if opened else
                     np.zeros(self.volume.array.shape, dtype=bool) if self.volume else None)
        record = opened.record if opened else {}
        with QSignalBlocker(self.level), QSignalBlocker(self.history):
            self.level.setCurrentIndex(max(0, self.level.findData(record.get("level", ""))))
            self.history.setCurrentIndex(index)
        self._ref_index = index
        self._dirty = False
        self._ai_assisted = False
        self._undo.clear()
        self.tools["browse"].setChecked(True)
        self.tool_changed.emit("browse")
        self.mask_changed.emit(self.mask)
        self.note.clear()
        self.note.setToolTip("")
        if self.volume:
            if opened:
                sop = record.get("current_sop_uid")
                self._k = next((k for k, frame in enumerate(self.volume.slices)
                                if sop and frame.sop_uid == sop), self._k)
            self.restore_slice_requested.emit(self._k)
        self._refresh()
        return True

    def _switch_record(self, index):
        if index < 0 or index == self._ref_index:
            return
        target = self._refs[index - 1].revision_id if index else None
        if self.request_leave():
            index = next((i for i, ref in enumerate(self._refs, 1)
                          if ref.revision_id == target), 0)
            if self._load_record(index):
                return
        with QSignalBlocker(self.history):
            self.history.setCurrentIndex(self._ref_index)

    def request_leave(self):
        if self._preview is not None:
            self.cancel_preview_requested.emit()
            self._preview = None
            self._refresh()
        if not self._dirty:
            return True
        buttons = QMessageBox.Save | QMessageBox.Discard | QMessageBox.Cancel
        choice = QMessageBox.question(
            self, "勾画尚未保存", "切换前要保存当前勾画与记录吗？", buttons, QMessageBox.Save)
        if choice == QMessageBox.Save:
            return self._save()
        return choice == QMessageBox.Discard

    def _metadata_changed(self, *_):
        if self.volume:
            self._dirty = True
            self._refresh()

    def set_slice(self, k: int):
        if self.volume and 0 <= k < len(self.volume.slices):
            if k != self._k:
                self._preview = None
            self._k = k
            self._refresh()

    def preview_slice(self, k: int, pixels):
        if not self._can_edit(k, pixels):
            return
        if np.array_equal(self.mask[k], pixels):
            self._preview = None
            self._refresh()
            return
        self._preview = self.mask.copy()
        self._preview[k] = pixels
        self._refresh()

    def _can_edit(self, k: int, pixels) -> bool:
        return (self.mask is not None and 0 <= k < self.mask.shape[0]
                and self.volume.slices[k].valid and self.volume.slices[k].sop_uid
                and np.shape(pixels) == self.mask.shape[1:])

    def apply_slice(self, k: int, pixels):
        self._preview = None
        if not self._can_edit(k, pixels) or np.array_equal(self.mask[k], pixels):
            self._refresh()
            return
        self._undo.append((k, self.mask[k].copy()))
        if len(self._undo) > 50:
            del self._undo[0]
        self.mask[k] = pixels
        self._dirty = True
        self._k = k
        self.mask_changed.emit(self.mask)
        self._refresh()

    def undo(self):
        if not self._undo or self.mask is None:
            return
        k, before = self._undo.pop()
        self.mask[k] = before
        self._k = k
        self._dirty = True
        self.mask_changed.emit(self.mask)
        self.restore_slice_requested.emit(k)
        self._refresh()

    def set_roi_controls(self, active, can_undo):
        changed = active != self._roi_active
        self._roi_active = active
        self.roi_undo_button.setEnabled(active and can_undo)
        if changed:
            self._tool_sections.removeWidget(self.roi_card)
            self._tool_sections.insertWidget(0 if active else 3, self.roi_card)
            self._refresh()

    def clear_current_slice(self):
        if self.mask is None or not (0 <= self._k < self.mask.shape[0]):
            return
        if self._preview is not None:
            self.cancel_preview_requested.emit()
            self._preview = None
        if not np.any(self.mask[self._k]):
            return
        self.apply_slice(self._k, np.zeros_like(self.mask[self._k]))

    def _is_saved_zero(self) -> bool:
        return bool(self._entry and not self._dirty and self._entry.record.get("kind") == "zero")

    def _refresh(self):
        preview = self._preview
        has_source = self.volume is not None
        if not has_source:
            self.info.setText("打开原始矢状 T2 后可勾画。")
        else:
            result = measure_mask(self.volume, self.mask if preview is None else preview)
            area = result["slices"][self._k]["area_mm2"]
            size = result.get("volume_mm3")
            if preview is None and self._is_saved_zero():
                displayed = '0.00 mm³<br><span style="font-size:12px">已确认完全重吸收</span>'
            elif result.get("status") == "pending":
                displayed = "待核对"
            elif size is None:
                displayed = "未测量"
            else:
                displayed = f"{size:.2f} mm³"
            dirty_note = '<br><span style="color:#b45309; font-weight:600">有未保存修改</span>' if self._dirty else ""
            self.info.setText(
                f'总体积<br><span style="font-size:22px; font-weight:bold">{displayed}</span>'
                f"<br>本层面积&nbsp;&nbsp; {'待核对' if area is None else f'{area:.2f} mm²'}"
                + dirty_note)
            details = result.get("issues") or []
            if preview is not None:
                details = ["闭合轮廓或完成画笔操作后即可保存。", *details]
            self.info.setToolTip("\n".join(map(str, details)))
        frame = self.volume.slices[self._k] if has_source else None
        editable = bool(frame and frame.valid and frame.sop_uid)
        self.history.setEnabled(has_source)
        self.level.setEnabled(has_source)
        self.rater.setEnabled(has_source)
        self.diameter.setEnabled(editable)
        for mode, button in self.tools.items():
            button.setEnabled(has_source if mode == "browse" else editable)
        if not editable and not self.tools["browse"].isChecked():
            self.tools["browse"].setChecked(True)
            self.tool_changed.emit("browse")
        self.undo_button.setEnabled(not self._roi_active and bool(self._undo) and preview is None)
        self.clear_slice_button.setEnabled(
            bool(not self._roi_active and editable and preview is None and np.any(self.mask[self._k]))
        )
        self.save_button.setEnabled(has_source and preview is None and not self._is_saved_zero())
        self.zero_button.setEnabled(bool(has_source and preview is None
                                         and not np.any(self.mask) and not self._is_saved_zero()))
        ai_running = bool(self._ai_workers)
        has_ai = self._ai_cached is not None
        self.ai_load_button.setEnabled(has_source and has_ai and not ai_running and preview is None)
        self.ai_metrics_button.setEnabled(has_ai)
        self.ai_delete_button.setEnabled(has_source and has_ai and not ai_running and preview is None)
        self.ai_settings_button.setEnabled(not ai_running)
        self._sync_ai_controls()

    def _save_clicked(self):
        self._save()

    def _open_summary(self):
        try:
            path = self.store.refresh_summary()
        except (OSError, ValueError, RuntimeError) as exc:
            QMessageBox.warning(self, "总表更新失败", str(exc))
            return
        if not QDesktopServices.openUrl(QUrl.fromLocalFile(str(path.resolve()))):
            QMessageBox.warning(self, "无法打开总表", str(path))

    def _choose_save_path(self):
        folder = QFileDialog.getExistingDirectory(self, "选择测量记录保存文件夹", str(self.store.root))
        if not folder:
            return
        try:
            root = Path(folder).resolve()
            if root == self.store.root.resolve():
                return
            previous_roots = (self.store.root, *self.store.history_roots)
            legacy_root = self.store.legacy_root
            candidate = MeasurementStore(root, legacy_root, history_roots=previous_roots)
            with TemporaryDirectory(prefix=".dicomreader-", dir=root):
                pass
            history_roots = save_measurement_location(root, candidate.history_roots)
            self.store = MeasurementStore(root, legacy_root, history_roots=history_roots)
        except (OSError, ValueError, RuntimeError) as exc:
            QMessageBox.warning(self, "保存路径设置失败", str(exc))
            return

        self.save_path_button.setToolTip(f"更改测量记录的保存文件夹。\n当前目录 {self.store.root}")
        listing_error = self._populate_history()
        current = self._entry.record.get("revision_id") if self._entry else None
        self._ref_index = next((i for i, ref in enumerate(self._refs, 1)
                                if ref.revision_id == current), 0)
        with QSignalBlocker(self.history):
            self.history.setCurrentIndex(self._ref_index)
        message = "测量记录保存路径已更新"
        if listing_error:
            message += "。部分修订未通过读取校验。"
        self.note.setText(message)
        self.note.setToolTip("\n".join(filter(None, (str(self.store.root), listing_error))))

    def _fields(self):
        level, rater = self.level.currentData(), self.rater.text().strip()
        if not level or not rater:
            QMessageBox.warning(self, "测量信息待填写", "请选择节段并填写测量者。")
            return None
        return level, rater

    def _save(self, *, earlier_vol=None, evidence=None):
        if self.volume is None:
            return False
        fields = self._fields()
        if fields is None:
            return False
        try:
            saved = self.store.save(
                self.volume, self.mask, *fields, current_k=self._k,
                parent_revision_id=self._entry.record.get("revision_id") if self._entry else None,
                earlier_vol=earlier_vol, zero_evidence=evidence,
                patient_name=self.patient.get("patient_name"))
        except (OSError, ValueError, RuntimeError) as exc:
            QMessageBox.warning(self, "保存失败", str(exc))
            return False
        self._entry = saved
        self._dirty = False
        self._ai_assisted = False
        listing_error = self._populate_history()
        self._ref_index = next((i for i, ref in enumerate(self._refs, 1)
                                if ref.revision_id == saved.record["revision_id"]), 0)
        with QSignalBlocker(self.history):
            self.history.setCurrentIndex(self._ref_index)
        message = "已保存草稿" if saved.record.get("kind") == "draft" else "已保存测量记录"
        if saved.overwrite_error:
            message += "。旧文件夹暂未完全清理。"
        if saved.summary_error:
            message += "。Excel 总表暂未更新，点击「打开总表」可重试。"
        if listing_error:
            message += "。部分修订未通过读取校验。"
        self.note.setText(message)
        self.note.setToolTip("\n".join(filter(None, (
            str(saved.path), listing_error, saved.overwrite_error, saved.summary_error,
        ))))
        self._refresh()
        self._trigger_auto_dataset_sync(self.volume)
        return True

    def _save_zero(self):
        if self.volume is None or np.any(self.mask):
            return
        level, rater = self.level.currentData(), self.rater.text().strip()
        if not rater:
            QMessageBox.warning(self, "测量信息待填写", "请填写测量者。")
            return
        volume = self.volume
        current_date = _study_date(volume.meta.get("study_date", ""))
        exams = [exam for exam in self.patient.get("exams", [])
                 if current_date and (earlier := _study_date(exam.get("study_date", "")))
                 and earlier < current_date and exam.get("study_uid") != volume.meta.get("study_uid")]
        if not exams:
            QMessageBox.information(self, "缺少既往依据", "目录中没有日期早于本次的同组检查。")
            return
        dialog = PriorEvidenceDialog(volume, exams, level, self.store, self)
        dialog.set_anonymized(self._anonymized)
        try:
            if dialog.exec() != QDialog.Accepted:
                return
            if (self.volume is not volume or np.any(self.mask)
                    or (level, rater) != (self.level.currentData(), self.rater.text().strip())):
                QMessageBox.warning(self, "检查已变化", "请在当前检查重新核对既往依据。")
                return
            index = self.level.findData(dialog.evidence["earlier_level"])
            self.level.setCurrentIndex(index)
            self._save(earlier_vol=dialog.volume, evidence=dialog.evidence)
        finally:
            dialog.deleteLater()
