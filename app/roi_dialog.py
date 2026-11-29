# -*- coding: utf-8 -*-
"""ImageJ-style Histogram (Ctrl+H) dialog and Results table (Ctrl+M) for ROI grey values.

Supports unified cross-patient standardization:
- Norm255 (0-255 under 1-99% slice percentile auto-window, always computed
  automatically even if the user has not clicked Auto Window).
- Raw DICOM pixel values (after RescaleSlope/Intercept).
- Relative signal intensity ratio against a reference ROI (e.g., CSF) on the same slice.
"""
from __future__ import annotations

import csv
from datetime import datetime
from pathlib import Path
from app.privacy import HIDDEN

from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QFont, QPainter, QPen
from PySide6.QtWidgets import (
    QApplication, QComboBox, QDialog, QFileDialog, QGridLayout, QHBoxLayout,
    QHeaderView, QLabel, QMessageBox, QPushButton, QTableWidget, QTableWidgetItem,
    QVBoxLayout, QWidget,
)

RESULT_COLUMNS = (
    ("index", "#"),
    ("patient", "患者"),
    ("study_date", "检查日期"),
    ("series", "序列"),
    ("plane", "平面"),
    ("slice", "层"),
    ("source", "区域"),
    ("area_mm2", "Area(mm²)"),
    ("n_pixels", "像素数"),
    ("norm255_mean", "统一0-255 Mean(1-99%)"),
    ("norm255_std", "统一0-255 SD"),
    ("norm255_min", "统一0-255 Min"),
    ("norm255_max", "统一0-255 Max"),
    ("norm255_median", "统一0-255 Median"),
    ("mean", "原始DICOM Mean"),
    ("std", "原始DICOM SD"),
    ("min", "原始DICOM Min"),
    ("max", "原始DICOM Max"),
    ("median", "原始DICOM Median"),
    ("mode", "原始DICOM Mode"),
    ("ref_ratio_raw", "RSI（原始信号均值比）"),
    ("ref_ratio_norm255", "自动窗灰度均值比"),
    ("ref_mean_raw", "参考ROI(CSF)原始Mean"),
    ("int_den", "IntDen"),
    ("raw_int_den", "RawIntDen"),
    ("polygon_area_mm2", "多边形面积(mm²)"),
    # 线段、折线、角度测量行：灰度统计列留空；灰度行这三列留空。
    ("measure_kind", "测量类型"),
    ("length_mm", "Length(mm)"),
    ("angle_deg", "Angle(°)"),
)


def _fmt(value, digits=3):
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return "" if value is None else str(value)


class HistogramWidget(QWidget):
    def __init__(self, stats, parent=None):
        super().__init__(parent)
        self.stats = stats
        self.setMinimumSize(320, 155)

    def set_stats(self, stats):
        self.stats = stats
        self.update()

    def paintEvent(self, _event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing, True)
        painter.fillRect(self.rect(), QColor("#FFFFFF"))
        hist = self.stats.get("histogram") or []
        if not hist:
            return
        margin = 8
        plot = QRectF(margin, margin, self.width() - 2 * margin, self.height() - 2 * margin - 16)
        painter.setPen(QPen(QColor("#E2E8F0"), 1, Qt.DashLine))
        for frac in (0.25, 0.5, 0.75):
            gy = plot.top() + plot.height() * frac
            painter.drawLine(QPointF(plot.left(), gy), QPointF(plot.right(), gy))
        top = max(hist) or 1
        bar_w = plot.width() / len(hist)
        painter.setPen(Qt.NoPen)
        painter.setBrush(QColor("#159193"))
        for idx, count in enumerate(hist):
            if count <= 0:
                continue
            h = plot.height() * count / top
            painter.drawRect(QRectF(plot.left() + idx * bar_w, plot.bottom() - h, max(bar_w, 1.0), h))
        painter.setPen(QPen(QColor("#CBD5E1"), 1))
        painter.setBrush(Qt.NoBrush)
        painter.drawRect(plot)
        painter.setPen(QColor("#64748B"))
        painter.setFont(QFont("Microsoft YaHei UI", 8))
        edges = self.stats.get("bin_edges") or [0, 1]
        painter.drawText(QRectF(plot.left(), plot.bottom() + 2, plot.width(), 14),
                         Qt.AlignLeft, _fmt(edges[0], 1))
        painter.drawText(QRectF(plot.left(), plot.bottom() + 2, plot.width(), 14),
                         Qt.AlignRight, _fmt(edges[-1], 1))


class HistogramDialog(QDialog):
    """Equivalent of ImageJ Analyze ▸ Histogram (Ctrl+H) on the current ROI."""
    record_requested = Signal(dict)
    set_reference_requested = Signal(dict)

    def __init__(self, stats, context, parent=None):
        super().__init__(parent)
        self.stats = stats
        self.context = context
        self._reference_saved = False
        self._anonymized = bool(getattr(parent, "_anonymized", False))
        self.setAttribute(Qt.WA_DeleteOnClose, True)
        layout = QVBoxLayout(self)
        self.identity_label = QLabel()
        self.identity_label.setTextFormat(Qt.PlainText)
        layout.addWidget(self.identity_label)
        has_roi = bool(context.get("roi_points"))
        guide = QLabel(
            "先圈脑脊液并设为基准，再圈同层突出物。RSI 为两者的原始信号均值之比。"
            if has_roi else "当前显示整层灰度。开启「圈选 ROI」后可测局部并设置脑脊液基准。")
        guide.setWordWrap(True)
        guide.setProperty("tone", "muted")
        layout.addWidget(guide)

        mode_row = QHBoxLayout()
        mode_row.addWidget(QLabel("显示方式"))
        self.mode_combo = QComboBox()
        self.mode_combo.addItem("自动窗灰度（0–255）", "norm255")
        self.mode_combo.addItem("原始信号（用于 RSI）", "raw")
        self.mode_combo.addItem("屏幕显示灰度（随当前窗宽窗位变化）", "display255")
        self.mode_combo.setCurrentIndex(1 if has_roi else 0)
        self.mode_combo.setToolTip("切换直方图显示的灰度口径。RSI 始终使用原始信号。")
        mode_row.addWidget(self.mode_combo, 1)
        layout.addLayout(mode_row)

        self.hist_widget = HistogramWidget(stats.get("norm255") or stats, self)
        layout.addWidget(self.hist_widget, 1)

        self.grid = QGridLayout()
        self._value_labels = {}
        keys = (
            ("Count", "Count (像素数)"),
            ("Area", "Area (mm²)"),
            ("NormMean", "统一 0-255 Mean ± SD"),
            ("NormRange", "统一 0-255 Min ~ Max (Med)"),
            ("RawMean", "原始 DICOM Mean ± SD"),
            ("RawRange", "原始 DICOM Min ~ Max (Med)"),
            ("Mode", "Mode (众数)"),
            ("RefRatio", "RSI（原始信号均值比）"),
            ("IntDen", "IntDen"),
            ("RawIntDen", "RawIntDen"),
        )
        for idx, (k, title) in enumerate(keys):
            lbl = QLabel()
            lbl.setTextInteractionFlags(Qt.TextSelectableByMouse)
            self._value_labels[k] = (title, lbl)
            self.grid.addWidget(lbl, idx // 2, idx % 2)
        layout.addLayout(self.grid)

        spacing = stats.get("pixel_spacing_mm") or ["", ""]
        note = QLabel(f"像素间距 {_fmt(spacing[0], 4)} × {_fmt(spacing[1], 4)} mm")
        note.setWordWrap(True)
        note.setProperty("tone", "muted")
        note.setStyleSheet("font-size:11px;")
        layout.addWidget(note)

        buttons = QHBoxLayout()
        record = QPushButton("记录到结果表 (Ctrl+M)")
        record.setProperty("role", "primary")
        record.setToolTip("把这次灰度和 RSI 结果加入结果表。")
        set_ref = QPushButton("设为脑脊液基准")
        set_ref.setEnabled(bool(context.get("can_set_reference")))
        set_ref.setToolTip("把当前圈出的脑脊液 ROI 用作这一层的基准。")
        copy = QPushButton("复制")
        copy.setToolTip("复制本次灰度统计，可粘贴到表格或笔记中。")
        close = QPushButton("关闭")
        record.clicked.connect(lambda: self.record_requested.emit({**self.context, **self.stats}))
        set_ref.clicked.connect(self._set_as_reference)
        copy.clicked.connect(self._copy)
        close.clicked.connect(self.close)
        for button in (record, set_ref, copy, close):
            buttons.addWidget(button)
        layout.addLayout(buttons)
        self.mode_combo.currentIndexChanged.connect(self._update_mode)
        self._update_mode()
        self.resize(490, 460)
        self.set_anonymized(self._anonymized)

    def set_anonymized(self, enabled):
        self._anonymized = bool(enabled)
        patient = "匿名患者" if enabled else self.context.get("patient", "")
        series = HIDDEN if enabled else self.context.get("series", "")
        self.setWindowTitle(f"灰度直方图 · {series} · 第 {self.context.get('slice', '')} 层")
        self.identity_label.setText(
            f"{patient}  {self.context.get('study_date', '')}  ·  "
            f"{self.context.get('plane_label', '')}  ·  区域：{self.context.get('source', '')}")

    def _active_substats(self) -> dict:
        mode = self.mode_combo.currentData()
        return self.stats.get(mode) or self.stats

    def _update_mode(self):
        sub = self._active_substats()
        self.hist_widget.set_stats(sub)
        norm = self.stats.get("norm255") or self.stats
        raw = self.stats.get("raw") or self.stats
        ratio_raw = self.context.get("ref_ratio_raw")
        if self._reference_saved:
            ratio_str = "已设为本层基准"
        elif ratio_raw is not None:
            ratio_str = f"{ratio_raw:.3f}"
        else:
            ratio_str = "本层未设脑脊液基准" if self.context.get("roi_points") else "圈选 ROI 后可测"
        values = {
            "Count": str(self.stats["n_pixels"]),
            "Area": f"{_fmt(self.stats['area_mm2'], 2)} mm²",
            "NormMean": f"{_fmt(norm['mean'], 2)} ± {_fmt(norm['std'], 2)}",
            "NormRange": f"{_fmt(norm['min'], 1)} ~ {_fmt(norm['max'], 1)} (Med {_fmt(norm['median'], 1)})",
            "RawMean": f"{_fmt(raw['mean'], 2)} ± {_fmt(raw['std'], 2)}",
            "RawRange": f"{_fmt(raw['min'], 0)} ~ {_fmt(raw['max'], 0)} (Med {_fmt(raw['median'], 1)})",
            "Mode": _fmt(sub["mode"], 2),
            "RefRatio": ratio_str,
            "IntDen": _fmt(sub["int_den"], 2),
            "RawIntDen": _fmt(sub["raw_int_den"], 1),
        }
        for k, (title, lbl) in self._value_labels.items():
            lbl.setText(f"<b>{title}:</b> {values.get(k, '')}")

    def _set_as_reference(self):
        self.set_reference_requested.emit({**self.context, **self.stats})
        self._reference_saved = True
        self.context["ref_ratio_raw"] = 1.0
        self.context["ref_ratio_norm255"] = 1.0 if self.stats["norm255_mean"] > 1e-6 else None
        self._update_mode()

    def _copy(self):
        keys = (
            "n_pixels", "area_mm2",
            "norm255_mean", "norm255_std", "norm255_min", "norm255_max", "norm255_median",
            "mean", "std", "min", "max", "median",
        )
        header = "\t".join((
            "Count", "Area(mm²)",
            "Norm255_Mean", "Norm255_SD", "Norm255_Min", "Norm255_Max", "Norm255_Median",
            "Raw_Mean", "Raw_SD", "Raw_Min", "Raw_Max", "Raw_Median",
        ))
        QApplication.clipboard().setText(header + "\n" + "\t".join(_fmt(self.stats.get(k)) for k in keys))


class ResultsWindow(QDialog):
    """Equivalent of ImageJ's Results table, accumulated across measurements."""

    def __init__(self, default_dir, parent=None):
        super().__init__(parent)
        self._anonymized = bool(getattr(parent, "_anonymized", False))
        self.setWindowTitle("Results · ROI 灰度与长度角度测量结果（含 1-99% 统一 0-255 灰度 + 原始 DICOM 值 + CSF 参考比值）")
        self.default_dir = Path(default_dir)
        self.rows = []
        self.table = QTableWidget(0, len(RESULT_COLUMNS))
        self.table.setHorizontalHeaderLabels([title for _, title in RESULT_COLUMNS])
        self.table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
        layout = QVBoxLayout(self)
        layout.addWidget(self.table, 1)
        buttons = QHBoxLayout()
        for title, slot in (("复制全部", self.copy_all), ("导出 CSV…", self.export_csv),
                            ("删除选中行", self.delete_selected), ("清空", self.clear)):
            button = QPushButton(title)
            if slot == self.export_csv:
                button.setToolTip("导出本地完整研究记录，包含原始患者信息。匿名显示时复制按钮使用遮蔽后的内容。")
            button.clicked.connect(slot)
            buttons.addWidget(button)
        layout.addLayout(buttons)
        self.resize(1220, 340)

    def add(self, record: dict, *, show: bool = True):
        row = {key: record.get(key) for key, _ in RESULT_COLUMNS}
        row["index"] = len(self.rows) + 1
        self.rows.append(row)
        r = self.table.rowCount()
        self.table.insertRow(r)
        for c, (key, _) in enumerate(RESULT_COLUMNS):
            self.table.setItem(r, c, QTableWidgetItem(_fmt(self._display_value(row, key))))
        self.table.scrollToBottom()
        if show:
            self.show()
            self.raise_()

    def _text(self):
        lines = ["\t".join(title for _, title in RESULT_COLUMNS)]
        lines += ["\t".join(_fmt(self._display_value(row, key)) for key, _ in RESULT_COLUMNS)
                  for row in self.rows]
        return "\n".join(lines)

    def _display_value(self, row, key):
        if self._anonymized and key == "patient":
            return "匿名患者"
        if self._anonymized and key == "series":
            return HIDDEN
        return row[key]

    def set_anonymized(self, enabled):
        self._anonymized = bool(enabled)
        for index, row in enumerate(self.rows):
            for col, (key, _) in enumerate(RESULT_COLUMNS):
                self.table.item(index, col).setText(_fmt(self._display_value(row, key)))

    def copy_all(self):
        QApplication.clipboard().setText(self._text())

    def export_csv(self):
        if not self.rows:
            return
        self.default_dir.mkdir(parents=True, exist_ok=True)
        default = self.default_dir / f"roi_results_{datetime.now():%Y%m%d_%H%M%S}.csv"
        path, _ = QFileDialog.getSaveFileName(self, "导出本地完整结果表（含原始患者信息）",
                                             str(default), "CSV (*.csv)")
        if not path:
            return
        self.save_csv(path)
        QMessageBox.information(self, "已导出", path)

    def save_csv(self, path):
        with open(path, "w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow([title for _, title in RESULT_COLUMNS])
            for row in self.rows:
                writer.writerow([_fmt(row[key], 4) for key, _ in RESULT_COLUMNS])

    def delete_selected(self):
        for r in sorted({index.row() for index in self.table.selectedIndexes()}, reverse=True):
            self.table.removeRow(r)
            del self.rows[r]
        for i, row in enumerate(self.rows):
            row["index"] = i + 1
            self.table.setItem(i, 0, QTableWidgetItem(str(i + 1)))

    def clear(self):
        self.rows.clear()
        self.table.setRowCount(0)
