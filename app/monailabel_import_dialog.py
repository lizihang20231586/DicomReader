# -*- coding: utf-8 -*-
"""「导入 AI 预标注」对话框：把 MONAI Label 等外部分割结果回流到阅片器。

面向不使用命令行的医生：选文件夹 → 看预览表 → 点导入，全程无需输入任何命令。
核心逻辑复用 spine_reader/monailabel_import.py，与命令行脚本同一份实现。
"""
from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import QThread, Qt, Signal
from PySide6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QComboBox,
    QDialog,
    QFileDialog,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
)

from spine_reader.monailabel_import import (
    ImportSummary,
    build_series_index,
    execute_import,
    list_label_files,
    load_case_id_map,
    plan_import,
)
from spine_reader.spinodyne import SpinodyneCache

LEVEL_CHOICES = ["（不指定，由医生在界面上选）", "T12/L1", "L1/2", "L2/3", "L3/4", "L4/5", "L5/S1"]

STATUS_COLORS = {
    "ready": Qt.GlobalColor.darkGreen,
    "imported": Qt.GlobalColor.darkGreen,
    "cached": Qt.GlobalColor.darkYellow,
    "empty": Qt.GlobalColor.darkYellow,
    "unresolved": Qt.GlobalColor.darkRed,
    "error": Qt.GlobalColor.darkRed,
    "failed": Qt.GlobalColor.darkRed,
    "ineligible": Qt.GlobalColor.darkRed,
}


class _ScanWorker(QThread):
    """后台建立序列索引并解析标签去向（不载入 DICOM 像素）。"""

    progress = Signal(int, int, str)
    finished_ok = Signal(object, int)
    failed = Signal(str)

    def __init__(self, labels_dir, data_root, catalog_data, cache_root,
                 level, force, state_path, parent=None):
        super().__init__(parent)
        self._labels_dir = labels_dir
        self._data_root = data_root
        self._catalog_data = catalog_data
        self._cache_root = cache_root
        self._level = level
        self._force = force
        self._state_path = state_path

    def run(self):
        try:
            label_files = list_label_files(self._labels_dir)
            if not label_files:
                self.failed.emit("这个文件夹里没有找到任何 .nii.gz 标签文件。")
                return
            self.progress.emit(0, len(label_files), "正在扫描影像库…")
            index = build_series_index(
                self._data_root,
                catalog_data=self._catalog_data,
                progress=lambda done, total, name: self.progress.emit(
                    0, len(label_files), f"正在扫描影像库 {done}/{total}…"),
            )
            case_id_map = {}
            if self._state_path and Path(self._state_path).is_file():
                try:
                    case_id_map = load_case_id_map(self._state_path)
                except (OSError, ValueError):
                    case_id_map = {}
            items = plan_import(
                label_files,
                index=index,
                cache=SpinodyneCache(self._cache_root or None),
                case_id_map=case_id_map,
                default_level=self._level,
                force=self._force,
                progress=lambda done, total, name: self.progress.emit(done, total, name),
            )
            self.finished_ok.emit(items, len(index))
        except Exception as exc:  # noqa: BLE001 - 后台线程必须把异常交回界面
            self.failed.emit(f"{type(exc).__name__}: {exc}")


class _ImportWorker(QThread):
    """后台载入体数据并写入独立 AI 缓存库。"""

    progress = Signal(int, int, str)
    finished_ok = Signal(object)
    failed = Signal(str)

    def __init__(self, items, cache_root, parent=None):
        super().__init__(parent)
        self._items = items
        self._cache_root = cache_root
        self._cancel = False

    def cancel(self):
        self._cancel = True

    def run(self):
        try:
            summary = execute_import(
                self._items,
                cache=SpinodyneCache(self._cache_root or None),
                progress=lambda done, total, name: self.progress.emit(done, total, name),
                should_cancel=lambda: self._cancel,
            )
            self.finished_ok.emit(summary)
        except Exception as exc:  # noqa: BLE001
            self.failed.emit(f"{type(exc).__name__}: {exc}")


class MonaiLabelImportDialog(QDialog):
    """选文件夹 → 预览 → 导入，三步完成 AI 预标注回流。"""

    def __init__(self, data_root, *, catalog_data=None, cache_root: str = "",
                 state_path: str = "", parent=None):
        super().__init__(parent)
        self.setWindowTitle("导入 AI 预标注")
        self.setMinimumSize(820, 520)
        self._data_root = str(data_root)
        self._catalog_data = catalog_data
        self._cache_root = cache_root
        self._state_path = state_path
        self._items: list = []
        self._labels_dir = ""
        self._scan_worker: _ScanWorker | None = None
        self._import_worker: _ImportWorker | None = None
        self.imported_count = 0
        self._build_ui()

    # ---------------------------------------------------------------- 界面

    def _build_ui(self):
        layout = QVBoxLayout(self)
        layout.setSpacing(10)

        intro = QLabel(
            "把 MONAI Label 等外部 AI 产出的分割标签导入阅片器。导入后会作为"
            "「AI 标注」叠加层显示，<b>不会覆盖任何已有的医生勾画</b>；"
            "仍需医生修订并点「记入结果表」才算定稿。"
        )
        intro.setWordWrap(True)
        intro.setTextFormat(Qt.RichText)
        layout.addWidget(intro)

        pick_row = QHBoxLayout()
        self.folder_label = QLabel("尚未选择标签文件夹")
        self.folder_label.setProperty("tone", "muted")
        self.folder_label.setWordWrap(True)
        pick_btn = QPushButton("选择标签文件夹…")
        pick_btn.setProperty("role", "accent")
        pick_btn.clicked.connect(self._choose_folder)
        pick_row.addWidget(pick_btn)
        pick_row.addWidget(self.folder_label, 1)
        layout.addLayout(pick_row)

        option_row = QHBoxLayout()
        option_row.addWidget(QLabel("统一标注节段"))
        self.level_box = QComboBox()
        self.level_box.addItems(LEVEL_CHOICES)
        self.level_box.setToolTip("外部 AI 通常只给出一个前景类，不知道是哪一节。\n"
                                  "若这批标签都属于同一节段可在此指定；留空则由医生在阅片器里选。")
        option_row.addWidget(self.level_box)
        self.force_box = QCheckBox("覆盖已有的 AI 结果")
        self.force_box.setToolTip("默认跳过已经有 AI 结果的序列，避免覆盖 Spinodyne 的推理结果。")
        option_row.addWidget(self.force_box)
        option_row.addStretch(1)
        self.rescan_btn = QPushButton("重新解析")
        self.rescan_btn.setEnabled(False)
        self.rescan_btn.clicked.connect(self._start_scan)
        option_row.addWidget(self.rescan_btn)
        layout.addLayout(option_row)

        self.table = QTreeWidget()
        self.table.setColumnCount(4)
        self.table.setHeaderLabels(["标签文件", "对应检查", "状态", "说明"])
        self.table.setRootIsDecorated(False)
        self.table.setAlternatingRowColors(True)
        self.table.setSelectionMode(QAbstractItemView.NoSelection)
        self.table.header().setSectionResizeMode(0, QHeaderView.ResizeToContents)
        self.table.header().setSectionResizeMode(1, QHeaderView.ResizeToContents)
        self.table.header().setSectionResizeMode(3, QHeaderView.Stretch)
        layout.addWidget(self.table, 1)

        self.progress = QProgressBar()
        self.progress.setVisible(False)
        layout.addWidget(self.progress)

        self.status_label = QLabel("请先选择 MONAI Label 的标签文件夹（通常是 labels\\final）。")
        self.status_label.setWordWrap(True)
        layout.addWidget(self.status_label)

        button_row = QHBoxLayout()
        button_row.addStretch(1)
        self.import_btn = QPushButton("开始导入")
        self.import_btn.setProperty("role", "primary")
        self.import_btn.setEnabled(False)
        self.import_btn.clicked.connect(self._start_import)
        self.close_btn = QPushButton("关闭")
        self.close_btn.clicked.connect(self.reject)
        button_row.addWidget(self.import_btn)
        button_row.addWidget(self.close_btn)
        layout.addLayout(button_row)

    # ---------------------------------------------------------------- 交互

    def _choose_folder(self):
        chosen = QFileDialog.getExistingDirectory(
            self, "选择 MONAI Label 标签文件夹（labels\\final）", self._data_root,
        )
        if not chosen:
            return
        self._labels_dir = chosen
        self.folder_label.setText(chosen)
        self.rescan_btn.setEnabled(True)
        self._start_scan()

    def _selected_level(self) -> str:
        index = self.level_box.currentIndex()
        return "" if index <= 0 else self.level_box.currentText()

    def _set_busy(self, busy: bool, text: str = ""):
        self.progress.setVisible(busy)
        self.import_btn.setEnabled(not busy and self._ready_count() > 0)
        self.rescan_btn.setEnabled(not busy and bool(getattr(self, "_labels_dir", "")))
        self.close_btn.setEnabled(not busy)
        if text:
            self.status_label.setText(text)

    def _ready_count(self) -> int:
        return sum(1 for item in self._items if item.status == "ready")

    def _start_scan(self):
        labels_dir = getattr(self, "_labels_dir", "")
        if not labels_dir:
            return
        self.table.clear()
        self._items = []
        self._set_busy(True, "正在解析…")
        self.progress.setRange(0, 0)
        self._scan_worker = _ScanWorker(
            labels_dir, self._data_root, self._catalog_data, self._cache_root,
            self._selected_level(), self.force_box.isChecked(), self._state_path, self,
        )
        self._scan_worker.progress.connect(self._on_progress)
        self._scan_worker.finished_ok.connect(self._on_scan_done)
        self._scan_worker.failed.connect(self._on_failed)
        self._scan_worker.start()

    def _on_progress(self, done: int, total: int, name: str):
        if total and done:
            self.progress.setRange(0, total)
            self.progress.setValue(done)
        else:
            self.progress.setRange(0, 0)
        if name:
            self.status_label.setText(name)

    def _on_scan_done(self, items, index_size: int):
        self._items = list(items)
        self._fill_table()
        ready = self._ready_count()
        blocked = len(self._items) - ready
        self._set_busy(False)
        self.status_label.setText(
            f"影像库中有 {index_size} 个候选矢状序列；本批 {len(self._items)} 个标签中 "
            f"{ready} 个可导入，{blocked} 个需要处理（见表格「说明」列）。"
        )

    def _fill_table(self):
        self.table.clear()
        for item in self._items:
            node = QTreeWidgetItem([
                item.label_path.name,
                item.series_folder or "—",
                item.status_label,
                item.note or ("前景 %d 体素" % item.voxels if item.voxels else ""),
            ])
            colour = STATUS_COLORS.get(item.status)
            if colour is not None:
                node.setForeground(2, colour)
            self.table.addTopLevelItem(node)

    def _start_import(self):
        ready = self._ready_count()
        if not ready:
            return
        confirm = QMessageBox.question(
            self, "确认导入",
            f"将把 {ready} 个 AI 预标注导入独立缓存库。\n\n"
            "这不会修改原始 DICOM，也不会覆盖医生已有的勾画。是否继续？",
            QMessageBox.Yes | QMessageBox.No, QMessageBox.Yes,
        )
        if confirm != QMessageBox.Yes:
            return
        self._set_busy(True, "正在导入…")
        self.progress.setRange(0, ready)
        self._import_worker = _ImportWorker(self._items, self._cache_root, self)
        self._import_worker.progress.connect(self._on_progress)
        self._import_worker.finished_ok.connect(self._on_import_done)
        self._import_worker.failed.connect(self._on_failed)
        self._import_worker.start()

    def _on_import_done(self, summary: ImportSummary):
        self._items = list(summary.items)
        self._fill_table()
        self.imported_count = summary.imported
        self._set_busy(False)
        self.status_label.setText(
            f"导入完成：成功 {summary.imported} 个。"
            "请在阅片器中打开对应检查，点「AI标注」查看叠加层；"
            "医生修订后点「记入结果表」才算定稿。"
        )
        self.import_btn.setEnabled(False)

    def _on_failed(self, message: str):
        self._set_busy(False)
        self.status_label.setText("解析或导入失败。")
        QMessageBox.warning(self, "导入 AI 预标注失败", message)

    def closeEvent(self, event):  # noqa: N802 - Qt 命名
        for worker in (self._scan_worker, self._import_worker):
            if worker is not None and worker.isRunning():
                if isinstance(worker, _ImportWorker):
                    worker.cancel()
                worker.wait(3000)
        super().closeEvent(event)
