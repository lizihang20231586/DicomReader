# -*- coding: utf-8 -*-
"""Local review and annotation of acquired DICOM slices."""
from __future__ import annotations

import logging
import math
import sys
from collections import Counter
from pathlib import Path
from urllib.parse import urlsplit

from PySide6.QtCore import QEvent, QItemSelectionModel, QPointF, QSignalBlocker, QSize, Qt, QTimer, Slot
from PySide6.QtGui import (
    QAction, QActionGroup, QColor, QFont, QIcon, QKeySequence, QPainter, QPen, QPixmap, QRadialGradient, QShortcut,
)
from PySide6.QtWidgets import (
    QAbstractItemView, QApplication, QComboBox, QFileDialog, QFrame, QGridLayout, QHBoxLayout, QHeaderView, QInputDialog, QLabel, QLineEdit,
    QMainWindow, QMenu, QMessageBox, QPushButton, QScrollArea, QSizePolicy, QSplitter, QTableWidget, QTabWidget,
    QTableWidgetItem, QToolBar, QToolButton, QTreeWidget, QTreeWidgetItem, QVBoxLayout, QWidget,
)

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.corner_toast import CornerToast
from app.derived_window import DerivedCoronalWindow
from app.ai_batch_dialog import confirm_ai_batch
from app.icons import brand_badge_pixmap, ui_icon
from app.privacy import HIDDEN, IDENTITY_KEYS, NOTICE, PrivacyLineEdit, PrivacyStatusBar
from app.measurement_panel import MeasurementPanel
from app.remote_control import GuiRemoteServer
from app.viewer import SliceCanvas
from app.workers import CatalogWorker, DeriveWorker, ExamWorker, LoadWorker
from spine_reader import geometry
from spine_reader import patient_groups as groups
from spine_reader.measure_geometry import ANGLE_TOOLS, measure_values

# 日志只在 app.main 启动时初始化；未初始化时（如测试）这些调用不产生任何输出。
log = logging.getLogger("dicom-reader.app")

ROLE_SERIES_DIR = Qt.UserRole + 1
ROLE_KIND = Qt.UserRole + 3
ROLE_DATA = Qt.UserRole + 4
ROLE_SEARCH = Qt.UserRole + 5
ROLE_FOLDER = Qt.UserRole + 6
ROLE_MRI_COUNT = Qt.UserRole + 7
ROLE_FIRST_MRI_DATE = Qt.UserRole + 8
ROLE_DISPLAY = Qt.UserRole + 9

PLANES = ("sagittal", "axial", "coronal")
PLANE_LABELS = {"sagittal": "矢状位", "axial": "轴位", "coronal": "冠状位", "other": "序列"}
LAYOUT_MODES = {
    "single": "单窗",
    "horizontal": "左右双窗",
    "vertical": "上下双窗",
    "three": "三窗并排",
}


def _layout_icon(mode):
    pixmap = QPixmap(48, 32)
    pixmap.fill(Qt.transparent)
    painter = QPainter(pixmap)
    painter.setPen(QPen(QColor("#35534F"), 1.2))
    painter.setBrush(QColor("#DCECE8"))
    rects = {
        "single": ((3, 3, 42, 26),),
        "horizontal": ((3, 3, 20, 26), (24, 3, 21, 26)),
        "vertical": ((3, 3, 42, 12), (3, 16, 42, 13)),
        "three": ((3, 3, 13, 26), (17, 3, 13, 26), (31, 3, 14, 26)),
    }[mode]
    for rect in rects:
        painter.drawRect(*rect)
    painter.end()
    return QIcon(pixmap)


class MainWindow(QMainWindow):
    def __init__(self, *, data_root=None, autoload_catalog=True, measurement_store=None, measurement_rater=""):
        super().__init__()
        self.setObjectName("readerWindow")
        self.setStatusBar(PrivacyStatusBar(self))
        self.setWindowTitle("重吸收阅片器 DicomReader")
        self.resize(1500, 900)
        self._catalog = None
        self._catalog_worker = None
        self._pending_import_root = None
        self._pending_import_result = None
        self._threads = set()
        self._closing = False
        self._request_counter = 0
        self._exam_request = 0
        self._load_requests = {}
        self._exam_cache = {}
        self._exam = self._patient = self._exam_item = self._selected_item = None
        self._discovered = {}
        self._planned = {}
        self._headers = {}
        self._volumes = {}
        self._active_role = None
        self._requested_series = ""
        self._alternate_sag = False
        self._alternate_ax = False
        self._ready = False
        self._vol = None
        self._layout_mode = "horizontal"
        # 匿名显示与派生冠状位窗口（新增功能；默认都关闭，不影响原有流程）。
        self._anonymized = False
        self._derived_window = None
        self._derived_source = None
        self._derived_position = None
        self._derive_requests = 0
        self._derive_pending = False
        self._derive_worker = None
        # 后台 AI 测量任务：病人列表里的渐变呼吸红点、左下角自动渐隐提示，以及点开后自动显示 AI 标注。
        self._ai_jobs = []
        self._ai_unread_done = []
        self._ai_marker_phase = 0
        self._ai_marker_icons = None
        self._ai_done_box = None
        self._ai_done_job = None
        self._ai_reveal = None
        self._ai_marker_timer = QTimer(self)
        self._ai_marker_timer.setInterval(90)
        self._ai_marker_timer.timeout.connect(self._blink_ai_markers)

        from spine_reader.config import DATA_ROOT
        self._root = str(DATA_ROOT if data_root is None else data_root)
        self._groups = groups.PatientGroups(self._root)
        self._patient_items = []
        self._folder_items = {}
        self._patient_anchors = {}
        self._build_ui(measurement_store, measurement_rater)
        self._corner_toast = CornerToast(self)
        self._remote_server = GuiRemoteServer(self)
        self._remote_server.start()
        if autoload_catalog:
            self._start_catalog(self._root)

    def _build_ui(self, measurement_store, measurement_rater):
        data_toolbar = QToolBar("数据目录", self)
        data_toolbar.setObjectName("dataToolbar")
        data_toolbar.setMovable(False)
        self.addToolBar(data_toolbar)
        self.addToolBarBreak()
        toolbar = QToolBar("阅片工具", self)
        toolbar.setObjectName("reviewToolbar")
        toolbar.setMovable(False)
        self.addToolBar(toolbar)
        self.root_edit = PrivacyLineEdit(self._root)
        self.root_edit.setAccessibleName("数据根目录")
        self.root_edit.setMinimumWidth(220)
        self.root_edit.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.root_edit.setToolTip(self._root)
        self.root_edit.textChanged.connect(self.root_edit.setToolTip)
        browse_btn = QPushButton(ui_icon("folder", size=18), "浏览…")
        browse_btn.setProperty("role", "accent")
        self.import_exam_btn = QPushButton(ui_icon("folder", size=18), "导入检查…")
        self.import_exam_btn.setProperty("role", "accent")
        self.import_exam_btn.setObjectName("importExamButton")
        refresh_btn = QPushButton(ui_icon("refresh", "#FFFFFF", 18), "刷新索引")
        refresh_btn.setProperty("role", "primary")
        force_btn = QPushButton("强制重建")
        force_btn.setProperty("role", "quiet")
        browse_btn.setToolTip("选择存放 DICOM 影像的文件夹。")
        self.import_exam_btn.setToolTip("选择单个 DICOM 检查文件夹，自动识别患者与腰椎序列并按规范重命名后加入当前数据根目录。")
        refresh_btn.setToolTip("重新读取这个目录的检查列表，优先使用有效索引。")
        force_btn.setToolTip("从头扫描目录。替换了原有片子或刷新后仍找不到检查时可用。")
        brand_row = QWidget()
        brand_row_layout = QHBoxLayout(brand_row)
        brand_row_layout.setContentsMargins(0, 0, 6, 0)
        brand_row_layout.setSpacing(9)
        brand_icon = QLabel()
        brand_icon.setPixmap(brand_badge_pixmap(30))
        brand_icon.setFixedSize(30, 30)
        brand = QLabel("DicomReader")
        brand.setObjectName("readerBrand")
        brand_pill = QLabel("腰椎重吸收")
        brand_pill.setObjectName("brandPill")
        brand_row_layout.addWidget(brand_icon)
        brand_row_layout.addWidget(brand)
        brand_row_layout.addWidget(brand_pill)
        data_toolbar.addWidget(brand_row)
        data_toolbar.addSeparator()
        data_label = QLabel("数据根目录")
        data_label.setProperty("tone", "muted")
        for widget in (data_label, self.root_edit, browse_btn, self.import_exam_btn, refresh_btn, force_btn):
            data_toolbar.addWidget(widget)
        data_toolbar.addSeparator()
        self.derived_button = QPushButton(ui_icon("coronal", size=18), "生成冠状位")
        self.derived_button.setCheckable(True)
        self.derived_button.setEnabled(False)
        self.anon_button = QPushButton(ui_icon("anon", size=18), "匿名显示")
        self.anon_button.setCheckable(True)
        self.anon_button.setToolTip(
            "遮蔽患者身份、输入的搜索词、路径和序列名称。搜索和本地保存仍使用原始资料。\n" + NOTICE)
        for widget in (self.derived_button, self.anon_button):
            data_toolbar.addWidget(widget)
        self.layout_button = QPushButton(ui_icon("layout", size=18), "布局")
        self.layout_button.setToolTip("选择单窗、双窗或三窗布局")
        layout_menu = QMenu(self.layout_button)
        layout_menu.setToolTipsVisible(True)
        layout_group = QActionGroup(self.layout_button)
        layout_group.setExclusive(True)
        self.layout_actions = {}
        for mode, label in LAYOUT_MODES.items():
            action = QAction(_layout_icon(mode), label, layout_menu)
            action.setCheckable(True)
            action.setToolTip(f"以{label}方式显示当前检查的序列。")
            action.setChecked(mode == self._layout_mode)
            action.triggered.connect(lambda checked=False, mode=mode: self._set_layout_mode(mode))
            layout_group.addAction(action)
            layout_menu.addAction(action)
            self.layout_actions[mode] = action
        self.layout_button.setMenu(layout_menu)
        self.sync_button = QPushButton(ui_icon("sync", size=18), "联动定位")
        self.sync_button.setCheckable(True)
        self.sync_button.setChecked(True)
        self.sync_button.setToolTip("点选一个窗格，其他窗格跳到覆盖该点的层面。关闭后各窗独立翻层。")
        self.phase_buttons = {}
        phase_defs = (
            ("t2", "T2平扫", "查看当前检查的普通 T2 矢状位和轴位。"),
            ("t2_fs", "T2压脂", "查看抑制了脂肪信号的 T2 矢状位影像。"),
            ("t1", "T1相", "查看当前检查的 T1 矢状位影像。"),
            ("ce", "增强+C", "查看当前检查注射造影剂后的增强影像。"),
        )
        for key, label, tip in phase_defs:
            btn = QPushButton(label)
            btn.setCheckable(True)
            btn.setEnabled(False)
            btn.setProperty("group", "phase")
            btn.setToolTip(tip)
            btn.clicked.connect(lambda checked=False, phase=key: self._switch_phase(phase))
            self.phase_buttons[key] = btn
        self.auto_wl_btn = QPushButton(ui_icon("contrast", "#17558F", 18), "自动窗 (1-99%)")
        self.auto_wl_btn.setProperty("role", "accent")
        self.auto_wl_btn.setToolTip("根据本层大多数像素自动调亮度和对比度。")
        self.roi_button = QPushButton(ui_icon("roi", size=18), "ROI灰度")
        self.roi_button.setCheckable(True)
        self.roi_button.setToolTip(
            "圈出要测灰度的区域。此模式会暂时藏起体积勾画。\n"
            "按 Ctrl+H 测灰度，Ctrl+Z 撤销 ROI，再点此按钮退出。")
        self.ai_overlay_button = QPushButton("AI标注")
        self.ai_overlay_button.setCheckable(True)
        self.ai_overlay_button.setEnabled(False)
        self.ai_overlay_button.setToolTip(
            "一键显示/隐藏 Spinodyne AI 实时标注层（椎体、椎间盘、椎管标签 + 洋红色突出物）。\n"
            "完全独立于医生体积勾画和 ROI/RSI，不会影响任何人工测量。"
        )
        self.histogram_btn = QPushButton(ui_icon("hist", size=18), "直方图 Ctrl+H")
        self.histogram_btn.setToolTip("看圈选 ROI 的灰度分布。浏览模式下可看整层的分布。")
        self.results_btn = QPushButton(ui_icon("table", size=18), "结果表")
        self.results_btn.setToolTip("查看已加入表格的灰度和 RSI 结果，可导出 CSV。")
        self.export_btn = QPushButton(ui_icon("export", "#17558F", 18), "导出影像…")
        self.export_btn.setProperty("role", "accent")
        self.export_btn.setToolTip("导出当前窗格的序列。可保存一张 PNG 预览，也可导出整组切片供科研分析。")
        self.copy_metadata_btn = QPushButton(ui_icon("copy", size=18), "复制元数据")
        self.copy_metadata_btn.setToolTip("复制当前窗格的序列名称、层距等信息，可粘贴到笔记中。")
        for widget in (self.layout_button, self.sync_button, self.auto_wl_btn):
            toolbar.addWidget(widget)
        toolbar.addSeparator()
        for btn in self.phase_buttons.values():
            toolbar.addWidget(btn)
        toolbar.addSeparator()
        for widget in (self.ai_overlay_button, self.roi_button, self.histogram_btn, self.results_btn):
            toolbar.addWidget(widget)
        toolbar.addSeparator()
        for widget in (self.export_btn, self.copy_metadata_btn):
            toolbar.addWidget(widget)
        self.ai_overlay_button.toggled.connect(self._set_ai_overlay_visible)
        self.roi_button.toggled.connect(self._set_roi_mode)
        self.histogram_btn.clicked.connect(self._show_histogram)
        self.results_btn.clicked.connect(self._show_results)
        browse_btn.clicked.connect(self._browse_root)
        self.import_exam_btn.clicked.connect(self._begin_exam_import)
        refresh_btn.clicked.connect(lambda: self._start_catalog(self.root_edit.text().strip()))
        force_btn.clicked.connect(lambda: self._start_catalog(self.root_edit.text().strip(), force=True))
        self.auto_wl_btn.clicked.connect(lambda: self.canvas.auto_window_percentile())
        self.sync_button.toggled.connect(self._update_reference)
        self.export_btn.clicked.connect(self._export_current)
        self.copy_metadata_btn.clicked.connect(self._copy_metadata)
        self.derived_button.clicked.connect(self._toggle_derived_coronal)
        self.anon_button.toggled.connect(self._set_anonymized)

        splitter = QSplitter(Qt.Horizontal)
        splitter.setContentsMargins(10, 8, 10, 8)
        splitter.setHandleWidth(8)
        self.tree = QTreeWidget()
        self.tree.setObjectName("patientTree")
        self.tree.setAlternatingRowColors(True)
        self.tree.setUniformRowHeights(True)
        self.tree.setIndentation(14)
        self.tree.setSelectionMode(QAbstractItemView.ExtendedSelection)
        self.tree.setContextMenuPolicy(Qt.CustomContextMenu)
        self.tree.setHeaderLabels(["患者 / 检查 / 序列", "平面", "层数", "评分"])
        tree_header = self.tree.header()
        tree_header.setStretchLastSection(False)
        tree_header.setSectionResizeMode(QHeaderView.Interactive)
        for column, width in enumerate((198, 52, 40, 74)):
            self.tree.setColumnWidth(column, width)
        self._tree_multi_selecting = False
        self.tree.viewport().installEventFilter(self)
        self.tree.itemExpanded.connect(self._on_exam_expanded)
        self.tree.currentItemChanged.connect(self._on_series_selected)
        self.tree.itemSelectionChanged.connect(self._sync_group_controls)
        self.tree.customContextMenuRequested.connect(self._patient_context_menu)
        tree_panel = QWidget()
        tree_panel.setObjectName("patientPanel")
        tree_layout = QVBoxLayout(tree_panel)
        tree_layout.setContentsMargins(10, 10, 10, 9)
        tree_layout.setSpacing(7)
        panel_head = QHBoxLayout()
        panel_head.setContentsMargins(2, 0, 2, 0)
        panel_title = QLabel("患者检查目录")
        panel_title.setObjectName("panelHeader")
        self.catalog_count_label = QLabel("等待索引")
        self.catalog_count_label.setObjectName("panelCountPill")
        panel_head.addWidget(panel_title)
        panel_head.addStretch(1)
        panel_head.addWidget(self.catalog_count_label)
        tree_layout.addLayout(panel_head)
        group_row = QHBoxLayout()
        group_row.setSpacing(5)
        self.patient_view = QComboBox()
        self.patient_view.setAccessibleName("患者分类方式")
        self.patient_view.setToolTip("按当前目录中的独立 MRI 检查次数归类，或查看自己建立的分组。补充增强并入原检查。")
        for label, view in (("全部患者", groups.ALL), ("按 MRI 次数", groups.MRI), ("自定义分组", groups.CUSTOM)):
            self.patient_view.addItem(label, view)
        self.patient_view.currentIndexChanged.connect(self._change_patient_view)
        self.new_group_btn = QPushButton("新建组")
        self.new_group_btn.clicked.connect(lambda: self._new_patient_group())
        self.assign_group_btn = QPushButton("归组…")
        self.assign_group_btn.setToolTip("把选中的患者放入一个自定义分组。按住 Ctrl 或 Shift 可多选。")
        self.assign_group_btn.clicked.connect(self._choose_patient_group)
        group_row.addWidget(self.patient_view, 1)
        group_row.addWidget(self.new_group_btn)
        group_row.addWidget(self.assign_group_btn)
        tree_layout.addLayout(group_row)
        sort_row = QHBoxLayout()
        sort_row.setSpacing(5)
        sort_label = QLabel("排序")
        sort_label.setProperty("tone", "muted")
        self.patient_sort = QComboBox()
        sort_label.setBuddy(self.patient_sort)
        self.patient_sort.setAccessibleName("患者排序方式")
        self.patient_sort.setToolTip("初诊日期取当前数据目录中最早的有效 MRI 检查日期。没有日期的患者排在最后。")
        for label, order in (("默认顺序", groups.CATALOG_ORDER), ("初诊日期：从早到晚", groups.FIRST_MRI_ASC),
                             ("初诊日期：从晚到早", groups.FIRST_MRI_DESC)):
            self.patient_sort.addItem(label, order)
        self.patient_sort.currentIndexChanged.connect(self._change_patient_sort)
        sort_row.addWidget(sort_label)
        sort_row.addWidget(self.patient_sort, 1)
        tree_layout.addLayout(sort_row)
        self.ai_batch_button = QPushButton("加入 AI 队列…")
        self.ai_batch_button.setProperty("role", "accent")
        self.ai_batch_button.setToolTip("Ctrl 或 Shift 多选患者或检查。选择患者会加入其有原始矢状 T2 的检查；选择检查只加入该次。")
        self.ai_batch_button.clicked.connect(self._queue_selected_ai)
        self.ai_queue_label = QLabel("队列空闲")
        self.ai_queue_label.setToolTip("本地最多同时提交和跟踪 3 个任务；服务器可能仍在排队。")
        self.ai_queue_label.setProperty("tone", "muted")
        ai_row = QHBoxLayout()
        ai_row.addWidget(self.ai_batch_button, 1)
        ai_row.addWidget(self.ai_queue_label)
        tree_layout.addLayout(ai_row)
        self._sync_group_controls()
        search_row = QHBoxLayout()
        search_row.setContentsMargins(0, 0, 0, 0)
        search_row.setSpacing(5)
        self.search_edit = PrivacyLineEdit()
        self.search_edit.setClearButtonEnabled(True)
        self.search_edit.addAction(ui_icon("search", "#7a7262", 14), QLineEdit.LeadingPosition)
        self.search_edit.setPlaceholderText("姓名 / 拼音首字母 / 编号 / 日期")
        self.search_edit.setAccessibleName("查找患者或检查")
        self.search_edit.setToolTip("输入姓名、拼音首字母、编号、病案号或日期。回车打开第一项，旁边的箭头切换搜索结果。")
        self.search_prev_btn = QPushButton(ui_icon("chevron-up", size=16), "")
        self.search_next_btn = QPushButton(ui_icon("chevron-down", size=16), "")
        for button, label in ((self.search_prev_btn, "上一项搜索结果"), (self.search_next_btn, "下一项搜索结果")):
            button.setProperty("role", "searchArrow")
            button.setFixedWidth(34)
            button.setIconSize(QSize(16, 16))
            button.setAccessibleName(label)
            button.setToolTip(f"打开{label}。搜索到多次检查时可循环切换。")
            button.setEnabled(False)
        self._search_hits = []
        self.search_prev_btn.clicked.connect(lambda: self._step_search_hit(-1))
        self.search_next_btn.clicked.connect(lambda: self._step_search_hit(1))
        search_row.addWidget(self.search_edit, 1)
        search_row.addWidget(self.search_prev_btn)
        search_row.addWidget(self.search_next_btn)
        self.search_info = QLabel("")
        self.search_info.setProperty("tone", "muted")
        self.search_info.setWordWrap(True)
        self.search_info.hide()
        self._search_timer = QTimer(self)
        self._search_timer.setSingleShot(True)
        self._search_timer.setInterval(120)
        self._search_timer.timeout.connect(self._apply_patient_filter)
        self.search_edit.textChanged.connect(lambda _text: self._search_timer.start())
        self.search_edit.returnPressed.connect(self._open_first_match)
        tree_layout.addLayout(search_row)
        tree_layout.addWidget(self.search_info)
        tree_layout.addWidget(self.tree, 1)
        splitter.addWidget(tree_panel)

        self.review = QSplitter(Qt.Horizontal)
        self.review.setChildrenCollapsible(False)
        self.review.setHandleWidth(6)
        self._canvases = {}
        for role in (*PLANES, "other"):
            canvas = SliceCanvas(self.review)
            canvas.setObjectName(f"{role}_canvas")
            canvas.activated.connect(lambda role=role: self._set_active(role))
            canvas.slice_changed.connect(lambda k, role=role: self._on_slice_changed(role, k))
            self._canvases[role] = canvas
            self.review.addWidget(canvas)
        sagittal = self._canvases["sagittal"]
        self.canvas = sagittal
        sagittal.pixel_clicked.connect(self._locate_axial)
        # 双向定位：在轴位、冠状位窗格点选，其余窗格跳到覆盖该点的层。矢状位点选的行为不变。
        for role in ("axial", "coronal"):
            self._canvases[role].pixel_clicked.connect(
                lambda i, j, role=role: self._locate_from(role, i, j))
        sagittal.pixel_clicked.connect(self._locate_derived_from_sagittal)
        splitter.addWidget(self.review)

        self.sidebar = QTabWidget()
        self.sidebar.setObjectName("mainSidebar")
        self.sidebar.setDocumentMode(True)
        self.measurement_panel = MeasurementPanel(
            self.sidebar, store=measurement_store, rater=measurement_rater, data_root=self._root,
        )
        measurement_scroll = QScrollArea(self.sidebar)
        measurement_scroll.setWidgetResizable(True)
        measurement_scroll.setFrameShape(QScrollArea.NoFrame)
        measurement_scroll.setWidget(self.measurement_panel)
        self.sidebar.addTab(measurement_scroll, "勾画与测量")
        self.sidebar.setCornerWidget(self.measurement_panel.save_path_button)
        self.measurement_panel.mask_changed.connect(sagittal.set_mask)
        self.measurement_panel.tool_changed.connect(sagittal.set_edit_tool)
        self.measurement_panel.brush_diameter_changed.connect(sagittal.set_brush_diameter)
        self.measurement_panel.restore_slice_requested.connect(sagittal.goto_slice)
        self.measurement_panel.cancel_preview_requested.connect(sagittal.cancel_stroke)
        sagittal.stroke_preview.connect(self.measurement_panel.preview_slice)
        sagittal.stroke_committed.connect(self.measurement_panel.apply_slice)
        sagittal.stroke_committed.connect(lambda *_: self._acknowledge_current_ai_unread())
        self.measurement_panel.ai_load_button.clicked.connect(self._acknowledge_current_ai_unread)
        self.measurement_panel.ai_delete_button.clicked.connect(self._acknowledge_current_ai_unread)
        self._undo_shortcut = QShortcut(QKeySequence.Undo, self)
        self._undo_shortcut.activated.connect(self._undo_annotation)
        self._redo_measure_shortcuts = [QShortcut(QKeySequence(keys), self) for keys in ("Ctrl+Y", "Ctrl+Shift+Z")]
        for shortcut in self._redo_measure_shortcuts:
            shortcut.activated.connect(self._redo_measure)
        self._results_window = None
        self._ref_roi = {}
        self._histogram_shortcut = QShortcut(QKeySequence("Ctrl+H"), self)
        self._histogram_shortcut.activated.connect(self._show_histogram)
        self._measure_shortcut = QShortcut(QKeySequence("Ctrl+M"), self)
        self._measure_shortcut.activated.connect(self._measure_to_results)
        self._find_shortcut = QShortcut(QKeySequence.Find, self)
        self._find_shortcut.activated.connect(self._focus_search)
        self.measurement_panel.histogram_requested.connect(self._show_histogram)
        self.measurement_panel.roi_mode_requested.connect(self.roi_button.setChecked)
        self.measurement_panel.roi_undo_requested.connect(self._undo_annotation)
        self.measurement_panel.tool_changed.connect(lambda _tool: self.roi_button.setChecked(False))
        # 选择描边、画笔或擦除时退出测量模式，保证勾画工具能正常取点。
        self.measurement_panel.tool_changed.connect(
            lambda tool: self._set_measure_tool(None) if tool != "browse" else None)
        self.measurement_panel.tools["browse"].clicked.connect(lambda: self._set_measure_tool(None))
        self.measurement_panel.ai_overlay_changed.connect(self._on_ai_overlay_changed)
        self.measurement_panel.ai_overlay_toggled.connect(self._on_ai_overlay_toggled)
        self.measurement_panel.ai_job_started.connect(self._on_ai_job_started)
        self.measurement_panel.ai_job_ended.connect(self._on_ai_job_ended)
        self.measurement_panel.ai_job_phase_changed.connect(self._on_ai_job_phase_changed)
        self.measurement_panel.ai_batch_changed.connect(self._sync_ai_queue_count)
        self.measurement_panel.ai_idle.connect(self._on_ai_idle)
        for canvas in self._canvases.values():
            canvas.roi_changed.connect(self._sync_undo_state)
            canvas.measurement_changed.connect(self._sync_undo_state)

        metadata = QWidget()
        metadata.setObjectName("metadataPanel")
        right_layout = QVBoxLayout(metadata)
        right_layout.setContentsMargins(9, 10, 9, 9)
        self.meta_table = QTableWidget(0, 2)
        self.meta_table.setObjectName("metadataTable")
        self.meta_table.setAlternatingRowColors(True)
        self.meta_table.setShowGrid(False)
        self.meta_table.setHorizontalHeaderLabels(["字段", "值"])
        self.meta_table.horizontalHeader().setSectionResizeMode(1, QHeaderView.Stretch)
        self.meta_table.setColumnWidth(0, 116)
        self.meta_table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.meta_table.setWordWrap(True)
        right_layout.addWidget(self.meta_table)
        self.sidebar.addTab(metadata, "元数据")
        right_panel = QWidget()
        right_panel.setObjectName("reviewSidebarPanel")
        right_panel_layout = QVBoxLayout(right_panel)
        right_panel_layout.setContentsMargins(0, 0, 0, 0)
        right_panel_layout.setSpacing(8)
        right_panel_layout.addWidget(self._build_measure_tools())
        right_panel_layout.addWidget(self.sidebar, 1)
        splitter.addWidget(right_panel)
        splitter.setStretchFactor(0, 0)
        splitter.setStretchFactor(1, 1)
        splitter.setStretchFactor(2, 0)
        splitter.setSizes([315, 865, 320])
        self.setCentralWidget(splitter)
        self.statusBar().showMessage("就绪")
        self.privacy_notice = QLabel("匿名显示 · 分享前请检查影像内文字")
        self.privacy_notice.setToolTip(NOTICE)
        self.privacy_notice.hide()
        self.statusBar().addPermanentWidget(self.privacy_notice)
        self.screenshot_button = QPushButton("截图…")
        self.screenshot_button.setProperty("role", "quiet")
        self.screenshot_button.setToolTip("保存当前窗格或整个阅片窗口的 PNG 截图。默认匿名显示。")
        self.screenshot_button.clicked.connect(self._save_screenshot)
        self.statusBar().addPermanentWidget(self.screenshot_button)
        log_button = QPushButton(ui_icon("log", "#617188", 14), "日志")
        log_button.setProperty("role", "quiet")
        log_button.setToolTip("打开运行日志文件夹。日志不含患者姓名、编号和影像路径。")
        log_button.clicked.connect(self._open_log_folder)
        self.statusBar().addPermanentWidget(log_button)
        self._set_active("sagittal")
        self._update_layout()

    def _start_thread(self, worker):
        self._threads.add(worker)
        worker.finished.connect(self._thread_finished)
        worker.start()

    @Slot()
    def _thread_finished(self):
        worker = self.sender()
        self._threads.discard(worker)
        if self._catalog_worker is worker:
            self._catalog_worker = None
            if self._pending_import_root is not None and not self._closing:
                QTimer.singleShot(0, self._continue_exam_import)
        if self._derive_worker is worker:
            self._derive_worker = None
            if not self._closing and self._derive_pending and self._derived_source is not None:
                self._launch_derive_worker()
        worker.deleteLater()
        if self._closing and not self._threads:
            QTimer.singleShot(0, self.close)

    def _next_request(self):
        self._request_counter += 1
        return self._request_counter

    def _request_leave(self):
        self._canvases["sagittal"].finish_stroke()
        return self.measurement_panel.request_leave()

    def closeEvent(self, event):
        if not self._closing and not self._request_leave():
            event.ignore()
            return
        self._closing = True
        if self._derived_window is not None:
            self._derived_window.close()
        self._ai_marker_timer.stop()
        if self._ai_done_box is not None:
            self._ai_done_box.close()
        if getattr(self, "_corner_toast", None) is not None:
            self._corner_toast.close()
        if getattr(self, "_remote_server", None) is not None:
            self._remote_server.stop()
        ai_idle = self.measurement_panel.stop_background_workers()
        if self._threads or not ai_idle:
            for worker in self._threads:
                worker.requestInterruption()
            self.setEnabled(False)
            if not ai_idle:
                self.statusBar().showMessage("正在结束本地 AI 等待；还未提交的任务已取消。")
            event.ignore()
            return
        event.accept()

    @Slot()
    def _on_ai_idle(self):
        if self._closing and not self._threads:
            QTimer.singleShot(0, self.close)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if getattr(self, "_corner_toast", None) is not None:
            self._corner_toast.reposition()

    def _browse_root(self):
        path = QFileDialog.getExistingDirectory(self, "选择数据根目录", self.root_edit.text())
        if path:
            self._start_catalog(path)

    def _begin_exam_import(self):
        if self._closing or self._pending_import_root is not None:
            return
        data_root = self.root_edit.text().strip() or self._root
        target_root = Path(data_root).resolve() if data_root else None
        if target_root is None or not target_root.is_dir():
            self._import_single_exam()
            return
        if self._catalog is not None and target_root == Path(self._root).resolve():
            from spine_reader.exam_import import catalog_matches_exam_folders

            if catalog_matches_exam_folders(target_root, self._catalog):
                self._import_single_exam()
                return

        self._pending_import_root = target_root
        if self._catalog_worker is None:
            self._start_catalog(data_root)
            if self._catalog_worker is None:
                self._pending_import_root = None

    def _continue_exam_import(self):
        target_root = self._pending_import_root
        self._pending_import_root = None
        data_root = self.root_edit.text().strip() or self._root
        if target_root is not None and target_root == Path(data_root).resolve():
            self._begin_exam_import()

    def _import_single_exam(self, source_dir: str = ""):
        data_root = self.root_edit.text().strip() or self._root
        if not data_root:
            QMessageBox.warning(self, "未设置数据根目录", "请先选择或填写上方的「数据根目录」。")
            return None
        chosen = source_dir or QFileDialog.getExistingDirectory(
            self, "选择要加入或规范重命名的单个 DICOM 检查文件夹", str(Path(data_root).parent)
        )
        if not chosen:
            return None
        if not self._request_leave():
            return None

        from app.exam_import_dialog import ExamImportDialog
        from spine_reader.exam_import import inspect_exam_folder, refresh_catalog_for_single_exam

        same_root = Path(data_root).resolve() == Path(self._root).resolve()
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            inspection = inspect_exam_folder(
                chosen, data_root=data_root, catalog_data=self._catalog if same_root else None,
            )
        except Exception as exc:  # noqa: BLE001
            QApplication.restoreOverrideCursor()
            QMessageBox.warning(self, "无法识别 DICOM 检查", str(exc))
            return None
        QApplication.restoreOverrideCursor()

        dialog = ExamImportDialog(inspection, data_root, self)
        if dialog.exec() != ExamImportDialog.Accepted or dialog.import_result is None:
            return None

        result = dialog.import_result
        if not same_root or self._catalog is None:
            self._start_catalog(data_root, force=True, import_result=result)
            return result

        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            updated_catalog = refresh_catalog_for_single_exam(
                data_root,
                self._catalog,
                target_dir=result["target_dir"],
                old_dir=result.get("old_dir") or "",
            )
        except Exception as exc:  # noqa: BLE001
            log.error("增量更新目录索引失败，回退全量索引：%s", type(exc).__name__)
            self._start_catalog(data_root, force=True, import_result=result)
            return result
        finally:
            QApplication.restoreOverrideCursor()

        self._root = data_root
        self.measurement_panel.data_root = data_root
        self.root_edit.setText(data_root)
        self._reset_exam()
        # 增量索引可能把这次导入关联的复查合并到另一条检查记录。
        self._exam_cache.clear()
        self._render_catalog(updated_catalog)
        self._finish_exam_import(result)
        return result

    def _finish_exam_import(self, result: dict):
        message = f"已完成{result['action_label']}：{result['target_folder']}"
        if not self._focus_imported_exam(result):
            message += " · 目录中未找到对应检查"
        self.statusBar().showMessage(message, 8000)
        log.info("单检查导入完成（方式=%s）", result["mode"])

    def _focus_imported_exam(self, result: dict) -> bool:
        target_uid = result.get("study_uid") or ""
        target_folder = result["target_folder"]
        target_dir = Path(result["target_dir"])
        target = None
        best_rank = (False, False)
        for patient_item in self._patients_in_tree_order():
            for index in range(patient_item.childCount()):
                exam_item = patient_item.child(index)
                exam = exam_item.data(0, ROLE_DATA) or {}
                directories = [Path(exam[key]) for key in ("exam_dir", "supplement_exam_dir") if exam.get(key)]
                matches_target = any(directory == target_dir or target_dir in directory.parents
                                     for directory in directories)
                matches_target = matches_target or target_folder in (
                    exam.get("exam_folder"), exam.get("supplement_exam_folder"),
                )
                matches_uid = bool(target_uid) and target_uid in (exam.get("study_uid"), exam.get("supplement_study_uid"))
                rank = (matches_target, matches_uid)
                if rank > best_rank:
                    target = exam_item
                    best_rank = rank
        if target is None:
            return False
        if target.isHidden():
            self.search_edit.clear()
            self._search_timer.stop()
            self._apply_patient_filter()
        self._expand_patient_path(target)
        target.setExpanded(True)
        self.tree.setCurrentItem(target, 0, QItemSelectionModel.ClearAndSelect)
        self.tree.scrollToItem(target)
        return True

    def _start_catalog(self, root: str, force: bool = False, *, import_result=None):
        if not root or not Path(root).is_dir():
            QMessageBox.warning(self, "路径无效", f"目录不存在：{root}")
            return
        if import_result is None and not self._request_leave():
            self.root_edit.setText(self._root)
            return
        if self._catalog_worker is not None:
            self._catalog_worker.requestInterruption()
        self._pending_import_result = import_result
        self._root = root
        self.measurement_panel.data_root = root
        self._groups = groups.PatientGroups(root)
        self._patient_items.clear()
        self._folder_items.clear()
        self._patient_anchors.clear()
        self.root_edit.setText(root)
        self._catalog = None
        self._exam_cache.clear()
        self._selected_item = None
        self._reset_exam()
        self._search_timer.stop()
        self._search_hits.clear()
        self.search_prev_btn.setEnabled(False)
        self.search_next_btn.setEnabled(False)
        self.search_info.hide()
        with QSignalBlocker(self.tree):
            self.tree.clear()
        self._sync_group_controls()
        self._apply_anonymize()
        self.statusBar().showMessage("正在构建目录索引…")
        log.info("开始建立目录索引（强制重建=%s）", force)
        self._catalog_worker = CatalogWorker(root, force=force, parent=self)
        self._catalog_worker.progress.connect(self._on_catalog_progress)
        self._catalog_worker.finished_ok.connect(self._on_catalog_done)
        self._catalog_worker.failed.connect(self._on_catalog_failed)
        self._start_thread(self._catalog_worker)

    @Slot(int, int, str)
    def _on_catalog_progress(self, i, n, name):
        if self.sender() is self._catalog_worker and not self._closing:
            self.statusBar().showMessage(f"索引 {i}/{n}：{name}")

    @Slot(dict)
    def _on_catalog_done(self, catalog):
        if self._closing or (self.sender() is not None and self.sender() is not self._catalog_worker):
            return
        self._render_catalog(catalog)
        result = self._pending_import_result
        self._pending_import_result = None
        if result is not None:
            self._finish_exam_import(result)

    def _render_catalog(self, catalog):
        self._catalog = catalog
        self._selected_item = None
        self._patient_items.clear()
        self._folder_items.clear()
        self._patient_anchors.clear()
        with QSignalBlocker(self.tree):
            self.tree.clear()
            for patient in catalog.get("patients", []):
                label = self._patient_label(patient)
                patient_item = QTreeWidgetItem([
                    label, "", str(patient.get("exam_count", "")), ""
                ])
                bold = QFont()
                bold.setBold(True)
                patient_item.setFont(0, bold)
                patient_item.setData(0, ROLE_KIND, "patient")
                patient_item.setData(0, ROLE_DATA, patient)
                patient_item.setData(0, ROLE_SEARCH, self._patient_search_text(patient))
                count = patient.get("reader_mri_count")
                first_date = patient.get("reader_first_mri_date")
                if count is None or first_date is None:
                    count, first_date = groups.mri_exam_summary(patient)
                patient_item.setData(0, ROLE_MRI_COUNT, count)
                patient_item.setData(0, ROLE_FIRST_MRI_DATE, first_date)
                patient_item.setToolTip(0, self._patient_tooltip(patient_item))
                for exam in patient.get("exams", []):
                    exam_item = QTreeWidgetItem([
                        exam.get("study_date_display", ""), "", str(exam.get("series_count", "")), ""
                    ])
                    exam_item.setData(0, ROLE_KIND, "exam")
                    exam_item.setData(0, ROLE_DATA, exam)
                    exam_item.setData(0, ROLE_SEARCH, self._exam_search_text(exam))
                    self._fill_exam_children(exam_item, exam)
                    patient_item.addChild(exam_item)
                self._patient_items.append(patient_item)
                self._patient_anchors[id(patient_item)] = groups.patient_anchors(patient)
        key_counts = Counter(key for keys in self._patient_anchors.values() for key in keys)
        self._patient_anchors = {item: {key for key in keys if key_counts[key] == 1}
                                 for item, keys in self._patient_anchors.items()}
        self._render_patient_view()
        self._sync_ai_markers()          # 目录项是新建的，正在进行的 AI 标记要补回去
        n_pat = catalog.get("patient_count", 0)
        n_exam = sum(len(p.get("exams", [])) for p in catalog.get("patients", []))
        if hasattr(self, "catalog_count_label"):
            self.catalog_count_label.setText(f"{n_pat} 例 · {n_exam} 检")
        status = f"索引完成 · {n_pat} 位患者 / {n_exam} 次检查"
        if self._groups.error:
            status += " · 自定义分组无法读取"
        self.statusBar().showMessage(status)
        log.info("目录索引完成：%d 位患者 / %d 次检查", n_pat, n_exam)

    @Slot(str)
    def _on_catalog_failed(self, message: str):
        if self._closing or self.sender() is not self._catalog_worker:
            return
        if self._pending_import_root == Path(self._root).resolve():
            self._pending_import_root = None
        title = "索引失败"
        if self._pending_import_result is not None:
            self._pending_import_result = None
            title = "检查已导入，目录索引失败"
        self.statusBar().showMessage(title)
        log.error("目录索引失败：%s", message)
        QMessageBox.critical(self, title, message)

    def _patient_for_item(self, item):
        while item is not None and item.data(0, ROLE_KIND) != "patient":
            item = item.parent()
        return item

    def _selected_patients(self):
        selected = {}
        for item in self.tree.selectedItems():
            patient = self._patient_for_item(item)
            if patient is not None and self._patient_anchors.get(id(patient)):
                selected[id(patient)] = patient
        return list(selected.values())

    def _sync_group_controls(self):
        ready = self._catalog is not None
        writable = ready and not self._groups.error
        self.patient_view.setEnabled(ready)
        self.patient_sort.setEnabled(ready)
        self.new_group_btn.setToolTip(
            "无法读取本机分组文件。现有文件已保留。" if self._groups.error
            else "建立一个患者分组，例如「待复核」。分组不会移动影像。"
        )
        self.new_group_btn.setEnabled(writable)
        self.assign_group_btn.setEnabled(writable and bool(self._selected_patients()))
        self.ai_batch_button.setEnabled(ready and any(
            item.data(0, ROLE_KIND) in ("patient", "exam", "series") for item in self.tree.selectedItems()))

    def _selected_ai_sources(self):
        selected = set()
        for item in self.tree.selectedItems():
            while item is not None and item.data(0, ROLE_KIND) not in ("patient", "exam"):
                item = item.parent()
            if item is not None and not item.isHidden():
                selected.add(id(item))
        candidates, seen = [], set()
        missing = duplicates = 0
        for patient_item in self._patients_in_tree_order():
            if patient_item.isHidden():
                continue
            patient = patient_item.data(0, ROLE_DATA)
            for index in range(patient_item.childCount()):
                exam_item = patient_item.child(index)
                if id(patient_item) not in selected and id(exam_item) not in selected:
                    continue
                exam = exam_item.data(0, ROLE_DATA)
                discovered = self._exam_cache.get(exam.get("exam_dir"))
                if discovered and discovered.get("study_uid") == exam.get("study_uid"):
                    series = discovered.get("sagittal") or {}
                else:
                    series = exam.get("sagittal") or {}
                uid, directory = series.get("series_uid"), series.get("series_dir")
                study_uid = exam.get("study_uid")
                if not (study_uid and uid and directory) or series.get("is_supplement"):
                    missing += 1
                    continue
                source = {"patient": patient, "exam": exam, "study_uid": study_uid,
                          "series_uid": uid, "series_dir": directory}
                key = (study_uid, uid)
                if key in seen or self.measurement_panel.has_ai_job(source):
                    duplicates += 1
                    continue
                seen.add(key)
                candidates.append(source)
        return candidates, missing, duplicates

    def _queue_selected_ai(self):
        if self._search_timer.isActive():
            self._search_timer.stop()
            self._apply_patient_filter()
        sources, missing, duplicates = self._selected_ai_sources()
        if not sources:
            QMessageBox.information(self, "没有可加入的 AI 测量",
                                    f"没有新的可加入检查。\n无合格原始矢状 T2：{missing}；已排队或重复：{duplicates}。")
            return
        from spine_reader.spinodyne import SpinodyneClient
        try:
            client = SpinodyneClient()
            parsed = urlsplit(client.base_url)
            if parsed.scheme not in ("http", "https") or not parsed.hostname or parsed.username or parsed.password:
                raise ValueError("无效的服务地址")
            host = f"[{parsed.hostname}]" if ":" in parsed.hostname else parsed.hostname
            destination = f"{host}:{parsed.port}" if parsed.port else host
        except (TypeError, ValueError):
            QMessageBox.warning(self, "AI 服务地址无效", "请先在「AI 设置」检查服务地址。")
            return
        if confirm_ai_batch(self, sources, missing, duplicates, destination=destination) and not self._closing:
            added = self.measurement_panel.enqueue_ai_batch(sources, client=client)
            self.statusBar().showMessage(f"已加入 AI 队列：{added} 次检查。", 6000)

    @Slot()
    def _sync_ai_queue_count(self):
        running, waiting = self.measurement_panel.ai_queue_counts()
        limit = self.measurement_panel.AI_MAX_ACTIVE
        self.ai_queue_label.setText(f"本地 {running}/{limit} · 等待 {waiting}" if running or waiting else "队列空闲")
        self._sync_ai_markers()

    def _custom_folder(self, item, by_anchor):
        matches = {by_anchor[key] for key in self._patient_anchors[id(item)] if key in by_anchor}
        return next(iter(matches)) if len(matches) == 1 else groups.UNGROUPED

    def _sorted_patient_items(self):
        order = self._groups.sort_order
        if order == groups.CATALOG_ORDER:
            return self._patient_items
        direction = -1 if order == groups.FIRST_MRI_DESC else 1

        def date_key(item):
            first_date = item.data(0, ROLE_FIRST_MRI_DATE)
            return (False, direction * int(first_date.replace("-", ""))) if first_date else (True, 0)

        return sorted(self._patient_items, key=date_key)

    def _render_patient_view(self):
        view = self._groups.view
        current = self.tree.currentItem()
        if current is not None and current.data(0, ROLE_KIND) == "folder":
            current = None
        selected = [item for item in self.tree.selectedItems() if item.data(0, ROLE_KIND) != "folder"]
        expanded = {id(item) for item in self._patient_items if item.isExpanded()}
        collapsed_folders = {name for name, item in self._folder_items.items() if not item.isExpanded()}
        with QSignalBlocker(self.tree), QSignalBlocker(self.patient_view), QSignalBlocker(self.patient_sort):
            self.patient_view.setCurrentIndex(self.patient_view.findData(view))
            self.patient_sort.setCurrentIndex(self.patient_sort.findData(self._groups.sort_order))
            self.tree.setUpdatesEnabled(False)
            try:
                for folder in self._folder_items.values():
                    folder.takeChildren()
                self.tree.invisibleRootItem().takeChildren()
                self.tree.clear()
                self._folder_items.clear()
                by_anchor = {}
                if view == groups.MRI:
                    names = groups.MRI_FOLDERS
                elif view == groups.CUSTOM:
                    names = (*self._groups.groups, groups.UNGROUPED)
                    for name, anchors in self._groups.groups.items():
                        for anchor in anchors:
                            by_anchor[anchor] = name if anchor not in by_anchor else groups.UNGROUPED
                else:
                    names = ()
                folder_icon = ui_icon("folder")
                for name in names:
                    folder = QTreeWidgetItem([name])
                    folder.setData(0, ROLE_KIND, "folder")
                    folder.setData(0, ROLE_FOLDER, name)
                    folder.setIcon(0, folder_icon)
                    self.tree.addTopLevelItem(folder)
                    self._folder_items[name] = folder
                for item in self._sorted_patient_items():
                    if view == groups.MRI:
                        count = item.data(0, ROLE_MRI_COUNT)
                        name = groups.MRI_FOLDERS[0 if count == 1 else 1 if count >= 2 else 2]
                        self._folder_items[name].addChild(item)
                    elif view == groups.CUSTOM:
                        self._folder_items[self._custom_folder(item, by_anchor)].addChild(item)
                    else:
                        self.tree.addTopLevelItem(item)
                    item.setExpanded(id(item) in expanded)
                for name, folder in self._folder_items.items():
                    folder.setExpanded(name not in collapsed_folders)
                self.tree.setCurrentItem(current, 0, QItemSelectionModel.NoUpdate)
                if current is not None:
                    self._expand_patient_path(current)
                for item in selected:
                    item.setSelected(True)
            finally:
                self.tree.setUpdatesEnabled(True)
        self._apply_patient_filter()
        if current is not None and not current.isHidden() and not self.search_edit.text().strip():
            self.tree.scrollToItem(current)
        self._sync_group_controls()
        self._apply_anonymize()

    def _save_patient_groups(self, view, folders, *, sort_order=None):
        try:
            self._groups.save(view, folders, sort_order=sort_order)
        except (OSError, ValueError) as exc:
            action = "排序设置" if sort_order is not None else "患者分组"
            QMessageBox.warning(self, f"{action}未保存", f"无法保存{action}：\n{exc}")
            return False
        self._render_patient_view()
        return True

    def _change_patient_view(self):
        view = self.patient_view.currentData()
        if self._catalog is None or view == self._groups.view:
            return
        if self._groups.error:
            self._groups.view = view
            self._render_patient_view()
        elif not self._save_patient_groups(view, self._groups.groups):
            with QSignalBlocker(self.patient_view):
                self.patient_view.setCurrentIndex(self.patient_view.findData(self._groups.view))

    def _change_patient_sort(self):
        order = self.patient_sort.currentData()
        if self._catalog is None or order == self._groups.sort_order:
            return
        if self._groups.error:
            self._groups.sort_order = order
            self._render_patient_view()
        elif not self._save_patient_groups(self._groups.view, self._groups.groups, sort_order=order):
            with QSignalBlocker(self.patient_sort):
                self.patient_sort.setCurrentIndex(self.patient_sort.findData(self._groups.sort_order))

    def _ask_group_name(self, old=""):
        title = "重命名分组" if old else "新建患者分组"
        name, accepted = QInputDialog.getText(self, title, "分组名称：", text=old)
        name = " ".join(name.split())
        if not accepted or (old and name == old):
            return ""
        existing = {item.casefold() for item in self._groups.groups if item != old}
        if not 1 <= len(name) <= 40 or name == groups.UNGROUPED or name.casefold() in existing:
            QMessageBox.information(self, title, "请输入 1–40 个字符的名称，不能与现有分组重名，也不能使用「未分组」。")
            return ""
        return name

    def _new_patient_group(self, patients=()):
        name = self._ask_group_name()
        if not name:
            return
        folders = {**self._groups.groups, name: set()}
        if patients:
            self._assign_patients(patients, name, folders)
        else:
            self._save_patient_groups(groups.CUSTOM, folders)

    def _choose_patient_group(self):
        patients = self._selected_patients()
        if not patients:
            return
        names = [*self._groups.groups, groups.UNGROUPED]
        if not self._groups.groups:
            self._new_patient_group(patients)
            return
        name, accepted = QInputDialog.getItem(self, "患者归组", f"把选中的 {len(patients)} 位患者放入：", names, editable=False)
        if accepted:
            self._assign_patients(patients, name)

    def _assign_patients(self, patients, name, folders=None):
        if not patients:
            return
        source = self._groups.groups if folders is None else folders
        anchors = set().union(*(self._patient_anchors[id(item)] for item in patients))
        updated = {group: keys - anchors for group, keys in source.items()}
        if name != groups.UNGROUPED:
            updated[name].update(anchors)
        if self._save_patient_groups(groups.CUSTOM, updated):
            self.statusBar().showMessage(f"已将 {len(patients)} 位患者归入「{name}」", 4000)

    def _patient_context_menu(self, position):
        if not self.new_group_btn.isEnabled():
            return
        item = self.tree.itemAt(position)
        custom = self._groups.view == groups.CUSTOM
        if custom and item is not None and item.data(0, ROLE_KIND) == "folder":
            old = item.data(0, ROLE_FOLDER)
            if old == groups.UNGROUPED:
                return
            menu = QMenu(self.tree)
            menu.addAction("重命名分组…", lambda: self._rename_patient_group(old))
            menu.addAction("删除分组…", lambda: self._delete_patient_group(old))
            menu.exec(self.tree.viewport().mapToGlobal(position))
            menu.deleteLater()
            return
        patient = self._patient_for_item(item)
        if patient is None:
            return
        patients = self._selected_patients() if item.isSelected() else [patient]
        if not patients or any(not self._patient_anchors.get(id(entry)) for entry in patients):
            return
        menu = QMenu(self.tree)
        targets = menu.addMenu(f"归组（{len(patients)} 位患者）")
        for name in (*self._groups.groups, groups.UNGROUPED):
            action = targets.addAction(name)
            action.triggered.connect(lambda _checked=False, name=name: self._assign_patients(patients, name))
        menu.addAction("新建组并归入…", lambda: self._new_patient_group(patients))
        menu.exec(self.tree.viewport().mapToGlobal(position))
        menu.deleteLater()

    def _rename_patient_group(self, old):
        name = self._ask_group_name(old)
        if name:
            updated = {name if group == old else group: keys for group, keys in self._groups.groups.items()}
            self._save_patient_groups(groups.CUSTOM, updated)

    def _delete_patient_group(self, name):
        if QMessageBox.question(
            self, "删除分组", f"删除「{name}」？其中的患者会回到「未分组」，原始影像和测量记录会保留。",
            QMessageBox.Yes | QMessageBox.No, QMessageBox.No,
        ) == QMessageBox.Yes:
            self._save_patient_groups(groups.CUSTOM, {group: keys for group, keys in self._groups.groups.items() if group != name})

    def _series_item(self, header, title=None):
        plane = header.get("plane", "")
        display = header.get("series_description", "") or "(无描述)"
        if header.get("is_contrast") and not any(tag in display.lower() for tag in ("+c", "c+", "增强", "gd")):
            display = f"{display} [增强+C]"
        if header.get("is_supplement") and not title:
            supp_date = str(header.get("supplement_study_date") or "")
            if len(supp_date) >= 8:
                supp_date = f"{supp_date[4:6]}-{supp_date[6:8]}"
            display = f"{display} ({supp_date}补充增强)" if supp_date else f"{display} (补充增强)"
        if title:
            display = f"{title} · {display}"
        score = (f"矢{header.get('sagittal_t2_score', '')}/"
                 f"轴{header.get('axial_t2_score', '')}")
        item = QTreeWidgetItem([display, PLANE_LABELS.get(plane, plane),
                                str(header.get("n_files", "")), score])
        item.setData(0, ROLE_DISPLAY, display)
        if self._anonymized:
            display = f"{PLANE_LABELS.get(plane, '影像')}序列"
            item.setText(0, display)
        item.setToolTip(0, display)
        item.setData(0, ROLE_SERIES_DIR, header.get("series_dir", ""))
        item.setData(0, ROLE_KIND, "series")
        return item

    def _fill_exam_children(self, exam_item, selections):
        added_dirs = set()
        for role in PLANES:
            row = selections.get(role)
            if row:
                if role == "coronal":
                    label = "★冠状位"
                elif row.get("is_contrast"):
                    label = f"★增强{PLANE_LABELS[role]} +C"
                elif row.get("is_t1"):
                    label = f"★{PLANE_LABELS[role]} T1"
                else:
                    label = f"★{PLANE_LABELS[role]} T2"
                exam_item.addChild(self._series_item(row, label))
                if row.get("series_dir"):
                    added_dirs.add(str(row["series_dir"]))
        extra_roles = (
            ("sagittal_t2_fs", "★矢状位 T2压脂"),
            ("sagittal_t1", "★矢状位 T1"),
            ("sagittal_t1_fs", "★矢状位 T1压脂"),
            ("ce_sagittal", "★增强矢状位 T1+C"),
            ("ce_axial", "★增强轴位 T1+C"),
            ("ce_coronal", "★增强冠状位 T1+C"),
        )
        for key, base_label in extra_roles:
            row = selections.get(key)
            sdir = str(row.get("series_dir") or "") if row else ""
            if row and sdir and sdir not in added_dirs:
                label = base_label
                if row.get("is_supplement"):
                    supp_date = str(row.get("supplement_study_date") or "")
                    if len(supp_date) >= 8:
                        supp_date = f"{supp_date[4:6]}-{supp_date[6:8]}"
                    label = f"{base_label} ({supp_date}补充)" if supp_date else f"{base_label} (补充)"
                exam_item.addChild(self._series_item(row, label))
                added_dirs.add(sdir)
        lazy = QTreeWidgetItem(["全部序列", "", "", ""])
        lazy.setData(0, ROLE_KIND, "all")
        lazy.setChildIndicatorPolicy(QTreeWidgetItem.ShowIndicator)
        exam_item.addChild(lazy)

    def _populate_exam_series(self, discovered):
        # Refresh the defaults which were displayed from the cached catalog.
        item = self._exam_item
        expanded = item.childCount() and item.child(item.childCount() - 1).isExpanded()
        child_path = self._selected_item.data(0, ROLE_SERIES_DIR) if self._selected_item else None
        selected = item
        with QSignalBlocker(self.tree):
            item.takeChildren()
            self._fill_exam_children(item, discovered)
            lazy = item.child(item.childCount() - 1)
            for header in discovered["series"]:
                lazy.addChild(self._series_item(header))
            lazy.setText(0, f"全部序列（{lazy.childCount()}）")
            lazy.setChildIndicatorPolicy(QTreeWidgetItem.DontShowIndicatorWhenChildless)
            lazy.setExpanded(expanded)
            if child_path:
                for parent in (item, lazy):
                    for index in range(parent.childCount()):
                        child = parent.child(index)
                        if child.data(0, ROLE_SERIES_DIR) == child_path:
                            selected = child
                            break
                    if selected is not item:
                        break
            self.tree.setCurrentItem(selected, 0, QItemSelectionModel.Select | QItemSelectionModel.Rows)
            self._selected_item = selected

    def _on_exam_expanded(self, item):
        if item.data(0, ROLE_KIND) == "all" and item.childCount() == 0:
            self.tree.setCurrentItem(item.parent(), 0, QItemSelectionModel.ClearAndSelect)

    def _restore_selection(self):
        with QSignalBlocker(self.tree):
            self.tree.setCurrentItem(self._selected_item, 0, QItemSelectionModel.ClearAndSelect)

    def eventFilter(self, watched, event):
        if hasattr(self, "tree") and watched is self.tree.viewport():
            if event.type() == QEvent.MouseButtonPress:
                self._tree_multi_selecting = bool(
                    event.modifiers() & (Qt.ControlModifier | Qt.ShiftModifier)
                )
                if not self._tree_multi_selecting:
                    clicked = self.tree.itemAt(event.position().toPoint())
                    target = clicked
                    while target is not None and target.data(0, ROLE_KIND) not in ("exam", "patient"):
                        target = target.parent()
                    if target is not None and (
                        target is self._exam_item
                        or (self._exam_item is not None and target is self._exam_item.parent())
                    ):
                        self._acknowledge_current_ai_unread()
            elif event.type() == QEvent.MouseButtonRelease:
                self._tree_multi_selecting = False
        return super().eventFilter(watched, event)

    def _on_series_selected(self):
        node = self.tree.currentItem()
        if self._closing or node is None:
            return
        if self._tree_multi_selecting:
            return
        item = node
        while item is not None and item.data(0, ROLE_KIND) != "exam":
            item = item.parent()
        if item is None:
            return
        exam = item.data(0, ROLE_DATA)
        selected_path = node.data(0, ROLE_SERIES_DIR) or ""
        if item is not self._exam_item:
            if not self._request_leave():
                self._restore_selection()
                return
            self._selected_item = node
            self._open_exam(item, exam, selected_path)
        elif self._ready:
            self._select_in_exam(node, selected_path)
        else:
            self._selected_item = node
            self._requested_series = selected_path

    def _reset_exam(self):
        self._exam_request = self._next_request()
        self._load_requests.clear()
        for worker in self._threads:
            if isinstance(worker, (ExamWorker, LoadWorker)):
                worker.requestInterruption()
        self._exam = self._patient = self._exam_item = None
        self._discovered = {}
        self._planned.clear()
        self._headers.clear()
        self._volumes.clear()
        self._alternate_sag = False
        self._alternate_ax = False
        self._ready = False
        self._ai_reveal = None            # 换检查后不再等待「查看」触发的 AI 标注显示
        self._layout_mode = "horizontal"
        for canvas in self._canvases.values():
            canvas.set_volume(None)
        self.measurement_panel.set_context(None, None, None)
        self._set_active("sagittal")
        self._update_layout()
        self._sync_phase_buttons()

    def _open_exam(self, item, exam, path):
        self._reset_exam()
        self._exam_item = item
        self._patient = item.parent().data(0, ROLE_DATA)
        self._exam = exam
        self._requested_series = path
        unread_series = self._clear_unread_ai_for_exam(exam)
        if unread_series and not path:
            self._ai_reveal = unread_series
        for role in PLANES:
            self._canvases[role].set_placeholder(f"正在加载{PLANE_LABELS[role]}…")
        self._update_layout()
        self.statusBar().showMessage("正在读取本检查的原始序列…")
        cached = self._exam_cache.get(exam["exam_dir"])
        log.info("打开检查（已有缓存=%s）", cached is not None)
        if cached is not None:
            self._on_exam_discovered(self._exam_request, cached)
        else:
            worker = ExamWorker(exam, self._exam_request, self)
            worker.finished_ok.connect(self._on_exam_discovered)
            worker.failed.connect(self._on_load_failed)
            self._start_thread(worker)

    @Slot(int, object)
    def _on_exam_discovered(self, request, discovered):
        if self._closing or request != self._exam_request or self._exam is None:
            return
        self._ready = True
        self._discovered = discovered
        if discovered.get("study_uid"):
            self._exam["study_uid"] = discovered["study_uid"]
        self._exam_cache[self._exam["exam_dir"]] = discovered
        self._populate_exam_series(discovered)
        self._headers = {str(header["series_dir"]): header for header in discovered["series"]}
        self._planned = {role: str(discovered[role]["series_dir"])
                         for role in PLANES if discovered.get(role)}
        for role, path in self._planned.items():
            self._load(role, path)
        favored = self._default_role(self._requested_series)
        if favored is None:
            favored = next(iter(self._planned), "sagittal")
        self._set_active(favored)
        self._set_layout_mode("single" if favored == "coronal" else "horizontal")
        if self._requested_series and self._requested_series not in self._planned.values():
            self._view_other(self._requested_series)
        elif not self._planned:
            self._canvases["sagittal"].set_placeholder("本检查无符合条件的原始序列")
            self.statusBar().showMessage("请在「全部序列」中选择序列单独查看。")
        self._sync_phase_buttons()

    def _default_role(self, path):
        return next((role for role, planned in self._planned.items() if planned == path), None)

    def _select_in_exam(self, node, path):
        if node.data(0, ROLE_KIND) == "all":
            return
        if not path:
            if self._alternate_sag and not self._return_to_default_sag():
                self._restore_selection()
                return
            if self._alternate_ax:
                self._return_to_default_ax()
            self._load_requests.pop("other", None)
            self._set_active(next(iter(self._planned), "sagittal"))
            self._set_layout_mode("horizontal")
        else:
            role = self._default_role(path)
            if role == "sagittal" and self._alternate_sag and not self._return_to_default_sag():
                self._restore_selection()
                return
            if role == "sagittal" and self._alternate_ax:
                self._return_to_default_ax()
            elif role == "axial" and self._alternate_ax:
                self._return_to_default_ax()
            if role:
                self._load_requests.pop("other", None)
                self._set_active(role)
                if role == "coronal":
                    self._set_layout_mode("single")
                elif self._layout_mode == "single":
                    self._set_layout_mode("horizontal")
            elif not self._view_other(path):
                self._restore_selection()
                return
        self._selected_item = node
        self._sync_phase_buttons()

    def _return_to_default_sag(self):
        if not self._request_leave():
            return False
        self._alternate_sag = False
        self.measurement_panel.set_context(None, None, None)
        canvas = self._canvases["sagittal"]
        canvas.set_volume(None)
        path = self._planned.get("sagittal")
        if path:
            canvas.set_placeholder("正在加载默认矢状位…")
            self._load("sagittal", path)
        else:
            self._volumes.pop("sagittal", None)
        return True

    def _return_to_default_ax(self):
        self._alternate_ax = False
        canvas = self._canvases["axial"]
        canvas.set_volume(None)
        path = self._planned.get("axial")
        if path:
            canvas.set_placeholder("正在加载默认轴位…")
            self._load("axial", path)
        else:
            self._volumes.pop("axial", None)

    def _pair_axial_for_sagittal(self, sag_header: dict):
        if not sag_header:
            return
        target_frame = sag_header.get("frame_uid") or ""
        is_ce = bool(sag_header.get("is_contrast"))
        ce_ax = self._discovered.get("ce_axial")
        default_ax_path = self._planned.get("axial")
        default_ax_header = self._headers.get(default_ax_path, {}) if default_ax_path else {}
        cur_ax = self._volumes.get("axial")
        cur_ax_path = cur_ax.series_dir if cur_ax is not None else ""
        cur_ax_frame = cur_ax.meta.get("frame_uid") if cur_ax is not None else ""

        desired_ax_path = None
        if is_ce and ce_ax and (not target_frame or ce_ax.get("frame_uid") == target_frame):
            desired_ax_path = str(ce_ax["series_dir"])
        elif target_frame and default_ax_header.get("frame_uid") == target_frame:
            desired_ax_path = default_ax_path
        elif target_frame and ce_ax and ce_ax.get("frame_uid") == target_frame:
            desired_ax_path = str(ce_ax["series_dir"])
        elif not is_ce and self._alternate_ax and default_ax_path:
            desired_ax_path = default_ax_path

        if desired_ax_path and desired_ax_path != cur_ax_path:
            self._alternate_ax = (desired_ax_path != default_ax_path)
            canvas = self._canvases["axial"]
            canvas.set_volume(None)
            canvas.set_placeholder("正在同步加载配对轴位…")
            self._load("axial", desired_ax_path)

    def _view_other(self, path):
        header = self._headers.get(path, {})
        valid_studies = {
            s for s in (
                self._exam.get("study_uid"),
                self._exam.get("supplement_study_uid"),
                header.get("study_uid"),
            )
            if s
        }
        is_orig_mr = bool(header.get("original") and header.get("study_uid") in valid_studies)
        alternate_sag = is_orig_mr and header.get("plane") == "sagittal"
        alternate_ax = is_orig_mr and header.get("plane") == "axial"
        if alternate_sag:
            current = self._volumes.get("sagittal")
            if current is not None and current.series_dir == path:
                self._pair_axial_for_sagittal(header)
                self._set_active("sagittal")
                if self._layout_mode == "single":
                    self._set_layout_mode("horizontal")
                return True
            if not self._request_leave():
                return False
            self._load_requests.pop("other", None)
            self.measurement_panel.set_context(None, None, None)
            self._alternate_sag = (path != self._planned.get("sagittal"))
            canvas = self._canvases["sagittal"]
            canvas.set_volume(None)
            canvas.set_placeholder("正在加载矢状位序列…")
            self._load("sagittal", path)
            self._pair_axial_for_sagittal(header)
            self._set_active("sagittal")
            if self._layout_mode == "single":
                self._set_layout_mode("horizontal")
            else:
                self._update_layout()
            return True
        if alternate_ax:
            current = self._volumes.get("axial")
            if current is None or current.series_dir != path:
                self._load_requests.pop("other", None)
                self._alternate_ax = (path != self._planned.get("axial"))
                canvas = self._canvases["axial"]
                canvas.set_volume(None)
                canvas.set_placeholder("正在加载轴位序列…")
                self._load("axial", path)
            target_frame = header.get("frame_uid") or ""
            cur_sag = self._volumes.get("sagittal")
            cur_sag_frame = cur_sag.meta.get("frame_uid") if cur_sag is not None else ""
            ce_sag = self._discovered.get("ce_sagittal")
            if target_frame and cur_sag_frame != target_frame and ce_sag and ce_sag.get("frame_uid") == target_frame:
                ce_sag_path = str(ce_sag["series_dir"])
                if (cur_sag is None or cur_sag.series_dir != ce_sag_path) and self._request_leave():
                    self.measurement_panel.set_context(None, None, None)
                    self._alternate_sag = (ce_sag_path != self._planned.get("sagittal"))
                    sag_canvas = self._canvases["sagittal"]
                    sag_canvas.set_volume(None)
                    sag_canvas.set_placeholder("正在同步加载配对矢状位…")
                    self._load("sagittal", ce_sag_path)
            self._set_active("axial")
            if self._layout_mode == "single":
                self._set_layout_mode("horizontal")
            else:
                self._update_layout()
            return True

        role = "other"
        canvas = self._canvases[role]
        canvas.set_volume(None)
        canvas.set_placeholder("正在加载序列…")
        self._load(role, path)
        self._set_active(role)
        self._set_layout_mode("single")
        return True

    def _switch_phase(self, phase: str):
        if not self._ready or not self._discovered:
            self._sync_phase_buttons()
            return
        target_row = None
        if phase == "t2":
            target_row = self._discovered.get("sagittal")
        elif phase == "t2_fs":
            target_row = self._discovered.get("sagittal_t2_fs")
        elif phase == "t1":
            target_row = self._discovered.get("sagittal_t1")
        elif phase == "ce":
            target_row = self._discovered.get("ce_sagittal") or self._discovered.get("ce_axial")
        if not target_row or not target_row.get("series_dir"):
            self._sync_phase_buttons()
            return
        target_path = str(target_row["series_dir"])
        if self._exam_item is not None:
            for index in range(self._exam_item.childCount()):
                child = self._exam_item.child(index)
                if child.data(0, ROLE_SERIES_DIR) == target_path:
                    self.tree.setCurrentItem(child, 0, QItemSelectionModel.ClearAndSelect)
                    self._sync_phase_buttons()
                    return
        if target_path == self._planned.get("sagittal"):
            if self._alternate_sag and not self._return_to_default_sag():
                self._sync_phase_buttons()
                return
            if self._alternate_ax:
                self._return_to_default_ax()
            self._set_active("sagittal")
            if self._layout_mode == "single":
                self._set_layout_mode("horizontal")
        else:
            self._view_other(target_path)
        self._sync_phase_buttons()

    def _sync_phase_buttons(self):
        if not hasattr(self, "phase_buttons"):
            return
        disc = self._discovered or {}
        sag_vol = self._volumes.get("sagittal")
        cur_sag_dir = sag_vol.series_dir if sag_vol is not None else self._planned.get("sagittal", "")
        mapping = {
            "t2": disc.get("sagittal") if disc.get("has_plain_t2") else None,
            "t2_fs": disc.get("sagittal_t2_fs"),
            "t1": disc.get("sagittal_t1"),
            "ce": disc.get("ce_sagittal") or disc.get("ce_axial"),
        }
        for key, btn in self.phase_buttons.items():
            row = mapping.get(key)
            sdir = str(row.get("series_dir") or "") if row else ""
            btn.setEnabled(bool(self._ready and row and sdir))
            desc = row.get("series_description", "") if row else ""
            if row and row.get("is_supplement"):
                supp_date = str(row.get("supplement_study_date") or "")
                if len(supp_date) >= 8:
                    supp_date = f"{supp_date[4:6]}-{supp_date[6:8]}"
                desc = f"{desc} ({supp_date}补充增强)"
            btn.setChecked(bool(sdir and cur_sag_dir == sdir))
            if desc:
                btn.setStatusTip(desc)

    def _load(self, role, path):
        self._volumes.pop(role, None)
        request = self._next_request()
        self._load_requests[role] = request
        worker = LoadWorker(path, request, role, self)
        worker.finished_ok.connect(self._on_volume_loaded)
        worker.failed.connect(self._on_load_failed)
        self._start_thread(worker)

    @Slot(int, str, object)
    def _on_volume_loaded(self, request, role, vol):
        if self._closing or self._load_requests.get(role) != request:
            return
        self._load_requests.pop(role)
        if vol.array is None or not vol.array.size:
            self._mark_failed(role, "没有可显示的像素")
            return
        if role in PLANES and not self._matches_exam_role(vol, role):
            self._mark_failed(role, "实际加载的序列与本检查的原始平面不一致")
            return
        self._volumes[role] = vol
        canvas = self._canvases[role]
        if role == "sagittal":
            self.measurement_panel.set_context(None, None, None)
        canvas.set_volume(vol)
        if role == "sagittal":
            self.measurement_panel.set_context(vol, self._exam, self._patient)
            self.measurement_panel.set_slice(canvas.current_slice())
        if role == self._active_role:
            self._set_active(role)
        self._update_layout()
        self._sync_phase_buttons()
        self.statusBar().showMessage(f"已加载{PLANE_LABELS[role]} · {vol.array.shape[0]} 层")
        log.info("已加载%s：%d 层，修复 %d 层",
                 PLANE_LABELS.get(role, role), vol.array.shape[0], vol.repair.n_broken)
        if role == "sagittal":
            self._reveal_ai_overlay(vol)

    def _matches_exam_role(self, vol, role):
        series = vol.meta.get("series_uid")
        header = self._headers.get(vol.series_dir, {})
        valid_studies = {
            s for s in (
                self._exam.get("study_uid"),
                self._exam.get("supplement_study_uid"),
                header.get("study_uid"),
            )
            if s
        }
        return (
            vol.plane == role
            and bool(valid_studies)
            and bool(series)
            and series == header.get("series_uid")
            and bool(vol.slices)
            and vol.meta.get("modality") == "MR"
            and bool(vol.meta.get("original_slice_series"))
            and all(frame.study_uid in valid_studies and frame.series_uid == series for frame in vol.slices)
        )

    @Slot(int, str, str)
    def _on_load_failed(self, request, role, message):
        if self._closing:
            return
        log.error("%s加载失败：%s", PLANE_LABELS.get(role, role), message)
        if role == "exam" and self._exam_request == request:
            self._ready = True
            self._update_layout()
            self._mark_failed("sagittal", message)
        elif self._load_requests.get(role) == request:
            self._load_requests.pop(role)
            self._mark_failed(role, message)

    def _mark_failed(self, role, message):
        canvas = self._canvases[role]
        canvas.set_placeholder(f"{PLANE_LABELS[role]}加载失败")
        self.statusBar().showMessage(f"{PLANE_LABELS[role]}加载失败 · {message}")
        canvas.setToolTip(message)

    def _set_active(self, role):
        vol = self._volumes.get(role)
        if self._active_role == role and self._vol is vol:
            # Repeated wheel or pan events in the active pane do not rebuild metadata.
            return
        self._active_role = role
        self.canvas = self._canvases[role]
        self._vol = vol
        for key, canvas in self._canvases.items():
            canvas.set_active(key == role and self._vol is not None)
        displayed = self._vol is not None
        for btn in (self.export_btn, self.auto_wl_btn, self.copy_metadata_btn):
            btn.setEnabled(displayed)
        if displayed:
            self._fill_metadata(self._vol)
        else:
            self.meta_table.setRowCount(0)
        self._sync_undo_state()

    def _set_layout_mode(self, mode):
        if mode == "three" and "coronal" not in self._planned:
            self.statusBar().showMessage("三窗不可用 · 本检查无原始冠状位序列", 4000)
            return
        self._layout_mode = mode
        self._update_layout()

    def _update_layout(self, _checked=None):
        has_coronal = "coronal" in self._planned
        three_action = self.layout_actions["three"]
        three_action.setEnabled(has_coronal)
        reason = "" if has_coronal else "本检查无原始冠状位序列，无法使用三窗并排"
        three_action.setToolTip(reason or "并排查看当前检查的矢状位、轴位和冠状位。")
        three_action.setStatusTip(reason)
        for mode, action in self.layout_actions.items():
            action.setChecked(mode == self._layout_mode)

        if self._exam is None:
            roles = ("sagittal",)
        elif self._layout_mode == "single":
            roles = (self._active_role or "sagittal",)
        else:
            planned = PLANES if self._layout_mode == "three" else ("sagittal", "axial")
            roles = planned if not self._ready else tuple(
                role for role in planned if role in self._planned or role in self._volumes)
            roles = roles or ("sagittal",)
        if self._active_role not in roles:
            self._set_active(roles[0])
        orientation = Qt.Vertical if self._layout_mode == "vertical" else Qt.Horizontal
        if self.review.orientation() != orientation:
            self.review.setOrientation(orientation)
        for role, canvas in self._canvases.items():
            canvas.setVisible(role in roles)
        annotating = "sagittal" in roles and self.measurement_panel.mask is not None
        if annotating and not self.sidebar.isTabEnabled(0):
            self.sidebar.setTabEnabled(0, True)
            self.sidebar.setCurrentIndex(0)
        self.sidebar.setTabEnabled(0, annotating)
        self._sync_undo_state()
        self.sync_button.setEnabled(self._layout_mode != "single")
        self._update_derived_button()
        self._sync_derived_window()
        self._update_reference()

    def _on_ai_overlay_changed(self, overlay):
        sag = self._canvases["sagittal"]
        sag.set_ai_overlay(overlay)
        has_overlay = overlay is not None
        self.ai_overlay_button.setEnabled(has_overlay)
        if not has_overlay and self.ai_overlay_button.isChecked():
            with QSignalBlocker(self.ai_overlay_button):
                self.ai_overlay_button.setChecked(False)
            sag.set_ai_overlay_visible(False)

    def _on_ai_overlay_toggled(self, visible: bool):
        if visible and self.roi_button.isChecked():
            self.roi_button.setChecked(False)
        self.ai_overlay_button.setChecked(bool(visible))

    def _set_ai_overlay_visible(self, visible: bool):
        visible = bool(visible)
        if visible and self.roi_button.isChecked():
            self.roi_button.setChecked(False)
        self._canvases["sagittal"].set_ai_overlay_visible(visible)
        self.statusBar().showMessage(
            "已开启 AI 实时标注叠加（仅显示，不改动医生勾画与 ROI/RSI）" if visible else "已关闭 AI 标注显示",
            3000,
        )

    # ---------------- 后台 AI 测量：病人列表标记与完成提示 ----------------
    _AI_RUNNING_TIP = "AI 测量进行中（服务器推理）"
    _AI_QUEUED_TIP = "AI 排队中（还没发给服务器）"
    _AI_DONE_TIP = "AI 标注已完成（点击查看）"
    _AI_PHASE_TIPS = {
        "server_running": _AI_RUNNING_TIP,
        "downloading": "正在下载并保存 AI 结果",
        "server_queued": "已提交 · 服务器排队中",
        "uploading": "正在向服务器上传 AI 影像",
        "preparing": "正在准备 AI 影像",
    }

    def _patient_tooltip(self, item):
        """病人行的提示文字，遵守匿名显示。"""
        return (f"{self._patient_label(item.data(0, ROLE_DATA) or {})}"
                f"\n当前目录识别到 {item.data(0, ROLE_MRI_COUNT)} 次独立 MRI 检查"
                f"\n初诊（最早 MRI）日期：{item.data(0, ROLE_FIRST_MRI_DATE) or '未记录'}")

    @staticmethod
    def _same_ai_job(a, b):
        return (a.get("anchors") == b.get("anchors")
                and a.get("series_dir") == b.get("series_dir"))

    def _update_ai_marker_timer(self):
        if self._ai_jobs or self._ai_unread_done:
            if not self._ai_marker_timer.isActive():
                self._ai_marker_phase = 0
                self._ai_marker_timer.start()
        else:
            self._ai_marker_timer.stop()

    def _clear_unread_ai_for_exam(self, exam) -> str:
        """清除指定检查的已完成未读红点，返回匹配到的矢状位序列目录（供自动开启 AI 叠加显示）。"""
        if not exam or not self._ai_unread_done:
            return ""
        matched_series = ""
        kept = []
        for entry in self._ai_unread_done:
            if self._same_exam(entry.get("exam"), exam):
                if not matched_series and entry.get("series_dir"):
                    matched_series = str(entry["series_dir"])
            else:
                kept.append(entry)
        if len(kept) != len(self._ai_unread_done):
            self._ai_unread_done = kept
            self._sync_ai_markers()
            self._update_ai_marker_timer()
        return matched_series

    @Slot()
    def _acknowledge_current_ai_unread(self):
        if self._exam is not None:
            self._clear_unread_ai_for_exam(self._exam)

    @Slot(object)
    def _on_ai_job_started(self, job):
        job = dict(job)
        job["anchors"] = groups.patient_anchors(job.get("patient") or {})
        self._ai_unread_done = [
            done for done in self._ai_unread_done if not self._same_ai_job(done, job)
        ]
        # 同一个任务会通知两次：加入队列时，和真正开始运行时。按患者和序列替换，不重复登记。
        self._ai_jobs = [running for running in self._ai_jobs if not self._same_ai_job(running, job)]
        self._ai_jobs.append(job)
        self._update_ai_marker_timer()
        if not (job.get("batch") and job.get("queued")):
            self._sync_ai_markers()
        log.info("AI 测量%s", "加入队列" if job.get("queued") else "开始推理")

    @Slot(object)
    def _on_ai_job_phase_changed(self, job):
        updated = dict(job, anchors=groups.patient_anchors(job.get("patient") or {}))
        for index, current in enumerate(self._ai_jobs):
            if self._same_ai_job(current, updated):
                self._ai_jobs[index] = updated
                self._sync_ai_markers()
                break

    @Slot(str, object)
    def _on_ai_job_ended(self, state, job):
        ended = dict(job)
        ended["anchors"] = groups.patient_anchors(job.get("patient") or {})
        self._ai_jobs = [running for running in self._ai_jobs if not self._same_ai_job(running, ended)]
        if not self._closing and state == "finished":
            self._ai_unread_done = [
                done for done in self._ai_unread_done if not self._same_ai_job(done, ended)
            ]
            self._ai_unread_done.append(ended)
        self._sync_ai_markers()
        self._update_ai_marker_timer()
        log.info("AI 测量结束：%s", state)
        if self._closing:
            return
        if job.get("batch") and state in ("failed", "skipped"):
            label = "已有 AI 缓存，已跳过" if state == "skipped" else "未完成，可检查影像或服务器连接后重试"
            self.statusBar().showMessage(f"批量 AI：{self._ai_job_display_name(job)} · {label}", 8000)
        if state == "finished":
            self._show_ai_done_popup(ended)

    def _ai_job_display_name(self, job):
        patient = job.get("patient") or {}
        name = "匿名患者" if self._anonymized else str(patient.get("patient_name") or "患者")
        date = str((job.get("exam") or {}).get("study_date_display") or "")
        return f"{name}（{date}）" if date else name

    @staticmethod
    def _same_exam(a, b):
        a, b = a or {}, b or {}
        if a.get("study_uid") and b.get("study_uid"):
            return a["study_uid"] == b["study_uid"]
        return a is b or bool(a.get("exam_dir")) and a.get("exam_dir") == b.get("exam_dir")

    def _ai_job_exam_items(self, job):
        """任务对应的检查在当前病人列表里的目录项（病人项, 检查项）。"""
        found = []
        anchors = job.get("anchors") or groups.patient_anchors(job.get("patient") or {})
        for item in self._patient_items:
            data = item.data(0, ROLE_DATA)
            if not (data is job.get("patient") or anchors & self._patient_anchors.get(id(item), set())):
                continue
            for index in range(item.childCount()):
                exam_item = item.child(index)
                if self._same_exam(exam_item.data(0, ROLE_DATA), job.get("exam")):
                    found.append((item, exam_item))
        return found

    def _ai_marker_icon(self, phase=None):
        """患者姓名列处的渐变呼吸闪烁红点（12 帧余弦径向发光渐变）。"""
        n_frames = 12
        if self._ai_marker_icons is None:
            size = max(self.tree.iconSize().width(), 16)
            icons = []
            for step in range(n_frames):
                wave = 0.5 * (1.0 + math.cos(2.0 * math.pi * step / n_frames))
                core_alpha = int(round(70 + 185 * wave))
                halo_alpha = int(round(12 + 95 * wave))
                pixmap = QPixmap(size * 2, size * 2)
                pixmap.setDevicePixelRatio(2.0)
                pixmap.fill(Qt.transparent)
                painter = QPainter(pixmap)
                painter.setRenderHint(QPainter.Antialiasing, True)
                center = QPointF(size / 2, size / 2)
                glow = QRadialGradient(center, size * 0.46)
                glow.setColorAt(0.0, QColor(225, 29, 72, halo_alpha))
                glow.setColorAt(1.0, QColor(225, 29, 72, 0))
                painter.setPen(Qt.NoPen)
                painter.setBrush(glow)
                painter.drawEllipse(center, size * 0.46, size * 0.46)
                painter.setPen(QPen(QColor(255, 255, 255, int(round(150 + 95 * wave))), 0.9))
                painter.setBrush(QColor(225, 29, 72, core_alpha))
                painter.drawEllipse(center, size * 0.31, size * 0.31)
                painter.end()
                icons.append(QIcon(pixmap))
            self._ai_marker_icons = tuple(icons)
        idx = (self._ai_marker_phase if phase is None else int(phase)) % len(self._ai_marker_icons)
        return self._ai_marker_icons[idx]

    @Slot()
    def _blink_ai_markers(self):
        self._ai_marker_phase = (self._ai_marker_phase + 1) % 12
        self._sync_ai_markers()

    def _sync_ai_markers(self):
        """给正在运行、排队中或已完成待查看的患者姓名列（及检查行）刷新渐变呼吸红点。"""
        icon = self._ai_marker_icon()
        priority = {
            tip: rank for rank, tip in enumerate((
                *self._AI_PHASE_TIPS.values(), self._AI_QUEUED_TIP, self._AI_DONE_TIP,
            ))
        }
        jobs_by_study = {}
        jobs_by_dir = {}
        for job in self._ai_jobs:
            tip = (self._AI_QUEUED_TIP if job.get("queued") else
                   self._AI_PHASE_TIPS.get(job.get("phase"), self._AI_RUNNING_TIP))
            exam = job.get("exam") or {}
            entry = (job["anchors"], tip)
            if exam.get("study_uid"):
                jobs_by_study.setdefault(exam["study_uid"], []).append(entry)
            elif exam.get("exam_dir"):
                jobs_by_dir.setdefault(exam["exam_dir"], []).append(entry)
        for done in self._ai_unread_done:
            exam = done.get("exam") or {}
            entry = (done["anchors"], self._AI_DONE_TIP)
            if exam.get("study_uid"):
                jobs_by_study.setdefault(exam["study_uid"], []).append(entry)
            elif exam.get("exam_dir"):
                jobs_by_dir.setdefault(exam["exam_dir"], []).append(entry)

        for item in self._patient_items:
            anchors = self._patient_anchors.get(id(item), set())
            patient_tips = set()
            for index in range(item.childCount()):
                exam_item = item.child(index)
                exam = exam_item.data(0, ROLE_DATA) or {}
                matching = [tip for job_anchors, tip in (
                    *jobs_by_study.get(exam.get("study_uid"), ()), *jobs_by_dir.get(exam.get("exam_dir"), ())
                ) if anchors & job_anchors]
                if matching:
                    tip = min(matching, key=priority.__getitem__)
                    patient_tips.add(tip)
                    exam_item.setIcon(0, icon)
                    exam_item.setToolTip(0, tip)
                elif not exam_item.icon(0).isNull():
                    exam_item.setIcon(0, QIcon())
                    exam_item.setToolTip(0, "")
            if patient_tips:
                tip = min(patient_tips, key=priority.__getitem__)
                item.setIcon(0, icon)
                item.setToolTip(0, f"{self._patient_tooltip(item)}\n{tip}")
            elif not item.icon(0).isNull():
                item.setIcon(0, QIcon())
                item.setToolTip(0, self._patient_tooltip(item))

    def _ai_done_text(self, job):
        """完成提示里对患者的称呼，遵守匿名显示。"""
        patient = job.get("patient") or {}
        if self._anonymized:
            name = "匿名患者"
        else:
            name = str(patient.get("patient_name") or self._patient_label(patient))
        date = str((job.get("exam") or {}).get("study_date_display") or "")
        return f"{name}（{date}）的 AI 测量已完成。" if date else f"{name} 的 AI 测量已完成。"

    def _is_on_ai_exam(self, job):
        """当前显示的矢状位序列就是这次 AI 测量的序列。"""
        current = self._volumes.get("sagittal")
        return current is not None and current.series_dir == job.get("series_dir")

    def show_corner_toast(
        self,
        title: str,
        detail: str = "",
        *,
        action_text: str = "",
        on_action=None,
        accent: str = "#0F766E",
        duration_ms: int = 4800,
    ):
        """在主窗口左下角弹出一条自动消失的轻提示。"""
        self._ai_done_job = None
        self._corner_toast.show_toast(
            title,
            detail,
            action_text=action_text,
            on_action=on_action,
            accent=accent,
            duration_ms=duration_ms,
        )

    def _show_ai_done_popup(self, job):
        """从窗口左下角滑出自动消失浮窗，不抢焦点、不使用阻断式弹窗；同时保留患者姓名列的渐变红点。"""
        if self._is_on_ai_exam(job):
            detail = "AI 标注已叠显示在影像上，可点右侧「转为可编辑勾画」直接修改。"
            action_text = ""
            on_action = None
        else:
            detail = "患者姓名旁已保留闪烁红点提醒，可随时点开检查查看。"
            action_text = "查看"
            on_action = lambda: self._jump_to_ai_job(job)

        self._corner_toast.show_toast(
            self._ai_done_text(job),
            detail,
            action_text=action_text,
            on_action=on_action,
            accent="#E11D48",
            duration_ms=5500,
        )
        self._ai_done_box = self._corner_toast
        self._ai_done_job = job

    def _jump_to_ai_job(self, job):
        self._clear_unread_ai_for_exam(job.get("exam"))
        targets = self._ai_job_exam_items(job)
        if not targets:
            self.statusBar().showMessage("这次检查不在当前的病人列表里，请切换数据目录后手动打开。", 8000)
            return
        exam_item = targets[0][1]
        self._expand_patient_path(exam_item)
        self.tree.setCurrentItem(exam_item)
        if self._exam_item is exam_item:             # 放弃离开时不会跳转，也就不显示
            self._ai_reveal = job.get("series_dir")
            self._reveal_ai_overlay(self._volumes.get("sagittal"))

    def _reveal_ai_overlay(self, vol):
        """「查看」跳转后，等这次检查的矢状位序列加载完就自动打开 AI 标注。"""
        if self._ai_reveal is None or vol is None or getattr(vol, "series_dir", None) != self._ai_reveal:
            return
        self._ai_reveal = None
        if self.ai_overlay_button.isEnabled() and not self.ai_overlay_button.isChecked():
            self.ai_overlay_button.setChecked(True)

    def _undo_annotation(self):
        if self.roi_button.isChecked():
            self.canvas.undo_roi()
            return
        if self.canvas.measure_tool() is not None:
            self.canvas.undo_measure()
            return
        self._canvases["sagittal"].finish_stroke()
        self.measurement_panel.undo()

    def _sync_undo_state(self):
        roi_active = self.roi_button.isChecked()
        roi_undo = roi_active and self.canvas.can_undo_roi()
        measure_active = not roi_active and self.canvas.measure_tool() is not None
        self.measurement_panel.set_roi_controls(roi_active, roi_undo)
        if roi_active:
            can_undo = roi_undo
        elif measure_active:
            can_undo = self.canvas.can_undo_measure()
        else:
            can_undo = self.sidebar.isTabEnabled(0)
        self._undo_shortcut.setEnabled(can_undo)
        for shortcut in self._redo_measure_shortcuts:
            shortcut.setEnabled(measure_active and self.canvas.can_redo_measure())
        if hasattr(self, "measure_buttons"):
            self._sync_measure_tools()

    def _redo_measure(self):
        if self.canvas.measure_tool() is not None:
            self.canvas.redo_measure()

    # ---------------- 查找患者 ----------------
    def _focus_search(self):
        self.search_edit.setFocus()
        self.search_edit.selectAll()

    @staticmethod
    def _pinyin_initials(text: str) -> str:
        """Return lowercase Pinyin initials for Chinese characters using GB2312 boundary table + overrides."""
        overrides = {
            "婧": "j", "佴": "n", "潾": "l", "鎏": "l", "镪": "q", "冼": "x",
            "曾": "z", "查": "z", "仇": "q", "解": "x", "单": "s", "朴": "p",
            "区": "o", "繁": "p", "翟": "z", "员": "y", "能": "n", "沈": "s",
            "叶": "y", "贾": "j", "闫": "y", "阎": "y", "俞": "y", "於": "y",
            "芮": "r", "奚": "x", "靳": "j", "储": "c", "费": "f", "纪": "j",
            "符": "f", "滕": "t", "缪": "m", "闵": "m", "卞": "b", "晁": "c",
            "鲍": "b", "邹": "z", "窦": "d", "戚": "q", "柏": "b", "盛": "s",
        }
        bounds = (
            (0xB0A1, "a"), (0xB0C5, "b"), (0xB2C1, "c"), (0xB4EE, "d"),
            (0xB6EA, "e"), (0xB7A2, "f"), (0xB8C1, "g"), (0xB9FE, "h"),
            (0xBBF7, "j"), (0xBFA6, "k"), (0xC0AC, "l"), (0xC2E8, "m"),
            (0xC4C3, "n"), (0xC5B6, "o"), (0xC5BE, "p"), (0xC6DA, "q"),
            (0xC8BB, "r"), (0xC8F6, "s"), (0xCBFA, "t"), (0xCDDA, "w"),
            (0xCEF4, "x"), (0xD1B9, "y"), (0xD4D1, "z"),
        )
        out = []
        for ch in str(text or ""):
            if ch in overrides:
                out.append(overrides[ch])
                continue
            if "\u4e00" <= ch <= "\u9fff":
                try:
                    raw = ch.encode("gb2312")
                    code = (raw[0] << 8) | raw[1]
                    if 0xB0A1 <= code <= 0xD7F9:
                        letter = "a"
                        for threshold, init in bounds:
                            if code >= threshold:
                                letter = init
                            else:
                                break
                        out.append(letter)
                except UnicodeEncodeError:
                    pass
        return "".join(out)

    @staticmethod
    def _norm(text):
        return str(text or "").lower().replace("-", "").replace("_", " ")

    @classmethod
    def _patient_search_text(cls, patient: dict) -> str:
        p_name = str(patient.get("patient_name") or "")
        return cls._norm(" ".join([
            p_name,
            cls._pinyin_initials(p_name),
            str(patient.get("display_name") or ""),
            str(patient.get("patient_id") or ""),
            " ".join(str(x) for x in (patient.get("patient_ids") or [])),
        ]))

    @classmethod
    def _exam_search_text(cls, exam: dict) -> str:
        return cls._norm(" ".join(str(exam.get(k) or "") for k in (
            "exam_folder", "study_date", "study_date_display", "patient_id",
            "supplement_exam_folder", "supplement_study_date")))

    def _apply_patient_filter(self):
        terms = [self._norm(t) for t in self.search_edit.text().split() if t.strip()]
        n_patients = n_exams = 0
        self._search_hits = []
        self.tree.setUpdatesEnabled(False)
        try:
            for p_item in self._patients_in_tree_order():
                if not terms:
                    p_item.setHidden(False)
                    for j in range(p_item.childCount()):
                        p_item.child(j).setHidden(False)
                    continue
                p_text = p_item.data(0, ROLE_SEARCH)
                if p_text is None:
                    p_text = self._patient_search_text(p_item.data(0, ROLE_DATA) or {})
                    p_item.setData(0, ROLE_SEARCH, p_text)
                shown = []
                for j in range(p_item.childCount()):
                    c_item = p_item.child(j)
                    e_text = c_item.data(0, ROLE_SEARCH)
                    if e_text is None:
                        e_text = self._exam_search_text(c_item.data(0, ROLE_DATA) or {})
                        c_item.setData(0, ROLE_SEARCH, e_text)
                    ok = all(t in p_text or t in e_text for t in terms)
                    c_item.setHidden(not ok)
                    if ok:
                        shown.append(c_item)
                p_item.setHidden(not shown)
                if shown:
                    n_patients += 1
                    n_exams += len(shown)
                    self._search_hits.extend(shown)
                    if n_patients <= 20:
                        p_item.setExpanded(True)
            for name, folder in self._folder_items.items():
                total = folder.childCount()
                visible = sum(not folder.child(index).isHidden() for index in range(total))
                count = f"{visible}/{total}" if terms else str(total)
                folder.setText(0, f"{name}（{count} 例）")
                folder.setHidden(bool(terms) and visible == 0)
                if terms and visible:
                    folder.setExpanded(True)
        finally:
            self.tree.setUpdatesEnabled(True)
        self.search_prev_btn.setEnabled(n_exams > 1)
        self.search_next_btn.setEnabled(n_exams > 1)
        if terms:
            self.search_info.show()
            summary = f"匹配 {n_patients} 位患者 / {n_exams} 次检查"
            if self._search_hits:
                summary += "，回车打开" if n_exams == 1 else "，箭头切换或回车打开"
                target = self._exam_item if self._exam_item in self._search_hits else self._search_hits[0]
                self.tree.scrollToItem(target)
            self.search_info.setText(summary)
        else:
            self.search_info.setText("")
            self.search_info.hide()

    def _patients_in_tree_order(self):
        root = self.tree.invisibleRootItem()
        for index in range(root.childCount()):
            item = root.child(index)
            if item.data(0, ROLE_KIND) == "folder":
                for patient_index in range(item.childCount()):
                    yield item.child(patient_index)
            else:
                yield item

    def _open_first_match(self):
        self._search_timer.stop()
        self._apply_patient_filter()
        if self._search_hits:
            self._select_search_hit(0)

    def _step_search_hit(self, delta: int):
        if self._search_timer.isActive():
            self._search_timer.stop()
            self._apply_patient_filter()
        hits = self._search_hits
        if len(hits) < 2:
            return
        if self._exam_item in hits:
            index = (hits.index(self._exam_item) + delta) % len(hits)
        else:
            index = 0 if delta > 0 else len(hits) - 1
        self._select_search_hit(index)

    def _select_search_hit(self, index: int):
        target = self._search_hits[index]
        self._expand_patient_path(target)
        self.tree.setCurrentItem(target, 0, QItemSelectionModel.ClearAndSelect)
        if self._exam_item is target:
            self.tree.scrollToItem(target)
            self.search_info.setText(f"第 {index + 1}/{len(self._search_hits)} 次匹配检查")

    @staticmethod
    def _expand_patient_path(item):
        parent = item.parent()
        while parent is not None:
            parent.setExpanded(True)
            parent = parent.parent()

    # ---------------- ImageJ 式 ROI 灰度测量 ----------------
    def _set_roi_mode(self, enabled):
        if enabled and self.canvas.measure_tool() is not None:
            self._set_measure_tool(None)          # ROI 取点与长度角度测量互斥
        if enabled:
            self._canvases["sagittal"].finish_stroke()
            with QSignalBlocker(self.measurement_panel.tools["browse"]):
                self.measurement_panel.tools["browse"].setChecked(True)
            for canvas in self._canvases.values():
                canvas.set_edit_tool("browse")
        if hasattr(self.measurement_panel, "roi_poly_button"):
            with QSignalBlocker(self.measurement_panel.roi_poly_button):
                self.measurement_panel.roi_poly_button.setChecked(enabled)
        for canvas in self._canvases.values():
            canvas.set_roi_mode(enabled)
        self._sync_undo_state()
        self.statusBar().showMessage(
            "体积勾画已隐藏。圈选 ROI 后按 Ctrl+H 测灰度，按 Ctrl+Z 撤销。"
            if enabled else "已退出 ROI 模式，恢复显示体积勾画。", 6500)

    def _measure_context(self):
        """Measure the current ROI in ROI mode or the whole slice in browse mode."""
        from spine_reader.roi_stats import polygon_area_mm2, roi_statistics
        import numpy as np

        role = self._active_role or "sagittal"
        canvas = self._canvases.get(role)
        vol = self._volumes.get(role)
        if canvas is None or vol is None or vol.array is None:
            return None, "当前窗格没有已加载的影像"
        if vol.array.ndim != 3:
            return None, "灰度统计仅适用于灰度影像"
        k = canvas.current_slice()
        image = vol.array[k]
        spacing = canvas.pixel_spacing()
        polygon_area = None
        points = []
        if canvas.roi_mode():
            if canvas._roi_drawing() and len(canvas._roi_points) >= 3:
                canvas._close_roi()
            points = canvas.roi_points()
            if not points:
                return None, "请先在当前层圈一个 ROI，再测灰度。"
            mask = canvas.roi_mask()
            source = f"ROI 多边形（{len(points)} 点）"
            polygon_area = polygon_area_mm2(points, spacing)
        else:
            mask, source = np.ones(image.shape, dtype=bool), "整层影像"
        stats = roi_statistics(image, mask, spacing, ww=canvas._ww, wc=canvas._wc)
        if stats is None:
            return None, "ROI 内没有像素中心，请圈大一些"
        patient = (self._patient or {}).get("patient_name", "")
        sop_uid = getattr(vol.slices[k], "sop_uid", "") if k < len(vol.slices) else ""
        series_uid = vol.meta.get("series_uid", "")
        ref_info = self._ref_roi.get((series_uid, sop_uid)) if points else None
        ref_ratio_raw = None
        ref_ratio_norm255 = None
        ref_mean_raw = None
        if ref_info:
            ref_mean_raw = ref_info.get("mean")
            ref_mean_norm = ref_info.get("norm255_mean")
            if ref_mean_raw and ref_mean_raw > 1e-6:
                ref_ratio_raw = float(stats["mean"] / ref_mean_raw)
            if ref_mean_norm and ref_mean_norm > 1e-6:
                ref_ratio_norm255 = float(stats["norm255_mean"] / ref_mean_norm)
        context = {
            "patient": patient,
            "patient_id": vol.meta.get("patient_id", ""),
            "study_date": vol.meta.get("study_date", ""),
            "series": vol.meta.get("series_description", ""),
            "series_uid": series_uid,
            "sop_uid": sop_uid,
            "plane": vol.plane,
            "plane_label": PLANE_LABELS.get(vol.plane, vol.plane),
            "slice": k + 1,
            "source": source,
            "polygon_area_mm2": polygon_area,
            "roi_points": points,
            "can_set_reference": bool(points and series_uid and sop_uid and stats["mean"] > 1e-6),
            "ref_ratio_raw": ref_ratio_raw,
            "ref_ratio_norm255": ref_ratio_norm255,
            "ref_mean_raw": ref_mean_raw,
        }
        return {**context, **stats}, ""

    def _set_reference_roi(self, record: dict):
        if not record.get("can_set_reference"):
            return
        self._ref_roi[(record["series_uid"], record["sop_uid"])] = record
        self.statusBar().showMessage(
            f"已设第 {record['slice']} 层的脑脊液基准（均值 {record['mean']:.2f}）。现在圈选同层突出物。",
            8000,
        )

    def _show_histogram(self):
        from app.roi_dialog import HistogramDialog
        record, error = self._measure_context()
        if record is None:
            self.statusBar().showMessage(f"无法测量：{error}", 5000)
            return None
        dialog = HistogramDialog(record, record, self)
        dialog.record_requested.connect(self._add_result)
        dialog.set_reference_requested.connect(self._set_reference_roi)
        dialog.show()
        self.statusBar().showMessage(
            f"{record['source']} · 统一0-255: {record['norm255_mean']:.2f}±{record['norm255_std']:.2f} · "
            f"原始DICOM: {record['mean']:.1f}±{record['std']:.1f} · {record['area_mm2']:.2f} mm²", 8000)
        return record

    def _results(self):
        if self._results_window is None:
            from app.roi_dialog import ResultsWindow
            from spine_reader.config import READER_DIR
            self._results_window = ResultsWindow(READER_DIR / "outputs" / "roi_results", self)
        return self._results_window

    def _add_result(self, record):
        self._results().add(record)

    def _show_results(self):
        window = self._results()
        window.show()
        window.raise_()

    def _measure_to_results(self):
        if self.canvas.measure_tool() is not None:
            # 测量模式下 Ctrl+M 记录当前层的长度或角度，而不是整层灰度。
            if self.canvas.current_measurement() is not None and self.canvas.measurement_spacing() is None:
                self.statusBar().showMessage("无法记录测量：当前层缺少有效像素间距。", 6000)
                return None
            record = self._measurement_record()
            if record is None:
                self.statusBar().showMessage("当前层还没有完成的测量。先画一条线段、折线或角度。", 6000)
                return None
            self._results().add(record, show=False)
            value = (f"{record['angle_deg']:.1f}°" if record["angle_deg"] is not None
                     else f"{record['length_mm']:.2f} mm")
            self.statusBar().showMessage(f"已记录 · {record['measure_kind']} {value} · 第 {record['slice']} 层", 5000)
            return record
        record, error = self._measure_context()
        if record is None:
            self.statusBar().showMessage(f"无法测量：{error}", 5000)
            return None
        self._add_result(record)
        self.statusBar().showMessage(f"已记录 · Mean {record['mean']:.2f} · SD {record['std']:.2f}", 5000)
        return record

    def _on_slice_changed(self, role, k):
        if role == "sagittal":
            self.measurement_panel.set_slice(k)
        self._update_reference()

    def _update_reference(self, _checked=None):
        sagittal, axial, coronal = (self._canvases[role] for role in PLANES)
        for canvas in (sagittal, axial, coronal):
            canvas.set_reference()
        if not self.sync_button.isChecked() or self._layout_mode == "single":
            self._update_derived_reference()
            return
        sag = sagittal.current_geometry()
        ax = axial.current_geometry()
        references = (
            (sagittal, ax, "当前轴位"),
            (axial, sag, "当前矢状位"),
            (coronal, ax, "当前轴位"),
        )
        for target, source, source_label in references:
            if target.isHidden():
                continue
            frame = target.current_geometry()
            if frame is None or source is None:
                continue
            if not geometry.same_frame(frame, source):
                target.set_reference(status="定位不可用 · 坐标系或几何待核对")
                continue
            line = geometry.reference_line(frame, source)
            status = "" if line is not None else f"{source_label}与本窗无交线"
            target.set_reference(line, status)
        self._update_derived_reference()

    def _locate_axial(self, i, j):
        if not self.sync_button.isChecked() or self._layout_mode == "single":
            return
        axial = self._volumes.get("axial")
        sag = self._canvases["sagittal"].current_geometry()
        if axial is None or sag is None:
            return
        k = geometry.covering_slice(sag, i, j, axial.slices)
        if k is None:
            self.statusBar().showMessage("该点没有可验证的轴位覆盖", 4000)
        else:
            self.statusBar().showMessage(self._jump_linked_slice("axial", k), 4000)

    def _jump_linked_slice(self, role, k):
        canvas = self._canvases[role]
        label = PLANE_LABELS[role]
        if k != canvas.current_slice() and canvas.has_slice_draft():
            return f"{label}仍有未完成的绘制，已保留当前层"
        canvas.goto_slice(k)
        return f"已定位到{label}第 {k + 1} 层"

    # ---------------- 双向定位 ----------------
    def _locate_from(self, role, i, j):
        """轴位、冠状位窗格点选：其余窗格跳到覆盖该点的层。矢状位点选仍只跳转轴位。"""
        frame = self._canvases[role].current_geometry()
        if frame is not None:
            self._locate_point(frame, i, j, skip=role)

    def _locate_point(self, frame, i, j, *, skip, check_frame=True):
        if not self.sync_button.isChecked() or self._layout_mode == "single":
            return
        messages = []
        for role in ("sagittal", "axial"):
            if role == skip:
                continue
            canvas = self._canvases[role]
            target = self._volumes.get(role)
            if canvas.isHidden() or target is None or not target.slices:
                continue
            k = geometry.covering_slice(frame, i, j, target.slices, check_frame=check_frame)
            if k is None:
                frame_matches = geometry.same_frame if check_frame else geometry.same_spatial_frame
                messages.append(f"该点没有可验证的{PLANE_LABELS[role]}覆盖" if any(
                    frame_matches(frame, candidate) for candidate in target.slices
                ) else f"{PLANE_LABELS[role]}定位不可用 · 坐标系或几何待核对")
                continue
            messages.append(self._jump_linked_slice(role, k))
        if messages:
            self.statusBar().showMessage("；".join(messages), 4000)

    # ---------------- 派生冠状位（只查看） ----------------
    def _update_derived_button(self):
        vol = self._volumes.get("sagittal")
        ready = vol is not None and vol.grid is not None
        self.derived_button.setEnabled(ready)
        self.derived_button.setToolTip(
            "用当前矢状位序列重采样出冠状位，在独立窗口里查看。只查看，不能勾画或测量体积；再点一次关闭。"
            if ready else "打开原始矢状位序列后可用，且序列需要通过三维网格校验。")

    def _toggle_derived_coronal(self, _checked=False):
        window = self._derived_window
        if window is not None and window.isVisible():
            window.close()
            return
        vol = self._volumes.get("sagittal")
        if vol is None or vol.grid is None:
            self.statusBar().showMessage("当前矢状位序列没有可用的三维网格，无法生成派生冠状位", 6000)
            return
        if window is None:
            window = DerivedCoronalWindow(self)
            window.closed.connect(self._on_derived_closed)
            window.canvas.pixel_clicked.connect(self._locate_from_derived)
            self._derived_window = window
        self._start_derive(vol)

    def _start_derive(self, vol):
        window, canvas = self._derived_window, self._derived_window.canvas
        previous = canvas.current_geometry()
        if previous is not None:
            self._derived_position = float(previous.origin[1])
        self._derived_source = vol
        self._derive_requests += 1
        self._derive_pending = True
        window.set_volume(None)
        canvas.set_placeholder("正在由矢状位序列重采样生成派生冠状位…")
        self.derived_button.setChecked(True)
        window.show()
        window.raise_()
        if self._derive_worker is None:
            self._launch_derive_worker()
        else:
            self._derive_worker.requestInterruption()
        self.statusBar().showMessage("正在生成派生冠状位…")

    def _launch_derive_worker(self):
        worker = DeriveWorker(self._derived_source, self._derive_requests, self)
        self._derive_worker = worker
        worker.finished_ok.connect(self._on_derived_loaded)
        worker.failed.connect(self._on_derived_failed)
        self._start_thread(worker)

    @Slot(int, object)
    def _on_derived_loaded(self, request, derived):
        window = self._derived_window
        if self._closing or request != self._derive_requests or window is None or not window.isVisible():
            return
        self._derive_pending = False
        canvas = window.canvas
        window.set_volume(derived)
        position = self._derived_position
        if position is not None:
            distances = [abs(float(frame.origin[1]) - position) for frame in derived.slices]
            canvas.goto_slice(min(range(len(distances)), key=distances.__getitem__))
        self._update_derived_reference()
        self.statusBar().showMessage(f"已生成派生冠状位 · {derived.array.shape[0]} 层 · 仅查看", 6000)
        log.info("派生冠状位已生成：%d 层", derived.array.shape[0])

    @Slot(int, str)
    def _on_derived_failed(self, request, message):
        window = self._derived_window
        if self._closing or request != self._derive_requests or window is None or not window.isVisible():
            return
        self._derive_pending = False
        window.set_volume(None)
        window.canvas.set_placeholder("派生冠状位生成失败")
        window.canvas.setToolTip(message)
        self.statusBar().showMessage(f"派生冠状位生成失败 · {message}", 8000)
        log.error("派生冠状位生成失败：%s", message)

    @Slot()
    def _on_derived_closed(self):
        self._derive_requests += 1
        self._derive_pending = False
        if self._derive_worker is not None:
            self._derive_worker.requestInterruption()
        self._derived_source = None
        frame = self._derived_window.canvas.current_geometry()
        if frame is not None:
            self._derived_position = float(frame.origin[1])
        self._derived_window.set_volume(None)
        with QSignalBlocker(self.derived_button):
            self.derived_button.setChecked(False)

    def _sync_derived_window(self):
        """矢状位序列变化后，让打开着的派生窗口跟随新的矢状位序列。"""
        window = self._derived_window
        if window is None or not window.isVisible():
            return
        vol = self._volumes.get("sagittal")
        if vol is self._derived_source:
            return
        if vol is None or vol.grid is None:
            self._derive_requests += 1          # 作废还在进行的重采样
            if self._derive_worker is not None:
                self._derive_worker.requestInterruption()
            self._derive_pending = False
            self._derived_source = None
            frame = window.canvas.current_geometry()
            if frame is not None:
                self._derived_position = float(frame.origin[1])
            window.set_volume(None)
            window.canvas.set_placeholder("当前矢状位序列没有可用的三维网格，无法生成派生冠状位。")
            return
        self._start_derive(vol)

    def _update_derived_reference(self):
        """在派生窗口里标出主窗口当前矢状位、轴位层面的位置。"""
        window = self._derived_window
        if window is None or not window.isVisible() or not window.has_volume():
            return
        frame = window.canvas.current_geometry()
        lines = []
        if self.sync_button.isChecked() and self._layout_mode != "single" and frame is not None:
            for role in ("sagittal", "axial"):
                canvas = self._canvases[role]
                source = canvas.current_geometry()
                if canvas.isHidden() or source is None or not source.valid:
                    continue
                if (source.study_uid, source.frame_uid) != (frame.study_uid, frame.frame_uid):
                    continue
                line = geometry.reference_line(frame, source, check_frame=False)
                if line:
                    lines.append(line)
        window.canvas.set_reference_lines(lines)

    def _locate_from_derived(self, i, j):
        window = self._derived_window
        frame = window.canvas.current_geometry() if window is not None else None
        if frame is not None:
            self._locate_point(frame, i, j, skip="derived", check_frame=False)

    def _locate_derived_from_sagittal(self, i, j):
        window = self._derived_window
        if (window is None or not window.isVisible() or not window.has_volume()
                or not self.sync_button.isChecked() or self._layout_mode == "single"):
            return
        source = self._canvases["sagittal"].current_geometry()
        derived = window.volume
        if source is None or (source.study_uid, source.frame_uid) != (
                derived.slices[0].study_uid, derived.slices[0].frame_uid):
            return
        k = geometry.covering_slice(source, i, j, derived.slices, check_frame=False)
        if k is not None:
            window.canvas.goto_slice(k)

    # ---------------- 线段 / 角度 / 折线测量 ----------------
    _MEASURE_PALETTE = {
        "line": ("线段", "点两个端点，或按住左键拖画。"),
        "angle": ("三点角", "依次点起点、顶点、终点。"),
        "polyline": ("折线", "依次点各转折点，按回车或双击结束。"),
        "open_angle": ("开放角", "每条线点两个端点，测两线延长后的夹角。"),
        "cobb": ("Cobb 角", "沿上下终板各点两个端点；按 Weasis 的两线夹角口径。"),
        "four_point_angle": ("中点连线角", "依次画 4 条短线（每条点 2 次），前两条和后两条各连中点，再量两条中线的夹角。"),
    }

    def _build_measure_tools(self):
        panel = QFrame()
        panel.setObjectName("geometryToolsPanel")
        panel.setAccessibleName("几何测量工具")
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(11, 9, 11, 9)
        layout.setSpacing(6)
        title = QLabel("测量工具")
        title.setObjectName("geometryToolsTitle")
        layout.addWidget(title)
        self.measure_buttons = {}
        tools = QGridLayout()
        tools.setSpacing(5)
        for index, (tool, (label, guide)) in enumerate(self._MEASURE_PALETTE.items()):
            row, column = divmod(index, 3)
            button = QToolButton()
            button.setProperty("role", "geometryTool")
            button.setText(label)
            button.setAccessibleName(f"{label}测量")
            axis_tip = "\n取第二个端点时按住 Shift，将当前线段锁为影像水平或竖直。"
            button.setToolTip(guide + (axis_tip if tool in ANGLE_TOOLS or tool == "line" else ""))
            button.setIcon(ui_icon(f"measure-{tool}", color="#0F7779", size=24))
            button.setIconSize(QSize(22, 22))
            button.setToolButtonStyle(Qt.ToolButtonTextUnderIcon)
            button.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
            button.setCheckable(True)
            button.clicked.connect(lambda _checked, tool=tool: self._set_measure_tool(tool))
            tools.addWidget(button, row, column)
            tools.setColumnStretch(column, 1)
            self.measure_buttons[tool] = button
        layout.addLayout(tools)
        self.measure_hint = QLabel()
        self.measure_hint.setObjectName("geometryToolsHint")
        self.measure_hint.setWordWrap(True)
        self.measure_hint.setMinimumHeight(30)
        layout.addWidget(self.measure_hint)
        history = QHBoxLayout()
        history.setSpacing(5)
        self.measure_undo_button = QPushButton(ui_icon("measure-undo"), "撤销")
        self.measure_undo_button.setToolTip("撤销当前层上一步测量操作（Ctrl+Z）。")
        self.measure_undo_button.clicked.connect(lambda: self.canvas.undo_measure())
        self.measure_redo_button = QPushButton(ui_icon("measure-redo"), "恢复")
        self.measure_redo_button.setToolTip("恢复当前层刚撤销的操作（Ctrl+Y 或 Ctrl+Shift+Z）。")
        self.measure_redo_button.clicked.connect(self._redo_measure)
        self.measure_clear_button = QPushButton(ui_icon("measure-clear"), "清空本层")
        self.measure_clear_button.setToolTip("清空当前窗、当前层的线段和角度等测量，可撤销。不会清除结果表、ROI 或体积勾画。")
        self.measure_clear_button.clicked.connect(lambda: self.canvas.clear_measurements())
        for button in (self.measure_undo_button, self.measure_redo_button, self.measure_clear_button):
            history.addWidget(button, 1)
        layout.addLayout(history)
        actions = QHBoxLayout()
        actions.setSpacing(5)
        self.measure_exit_button = QPushButton(ui_icon("measure-exit"), "退出测量")
        self.measure_exit_button.setToolTip("退出测量，恢复浏览。已画的测量会暂时隐藏。")
        self.measure_exit_button.clicked.connect(lambda: self._set_measure_tool(None))
        self.measure_record_button = QPushButton(ui_icon("measure-record"), "记入结果表")
        self.measure_record_button.setToolTip("把选中的或刚完成的测量记入结果表（Ctrl+M）。")
        self.measure_record_button.clicked.connect(self._measure_to_results)
        actions.addWidget(self.measure_exit_button, 1)
        actions.addWidget(self.measure_record_button, 1)
        layout.addLayout(actions)
        return panel

    def _sync_measure_tools(self):
        tool = self.canvas.measure_tool()
        has_image = self._vol is not None and self._vol.array is not None
        for kind, button in self.measure_buttons.items():
            button.setEnabled(has_image)
            button.setChecked(kind == tool)
        if tool:
            label, guide = self._MEASURE_PALETTE[tool]
            hint = f"{label}：{guide}"
            if tool in ANGLE_TOOLS:
                hint += " Shift 锁定当前边为水平或竖直。"
        else:
            hint = "选一个工具，再在影像上取点。" if has_image else "打开影像后，可测距离和角度。"
        self.measure_hint.setText(hint)
        self.measure_undo_button.setEnabled(bool(tool and self.canvas.can_undo_measure()))
        self.measure_redo_button.setEnabled(bool(tool and self.canvas.can_redo_measure()))
        self.measure_clear_button.setEnabled(bool(tool and self.canvas.can_clear_measure()))
        self.measure_exit_button.setEnabled(tool is not None)
        self.measure_record_button.setEnabled(bool(has_image and tool and self.canvas.measurement_spacing() is not None
                                                   and self.canvas.current_measurement() is not None))

    def _set_measure_tool(self, tool):
        tool = tool or None
        if tool is not None:
            if self.roi_button.isChecked():
                self.roi_button.setChecked(False)      # 取点操作与 ROI 互斥
            self._canvases["sagittal"].finish_stroke()
            with QSignalBlocker(self.measurement_panel.tools["browse"]):
                self.measurement_panel.tools["browse"].setChecked(True)
            for canvas in self._canvases.values():
                canvas.set_edit_tool("browse")         # 测量时左键用于取点，不用来勾画
        for canvas in self._canvases.values():
            canvas.set_measure_tool(tool)
        self._sync_undo_state()
        if tool is not None:
            self.statusBar().showMessage(self.measure_hint.text(), 10000)

    def _measurement_record(self):
        """把当前窗格选中的（或最后完成的）一条测量整理成结果表的一行。"""
        canvas, vol = self.canvas, self._vol
        item = canvas.current_measurement()
        if item is None or vol is None or vol.array is None:
            return None
        spacing = canvas.measurement_spacing()
        if spacing is None:
            return None
        values = measure_values(item["kind"], item["points"], spacing)
        return {
            "patient": (self._patient or {}).get("patient_name", ""),
            "patient_id": vol.meta.get("patient_id", ""),
            "study_date": vol.meta.get("study_date", ""),
            "series": vol.meta.get("series_description", ""),
            "series_uid": vol.meta.get("series_uid", ""),
            "sop_uid": item["sop_uid"],
            "plane": vol.plane,
            "plane_label": PLANE_LABELS.get(vol.plane, vol.plane),
            "slice": item["slice_index"] + 1,
            "source": f"{values['kind']}测量（{len(item['points'])} 点）",
            "measure_kind": values["kind"],
            "length_mm": values["length_mm"],
            "angle_deg": values["angle_deg"],
            "points": [[float(i), float(j)] for i, j in item["points"]],
            "pixel_spacing_mm": [float(spacing[0]), float(spacing[1])],
        }

    # ---------------- 匿名显示 ----------------
    def _patient_label(self, patient):
        return "匿名患者" if self._anonymized else (patient or {}).get("display_name", "")

    _HIDDEN_META = IDENTITY_KEYS

    def _meta_value(self, key, value):
        return "已隐藏（匿名显示）" if self._anonymized and key in self._HIDDEN_META else str(value)

    def _set_anonymized(self, enabled, *, notify=True):
        enabled = bool(enabled)
        changed = enabled != self._anonymized
        self._anonymized = enabled
        self.statusBar().set_anonymized(enabled)
        with QSignalBlocker(self.anon_button):
            self.anon_button.setChecked(enabled)
        self.setWindowTitle("重吸收阅片器 DicomReader · 匿名显示" if enabled else "重吸收阅片器 DicomReader")
        self._apply_anonymize()
        if self._vol is not None:
            self._fill_metadata(self._vol)
        self.privacy_notice.setVisible(enabled)
        if notify:
            self.statusBar().showMessage("匿名显示已开启。分享前请检查影像内的烧录文字。"
                                        if enabled else "匿名显示已关闭。", 6000)
        if changed and notify:
            log.info("匿名显示%s", "开启" if enabled else "关闭")

    def _apply_anonymize(self):
        self.root_edit.set_anonymized(self._anonymized)
        self.search_edit.set_anonymized(self._anonymized)
        for item in self._patient_items:
            label = self._patient_label(item.data(0, ROLE_DATA) or {})
            item.setText(0, label)
            item.setToolTip(0, self._patient_tooltip(item))
            for exam_index in range(item.childCount()):
                exam = item.child(exam_index)
                pending = [exam]
                while pending:
                    child = pending.pop()
                    original = child.data(0, ROLE_DISPLAY)
                    if original is not None:
                        label = f"{child.text(1) or '影像'}序列" if self._anonymized else original
                        child.setText(0, label)
                        child.setToolTip(0, label)
                    pending.extend(child.child(index) for index in range(child.childCount()))
        for index, (name, folder) in enumerate(self._folder_items.items(), 1):
            folder.setText(0, f"患者分组 {index}" if self._anonymized else name)
        for canvas in self._canvases.values():
            canvas.set_anonymized(self._anonymized)
        if self._derived_window is not None:
            self._derived_window.canvas.set_anonymized(self._anonymized)
        self.measurement_panel.set_anonymized(self._anonymized)
        from app.roi_dialog import HistogramDialog, ResultsWindow
        for widget in self.findChildren(QWidget):
            if isinstance(widget, (HistogramDialog, ResultsWindow)):
                widget.set_anonymized(self._anonymized)
        # 匿名显示改写了病人提示文字：补回 AI 标记，并让还开着的完成弹窗改用匿名称呼。
        self._sync_ai_markers()
        if self._ai_done_box is not None and self._ai_done_box.isVisible() and self._ai_done_job is not None:
            self._ai_done_box.setText(self._ai_done_text(self._ai_done_job))

    def _save_screenshot(self):
        from datetime import datetime
        from PySide6.QtWidgets import QCheckBox, QDialog, QDialogButtonBox, QFormLayout
        from app.screenshots import capture_screenshot
        dialog = QDialog(self)
        dialog.setWindowTitle("保存截图")
        form = QFormLayout(dialog)
        target = QComboBox()
        target.setObjectName("screenshotTarget")
        target.addItem("当前窗格", "active")
        target.addItem("并排阅片区", "review")
        target.addItem("整个阅片窗口", "window")
        anonymous = QCheckBox("匿名显示后截图")
        anonymous.setObjectName("screenshotAnonymized")
        anonymous.setChecked(True)
        warning = QLabel(NOTICE)
        warning.setWordWrap(True)
        form.addRow("范围", target)
        form.addRow(anonymous)
        form.addRow(warning)
        buttons = QDialogButtonBox(QDialogButtonBox.Save | QDialogButtonBox.Cancel)
        buttons.button(QDialogButtonBox.Save).setText("选择保存位置…")
        buttons.button(QDialogButtonBox.Cancel).setText("取消")
        buttons.accepted.connect(dialog.accept)
        buttons.rejected.connect(dialog.reject)
        form.addRow(buttons)
        if dialog.exec() != QDialog.Accepted:
            return
        path, _ = QFileDialog.getSaveFileName(
            self, "保存 PNG 截图", f"DicomReader_{datetime.now():%Y%m%d_%H%M%S}.png", "PNG 图片 (*.png)")
        if not path:
            return
        if not path.lower().endswith(".png"):
            path += ".png"
        try:
            capture_screenshot(self, path, target=target.currentData(), anonymized=anonymous.isChecked())
        except (OSError, ValueError, RuntimeError) as exc:
            QMessageBox.warning(self, "截图未保存", str(exc))
            return
        self.statusBar().showMessage("PNG 截图已保存。分享前请检查影像内的文字。", 8000)

    # ---------------- 运行日志 ----------------
    def _open_log_folder(self):
        from app.logging_setup import open_log_folder
        open_log_folder(self)

    def _fill_metadata(self, vol):
        geo = vol.geometry
        rows = [
            ("姓名", vol.meta.get("patient_name", "")),
            ("PatientID", vol.meta.get("patient_id", "")),
            ("性别 / 出生", f"{vol.meta.get('patient_sex', '')} / {vol.meta.get('patient_birth_date', '')}"),
            ("检查日期", vol.meta.get("study_date", "")),
            ("序列描述", vol.meta.get("series_description", "")),
            ("协议名", vol.meta.get("protocol_name", "")),
            ("SeriesInstanceUID", vol.meta.get("series_uid", "")),
            ("StudyInstanceUID", vol.meta.get("study_uid", "")),
            ("设备", f"{vol.meta.get('manufacturer', '')} {vol.meta.get('manufacturer_model', '')} "
                    f"{vol.meta.get('magnetic_field_strength', '')}T"),
            ("平面 / 朝向数", f"{vol.plane} / {'多朝向' if vol.multi_orientation else '单一'}"),
            ("形状 (K,J,I)", " × ".join(str(x) for x in vol.array.shape)),
            ("像素间距 (行×列)", f"{geo.get('pixel_spacing_row_mm')} × {geo.get('pixel_spacing_col_mm')} mm"),
            ("层厚 t", f"{geo.get('slice_thickness_t_mm')} mm"),
            ("层间距（源元数据）", f"{geo.get('spacing_between_slices_mm')} mm  [{geo.get('spacing_source') or '未定'}]"),
            ("实际层中心距", (f"{vol.grid.step_mm:.4f} mm" if vol.grid is not None else "待核对")),
            ("FrameOfReferenceUID", vol.meta.get("frame_uid", "")),
            ("文件数 / 损坏修复", f"{vol.repair.n_total} / {vol.repair.n_broken}"),
            ("序列目录", vol.series_dir),
        ]
        self.meta_table.setRowCount(len(rows))
        for i, (key, value) in enumerate(rows):
            for col, text in enumerate((key, self._meta_value(key, value))):
                item = QTableWidgetItem(text)
                item.setToolTip(text)
                self.meta_table.setItem(i, col, item)

    def _copy_metadata(self):
        if self._vol is None:
            return
        lines = []
        for row in range(self.meta_table.rowCount()):
            key = self.meta_table.item(row, 0).text()
            value = self.meta_table.item(row, 1).text()
            lines.append(f"{key}: {value}")
        QApplication.clipboard().setText("\n".join(lines))
        self.statusBar().showMessage("元数据已复制到剪贴板")

    # ---------------- 导出 ----------------
    def _export_current(self):
        if self._vol is None or self._vol.array is None:
            return
        from PySide6.QtWidgets import QCheckBox, QDialog, QDialogButtonBox, QFormLayout, QRadioButton
        from spine_reader.export import default_export_dir, export_series

        vol = self._vol
        default_prefix = vol.plane if vol.plane in ("sagittal", "axial") else "series"
        default_dir = default_export_dir(vol.meta.get("patient_id", ""), vol.meta.get("study_date", ""))

        dialog = QDialog(self)
        dialog.setObjectName("exportDialog")
        dialog.setWindowTitle("导出当前序列")
        dialog.setMinimumWidth(548)
        layout = QVBoxLayout(dialog)
        layout.setContentsMargins(18, 16, 18, 16)
        layout.setSpacing(9)

        plane_label = PLANE_LABELS.get(vol.plane, "影像")
        description = vol.meta.get("series_description") or "未命名序列"
        heading = QLabel(f"{plane_label} · {description} · {vol.array.shape[0]} 层")
        heading.setTextFormat(Qt.PlainText)
        heading.setWordWrap(True)
        heading.setObjectName("panelHeader")
        layout.addWidget(heading)

        preview = QRadioButton("保存一张 PNG 预览（普通查看）")
        preview.setChecked(True)
        layout.addWidget(preview)
        help_text = QLabel("取序列的中间一层，可用系统照片直接打开。")
        help_text.setProperty("tone", "muted")
        help_text.setWordWrap(True)
        layout.addWidget(help_text)

        research = QRadioButton("导出整组切片（科研分析）")
        layout.addWidget(research)
        options = QWidget()
        form = QFormLayout(options)
        form.setContentsMargins(14, 0, 0, 4)
        prefix_edit = QLineEdit(default_prefix)
        prefix_edit.setToolTip("整组切片的文件名开头。使用默认名称可兼容现有分析脚本。")
        form.addRow("文件名前缀", prefix_edit)
        chk_nrrd = QCheckBox("三维影像（.nrrd，供 3D Slicer 或 DHV Runner 使用）")
        chk_nrrd.setChecked(vol.grid is not None)
        chk_nrrd.setEnabled(vol.grid is not None)
        chk_nrrd.setToolTip("将整组切片保存成一个文件，可在 3D Slicer 中打开或供 DHV Runner 读取。")
        form.addRow(chk_nrrd)
        if vol.grid is None:
            grid_note = QLabel("此序列无法作为单一三维网格导出。请选择下方的逐层格式。")
            grid_note.setProperty("tone", "muted")
            grid_note.setWordWrap(True)
            form.addRow(grid_note)
        chk_npy = QCheckBox("逐层像素和位置（.npy + .json，供模型或脚本使用）")
        chk_npy.setChecked(True)
        chk_npy.setToolTip("分别保存像素和每层的位置。把两个文件放在同一文件夹，供 SpineScan 等程序读取。")
        form.addRow(chk_npy)
        chk_png = QCheckBox("同时保存一张 PNG 预览")
        chk_png.setChecked(True)
        chk_png.setToolTip("附带中间层的普通图片，可直接用照片查看器打开。")
        form.addRow(chk_png)
        layout.addWidget(options)

        out_edit = QLineEdit(str(default_dir))
        out_edit.setCursorPosition(0)
        out_edit.setToolTip(str(default_dir))
        out_browse = QPushButton("选择文件夹…")
        out_row = QWidget()
        out_row_layout = QHBoxLayout(out_row)
        out_row_layout.setContentsMargins(0, 0, 0, 0)
        out_row_layout.addWidget(out_edit)
        out_row_layout.addWidget(out_browse)
        destination = QFormLayout()
        destination.addRow("保存文件夹", out_row)
        layout.addLayout(destination)

        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        export_button = buttons.button(QDialogButtonBox.Ok)
        export_button.setText("导出")
        export_button.setProperty("role", "primary")
        buttons.button(QDialogButtonBox.Cancel).setText("取消")
        buttons.rejected.connect(dialog.reject)
        layout.addWidget(buttons)

        def browse():
            path = QFileDialog.getExistingDirectory(dialog, "选择保存文件夹", out_edit.text())
            if path:
                out_edit.setText(path)
                out_edit.setCursorPosition(0)

        def update_export_button():
            has_selection = preview.isChecked() or chk_nrrd.isChecked() or chk_npy.isChecked()
            export_button.setEnabled(has_selection and bool(out_edit.text().strip()))
            export_button.setToolTip("" if has_selection else "请选择一种整组切片格式。")

        def toggle_options(show):
            options.setVisible(show)
            update_export_button()
            dialog.adjustSize()

        written = {}

        def run_export():
            formats = ["png"]
            if research.isChecked():
                formats = ["meta"]
                if chk_nrrd.isChecked():
                    formats.append("nrrd")
                if chk_npy.isChecked():
                    formats.extend(("npy", "json"))
                if chk_png.isChecked():
                    formats.append("png")
            try:
                written.update(export_series(
                    vol, prefix_edit.text().strip() or default_prefix,
                    out_dir=out_edit.text().strip(), formats=tuple(formats)))
            except Exception as exc:  # noqa: BLE001
                QMessageBox.critical(dialog, "导出失败", str(exc))
                return
            dialog.accept()

        out_browse.clicked.connect(browse)
        out_edit.textChanged.connect(out_edit.setToolTip)
        out_edit.textChanged.connect(update_export_button)
        chk_nrrd.toggled.connect(update_export_button)
        chk_npy.toggled.connect(update_export_button)
        research.toggled.connect(toggle_options)
        options.hide()
        buttons.accepted.connect(run_export)
        if dialog.exec() != QDialog.Accepted:
            return

        filenames = [Path(path).name for key, value in written.items() if key != "nrrd_skipped"
                     for path in (value if isinstance(value, list) else [value])]
        output_dir = out_edit.text().strip()
        details = "\n".join([output_dir, "", *filenames])
        QMessageBox.information(self, "导出完成", details)
        self.statusBar().showMessage(f"已导出到 {output_dir}")
        log.info("已导出当前序列，格式：%s", "+".join(formats))
