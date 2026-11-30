# -*- coding: utf-8 -*-
"""Spinodyne 服务器连接设置弹窗、AI 14 项定量指标展示弹窗与后台推理线程。"""
from __future__ import annotations

from pathlib import Path

from app.privacy import PrivacyLabel

from PySide6.QtCore import QSignalBlocker, Qt, QThread, QUrl, Signal
from PySide6.QtGui import QDesktopServices, QPixmap
from PySide6.QtWidgets import (
    QComboBox, QDialog, QDialogButtonBox, QFileDialog, QFormLayout, QHBoxLayout, QHeaderView, QLabel,
    QLineEdit, QMessageBox, QPushButton, QSizePolicy, QSpinBox, QSplitter, QTableWidget,
    QTableWidgetItem, QTabWidget, QVBoxLayout, QWidget,
)

from spine_reader.config import save_spinodyne_settings, spinodyne_settings
from spine_reader.exam_series import is_original_sagittal_t2
from spine_reader.load import load_series
from spine_reader.spinodyne import (
    SpinodyneCache, SpinodyneCachedResult, SpinodyneClient, extract_disc_dhi,
)


class SpinodyneWorker(QThread):
    """后台调用远程 Spinodyne 推理，不冻结阅片器主界面。"""

    progress = Signal(str)
    finished_ok = Signal(object)   # SpinodyneCachedResult
    failed = Signal(str)
    skipped = Signal(str)

    def __init__(
        self,
        vol,
        *,
        cache: SpinodyneCache | None = None,
        client: SpinodyneClient | None = None,
        source: dict | None = None,
        skip_cached: bool = False,
        parent=None,
    ):
        super().__init__(parent)
        self._vol = vol
        self._source = dict(source) if source is not None else None
        self._skip_cached = skip_cached
        self._cache = cache if cache is not None else SpinodyneCache()
        self._client = client if client is not None else SpinodyneClient()

    def _check_interruption(self):
        if self.isInterruptionRequested():
            raise InterruptedError("已取消推理")

    def _prepare_volume(self):
        self._check_interruption()
        vol = self._vol
        if self._source is not None:
            for key in ("series_dir", "study_uid", "series_uid"):
                value = self._source.get(key)
                if not isinstance(value, str) or not value.strip():
                    raise ValueError("批量任务缺少原始序列目录或检查、序列 UID")
            if vol is None:
                self.progress.emit("正在读取原始矢状位 T2…")
                vol = load_series(self._source["series_dir"])
            self._check_interruption()
            if any(vol.meta.get(key) != self._source[key]
                   for key in ("study_uid", "series_uid")):
                raise ValueError("加载的检查或序列 UID 与批量任务来源不一致")
            if not is_original_sagittal_t2(vol):
                raise ValueError("Spinodyne 仅支持原始矢状位 T2 序列")
            if (vol.grid is None or vol.array.ndim != 3
                    or any(size <= 0 for size in vol.array.shape)):
                raise ValueError(vol.grid_error or "原始矢状位 T2 缺少有效三维网格")
        if vol is None:
            raise ValueError("没有待推理的原始矢状位 T2 序列")
        self._check_interruption()
        return vol

    def run(self):
        try:
            vol = self._prepare_volume()
            if self._skip_cached:
                cached = self._cache.get(vol)
                self._check_interruption()
                if cached is not None:
                    self.skipped.emit("已有本地 AI 结果")
                    return
            result = self._client.run_volume(
                vol,
                cache=self._cache,
                progress_callback=lambda msg: self.progress.emit(msg),
                should_cancel=self.isInterruptionRequested,
            )
            if not self.isInterruptionRequested():
                self.finished_ok.emit(result)
        except InterruptedError as exc:
            self.failed.emit(str(exc))
        except Exception as exc:  # noqa: BLE001
            if not self.isInterruptionRequested():
                self.failed.emit(str(exc))


class SpinodyneSettingsDialog(QDialog):
    """配置 SSH 隧道地址、访问 Token 与 AI 原始结果独立保存目录，并提供一键测试连通性。"""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Spinodyne AI 设置")
        self.setMinimumWidth(520)
        cfg = spinodyne_settings()

        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 14, 16, 14)
        layout.setSpacing(10)

        hint = QLabel(
            "请先在 Future Terminal「隧道」中开启本地转发：\n"
            "本地 127.0.0.1:25025 → 远程 127.0.0.1:25025，再填写服务器访问 Token。\n"
            "AI 原始标注与指标会独立保存在下方指定目录，不会混入医生正式测量总表。"
        )
        hint.setProperty("tone", "muted")
        hint.setWordWrap(True)
        layout.addWidget(hint)

        form = QFormLayout()
        form.setVerticalSpacing(8)
        self.url_edit = QLineEdit(cfg["base_url"])
        self.url_edit.setPlaceholderText("http://127.0.0.1:25025")
        self.token_edit = QLineEdit(cfg["token"])
        self.token_edit.setPlaceholderText("服务器 ~/spinodyne/api_token.txt 中的密钥")
        self.token_edit.setEchoMode(QLineEdit.PasswordEchoOnEdit)
        self.timeout_spin = QSpinBox()
        self.timeout_spin.setRange(60, 3600)
        self.timeout_spin.setSingleStep(60)
        self.timeout_spin.setSuffix(" 秒")
        self.timeout_spin.setValue(int(cfg["timeout_sec"]))

        self.cache_edit = QLineEdit(cfg["cache_root"])
        self.cache_edit.setToolTip(cfg["cache_root"])
        self.cache_edit.textChanged.connect(self.cache_edit.setToolTip)
        cache_browse = QPushButton("浏览…")
        cache_browse.clicked.connect(self._browse_cache_dir)
        cache_row = QWidget()
        cache_row_layout = QHBoxLayout(cache_row)
        cache_row_layout.setContentsMargins(0, 0, 0, 0)
        cache_row_layout.setSpacing(6)
        cache_row_layout.addWidget(self.cache_edit, 1)
        cache_row_layout.addWidget(cache_browse)

        self.dhi_combo = QComboBox()
        self.dhi_combo.addItem("原始算法：DH / 上下椎体均高", "original")
        self.dhi_combo.addItem("骨性四角点法：(a + c) / (n + o)", "four_corner")
        dhi_idx = self.dhi_combo.findData(cfg.get("dhi_method", "original"))
        self.dhi_combo.setCurrentIndex(max(0, dhi_idx))
        self.dhi_combo.setToolTip(
            "选择椎间盘高度指数 (DHI) 的默认计算方式。\n"
            "服务器会同时计算并保存两种算法结果，你在「AI 指标」窗口中也可随时无损切换对比。"
        )

        form.addRow("服务地址", self.url_edit)
        form.addRow("访问 Token", self.token_edit)
        form.addRow("AI 结果目录", cache_row)
        form.addRow("默认 DHI 算法", self.dhi_combo)
        form.addRow("超时上限", self.timeout_spin)
        layout.addLayout(form)

        test_row = QHBoxLayout()
        self.test_btn = QPushButton("测试连接")
        self.test_btn.clicked.connect(self._test_connection)
        self.test_status = QLabel("")
        self.test_status.setWordWrap(True)
        test_row.addWidget(self.test_btn)
        test_row.addWidget(self.test_status, 1)
        layout.addLayout(test_row)

        buttons = QDialogButtonBox(QDialogButtonBox.Save | QDialogButtonBox.Cancel)
        buttons.button(QDialogButtonBox.Save).setText("保存")
        buttons.button(QDialogButtonBox.Save).setProperty("role", "primary")
        buttons.button(QDialogButtonBox.Cancel).setText("取消")
        buttons.accepted.connect(self._save)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def _browse_cache_dir(self):
        folder = QFileDialog.getExistingDirectory(
            self, "选择 Spinodyne AI 结果保存目录", self.cache_edit.text().strip()
        )
        if folder:
            self.cache_edit.setText(folder)

    def _test_connection(self):
        client = SpinodyneClient(
            base_url=self.url_edit.text().strip(),
            token=self.token_edit.text().strip(),
        )
        try:
            info = client.health()
        except Exception as exc:  # noqa: BLE001
            self.test_status.setStyleSheet("color:#b91c1c;")
            self.test_status.setText(f"连接失败：{exc}")
            return
        gpu = info.get("gpu") or info.get("device") or "就绪"
        self.test_status.setStyleSheet("color:#15803d;")
        self.test_status.setText(f"连接成功（{gpu}）")

    def _save(self):
        cache_dir = self.cache_edit.text().strip()
        if cache_dir:
            try:
                Path(cache_dir).mkdir(parents=True, exist_ok=True)
            except OSError as exc:
                QMessageBox.warning(self, "目录无效", f"无法创建 AI 结果目录：{exc}")
                return
        try:
            save_spinodyne_settings(
                base_url=self.url_edit.text().strip(),
                token=self.token_edit.text().strip(),
                timeout_sec=self.timeout_spin.value(),
                cache_root=cache_dir,
                dhi_method=self.dhi_combo.currentData() or "original",
            )
        except Exception as exc:  # noqa: BLE001
            QMessageBox.warning(self, "保存失败", str(exc))
            return
        self.accept()


def _fmt(val, suffix: str = "") -> str:
    if val is None or val == "":
        return "—"
    if isinstance(val, float):
        return f"{val:.2f}{suffix}"
    return f"{val}{suffix}"


def _fmt_dhi(val) -> str:
    if val is None or val == "":
        return "—"
    if isinstance(val, (int, float)):
        return f"{float(val):.4f}"
    return str(val)


def _make_table(headers: list[str], rows: list[list[str]]) -> QTableWidget:
    table = QTableWidget(len(rows), len(headers))
    table.setHorizontalHeaderLabels(headers)
    table.setAlternatingRowColors(True)
    table.setEditTriggers(QTableWidget.NoEditTriggers)
    table.setSelectionBehavior(QTableWidget.SelectRows)
    table.setSelectionMode(QTableWidget.SingleSelection)
    table.verticalHeader().setVisible(False)
    for r, row in enumerate(rows):
        for c, val in enumerate(row):
            item = QTableWidgetItem(str(val))
            item.setTextAlignment(Qt.AlignCenter if c > 0 else Qt.AlignLeft | Qt.AlignVCenter)
            table.setItem(r, c, item)
    header = table.horizontalHeader()
    header.setSectionResizeMode(QHeaderView.Stretch)
    return table


class _PreviewPane(QWidget):
    """右侧单指标标注图实时预览区，支持同节段多图切换与系统大图查看。"""

    def __init__(self, parent=None):
        super().__init__(parent)
        self._pixmap: QPixmap | None = None
        self._current_path: Path | None = None
        self._options: list[tuple[str, Path | None]] = []

        layout = QVBoxLayout(self)
        layout.setContentsMargins(6, 0, 0, 0)
        layout.setSpacing(6)

        head = QHBoxLayout()
        self.title_label = QLabel("点击左侧任意指标查看具体测量标注线")
        self.title_label.setProperty("role", "section")
        self.title_label.setWordWrap(True)
        head.addWidget(self.title_label, 1)
        layout.addLayout(head)

        self.switcher_row = QHBoxLayout()
        self.switcher_row.setSpacing(6)
        self._switch_buttons: list[QPushButton] = []
        layout.addLayout(self.switcher_row)

        self.image_label = QLabel("选中左侧任意行（如 SS / LL / 突出深度 / 某节段椎间盘或椎体），\n这里会显示 Spinodyne 官方测量标注线图。")
        self.image_label.setAlignment(Qt.AlignCenter)
        self.image_label.setWordWrap(True)
        self.image_label.setMinimumSize(360, 340)
        self.image_label.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.image_label.setStyleSheet(
            "background:#0c131d; color:#9eb0c4; border:1px solid #263446; border-radius:6px; padding:8px;"
        )
        layout.addWidget(self.image_label, 1)

        foot = QHBoxLayout()
        self.path_label = PrivacyLabel("")
        self.path_label.setProperty("tone", "muted")
        self.open_img_btn = QPushButton("系统大图打开")
        self.open_img_btn.setEnabled(False)
        self.open_img_btn.clicked.connect(self._open_external)
        foot.addWidget(self.path_label, 1)
        foot.addWidget(self.open_img_btn)
        layout.addLayout(foot)

    def show_options(self, title: str, options: list[tuple[str, Path | None]]):
        self.title_label.setText(title)
        while self.switcher_row.count():
            item = self.switcher_row.takeAt(0)
            if item.widget():
                item.widget().deleteLater()
        self._switch_buttons.clear()
        self._options = options
        if len(options) > 1:
            for idx, (label, path) in enumerate(options):
                btn = QPushButton(label)
                btn.setCheckable(True)
                btn.setEnabled(path is not None and path.is_file())
                btn.clicked.connect(lambda _c=False, i=idx: self._select_option(i))
                self.switcher_row.addWidget(btn)
                self._switch_buttons.append(btn)
            self.switcher_row.addStretch(1)
        first_valid = next((i for i, (_, p) in enumerate(options) if p is not None and p.is_file()), 0)
        self._select_option(first_valid)

    def _select_option(self, idx: int):
        for i, btn in enumerate(self._switch_buttons):
            btn.setChecked(i == idx)
        if not self._options or not (0 <= idx < len(self._options)):
            self._set_image(None, "该项无对应标注图。")
            return
        label, path = self._options[idx]
        if path is None or not path.is_file():
            self._set_image(
                None,
                f"本地缓存暂无「{label}」标注图。\n"
                "（请确认服务器 API 已升级支持 previews.zip，或对该病例重新运行一次 AI 预勾画。）",
            )
            return
        self._set_image(path, "")

    def _set_image(self, path: Path | None, placeholder: str):
        self._current_path = path
        if path is None:
            self._pixmap = None
            self.image_label.setPixmap(QPixmap())
            self.image_label.setText(placeholder)
            self.path_label.setText("")
            self.open_img_btn.setEnabled(False)
            return
        pm = QPixmap(str(path))
        if pm.isNull():
            self._pixmap = None
            self.image_label.setText(f"标注图读取失败：{path.name}")
            self.open_img_btn.setEnabled(False)
            return
        self._pixmap = pm
        self.path_label.setText(path.name)
        self.open_img_btn.setEnabled(True)
        self._rescale()

    def _rescale(self):
        if self._pixmap is None or self._pixmap.isNull():
            return
        avail = self.image_label.contentsRect().size()
        if avail.width() > 20 and avail.height() > 20:
            scaled = self._pixmap.scaled(avail, Qt.KeepAspectRatio, Qt.SmoothTransformation)
            self.image_label.setPixmap(scaled)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._rescale()

    def _open_external(self):
        if self._current_path and self._current_path.is_file():
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(self._current_path.resolve())))


class SpinodyneMetricsDialog(QDialog):
    """非模态悬浮窗：展示 AI 原始指标，点选任意指标可在右侧实时查看具体测量标注线图，不阻塞主阅片窗。"""

    def __init__(self, cached: SpinodyneCachedResult, parent=None):
        super().__init__(parent)
        self.setWindowFlags(self.windowFlags() | Qt.Window)
        self.setModal(False)
        self.setWindowTitle("Spinodyne AI 原始结果与单指标标注线")
        self.resize(1100, 640)
        self._cached = cached
        self._root_layout = QVBoxLayout(self)
        self._root_layout.setContentsMargins(14, 12, 14, 12)
        self._root_layout.setSpacing(8)

        top_row = QHBoxLayout()
        top_row.setSpacing(12)
        self._summary_label = PrivacyLabel()
        self._summary_label.setWordWrap(True)
        top_row.addWidget(self._summary_label, 1)

        dhi_box = QHBoxLayout()
        dhi_box.setSpacing(6)
        dhi_label = QLabel("DHI 公式：")
        dhi_label.setProperty("role", "section")
        self.dhi_mode_combo = QComboBox()
        self.dhi_mode_combo.addItem("原始算法：DH / 均高", "original")
        self.dhi_mode_combo.addItem("四角点法：(a+c)/(n+o)", "four_corner")
        self.dhi_mode_combo.addItem("双算法并列对比", "both")
        init_method = spinodyne_settings().get("dhi_method", "original")
        with QSignalBlocker(self.dhi_mode_combo):
            self.dhi_mode_combo.setCurrentIndex(max(0, self.dhi_mode_combo.findData(init_method)))
        self.dhi_mode_combo.setToolTip(
            "即时切换椎间盘高度指数 (DHI) 的计算与展示方式：\n"
            "• 原始算法：DHI = DH / mean(上位椎体均高, 下位椎体均高)\n"
            "• 四角点法：DHI = (a + c) / (n + o)，其中 a=前缘高, c=后缘高, n=上位下终板深, o=下位上终板深\n"
            "• 双算法并列对比：同一表格并列展示两种 DHI"
        )
        self.dhi_mode_combo.currentIndexChanged.connect(self._on_dhi_mode_changed)
        dhi_box.addWidget(dhi_label)
        dhi_box.addWidget(self.dhi_mode_combo)
        top_row.addLayout(dhi_box)
        self._root_layout.addLayout(top_row)

        self._splitter = QSplitter(Qt.Horizontal, self)
        self._tabs = QTabWidget(self._splitter)
        self._preview = _PreviewPane(self._splitter)
        self._splitter.addWidget(self._tabs)
        self._splitter.addWidget(self._preview)
        self._splitter.setStretchFactor(0, 5)
        self._splitter.setStretchFactor(1, 6)
        self._splitter.setSizes([500, 570])
        self._root_layout.addWidget(self._splitter, 1)

        footer = QHBoxLayout()
        self._open_dir_btn = QPushButton("打开 AI 缓存目录")
        self._open_dir_btn.clicked.connect(self._open_cache_dir)
        close_btn = QPushButton("关闭")
        close_btn.setProperty("role", "primary")
        close_btn.clicked.connect(self.close)
        footer.addWidget(self._open_dir_btn)
        footer.addStretch(1)
        footer.addWidget(close_btn)
        self._root_layout.addLayout(footer)

        self.set_result(cached)

    def _on_dhi_mode_changed(self):
        mode = self.dhi_mode_combo.currentData() or "original"
        if mode in ("original", "four_corner"):
            try:
                save_spinodyne_settings(dhi_method=mode)
            except Exception:
                pass
        if self._cached is not None:
            cur_tab = self._tabs.currentIndex()
            cur_row = -1
            cur_widget = self._tabs.currentWidget()
            if isinstance(cur_widget, QTableWidget):
                cur_row = cur_widget.currentRow()
            self.set_result(self._cached, preserve_tab=cur_tab, preserve_row=cur_row)

    def set_anonymized(self, enabled):
        self._summary_label.set_anonymized(enabled)
        self._preview.path_label.set_anonymized(enabled)

    def _open_cache_dir(self):
        if self._cached is not None:
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(Path(self._cached.cache_dir).resolve())))

    def set_result(self, cached: SpinodyneCachedResult, *, preserve_tab: int = -1, preserve_row: int = -1):
        self._cached = cached
        meta = cached.meta
        lv = meta.get("ai_level_volumes_mm3") or {}
        detected = "、".join(cached.detected_levels) or "未检出阳性突出"
        self._summary_label.setText(
            f"<b>AI 原始检测结果（独立存放，不阻塞主窗口，可边看边翻片）</b>　"
            f"患者：{meta.get('patient_id', '—')} ({meta.get('study_date', '—')})<br>"
            f"检出节段：{detected}　|　AI 原始总体积：{_fmt(meta.get('ai_total_volume_mm3'), ' mm³')}"
            f"（L4/5：{_fmt(lv.get('L4/5'), ' mm³')}，L5/S1：{_fmt(lv.get('L5/S1'), ' mm³')}）　|　"
            f"缓存时间：{meta.get('cached_at', '—')}"
        )

        self._tabs.clear()
        report = cached.report or {}
        gm = report.get("global_metrics") or {}
        dhi_mode = self.dhi_mode_combo.currentData() or "original"

        # Tab 1: 全局参数与 Stage A 概率
        global_specs = [
            ("腰椎前凸角 (LL, L1–L5)", _fmt(gm.get("ll_deg"), "°"),
             [("LL 拟合标注线", cached.preview_path("previews/global/global_cobb_ll.png"))]),
            ("骶骨倾斜角 (SS)", _fmt(gm.get("ss_deg"), "°"),
             [("SS 拟合标注线", cached.preview_path("previews/global/global_cobb_ss.png"))]),
            ("腰骶角 (LSA)", _fmt(gm.get("lsa_deg"), "°"),
             [("LSA 拟合标注线", cached.preview_path("previews/global/global_cobb_lsa.png"))]),
            ("突出深度 (PD, 轴位测量线)", _fmt(gm.get("pd_mm"), " mm"),
             [("轴位突出深度/面积标注", cached.preview_path("previews/global/global_herniation_summary.png"))]),
            ("突出面积 (PA, 轴位测量线)", _fmt(gm.get("pa_mm2"), " mm²"),
             [("轴位突出深度/面积标注", cached.preview_path("previews/global/global_herniation_summary.png"))]),
            ("突出面积比 (PAR)", _fmt(gm.get("par")),
             [("轴位突出深度/面积标注", cached.preview_path("previews/global/global_herniation_summary.png"))]),
            ("突出长度比 (PLR)", _fmt(gm.get("plr")),
             [("轴位突出深度/面积标注", cached.preview_path("previews/global/global_herniation_summary.png"))]),
        ]
        for dec in cached.decisions:
            prob_txt = f"{dec['prob'] * 100:.1f}%" if dec["prob"] is not None else "—"
            flag = "阳性" if dec["positive"] else "阴性"
            global_specs.append((
                f"Stage A 检出：{dec['level']}",
                f"{flag}（概率 {prob_txt}）",
                [("轴位突出汇总", cached.preview_path("previews/global/global_herniation_summary.png"))],
            ))
        g_table = _make_table(["指标（点击行查看标注线）", "AI 测量值"], [[a, b] for a, b, _ in global_specs])
        g_table.currentCellChanged.connect(
            lambda row, _c, _pr, _pc: self._show_spec(global_specs, row)
        )
        self._tabs.addTab(g_table, "全局与突出")

        # Tab 2: 椎间盘指标（支持原始 DHI、四角点法 DHI 及双算法对比，附四角点标注线图切换）
        disc_rows = []
        disc_specs = []
        for d in report.get("discs") or []:
            if not isinstance(d, dict):
                continue
            lvl = str(d.get("level") or d.get("name") or "—")
            dm = d.get("dm") or {}
            dia = d.get("dia") or {}
            prev = d.get("previews") or {}
            dhi_info = extract_disc_dhi(dm)
            dhi_orig = dhi_info["dhi_original"]
            dhi_4pt = dhi_info["dhi_four_corner"]
            detail = dhi_info["detail"]

            if dhi_mode == "four_corner":
                ac_txt = (
                    f"{_fmt(detail.get('a_mm'))} / {_fmt(detail.get('c_mm'))}"
                    if detail else "—"
                )
                no_txt = (
                    f"{_fmt(detail.get('n_mm'))} / {_fmt(detail.get('o_mm'))}"
                    if detail else "—"
                )
                disc_rows.append([
                    lvl,
                    _fmt(dm.get("dh_mm"), " mm"),
                    _fmt_dhi(dhi_4pt),
                    ac_txt,
                    no_txt,
                    _fmt(dia.get("dia_deg"), "°"),
                ])
            elif dhi_mode == "both":
                disc_rows.append([
                    lvl,
                    _fmt(dm.get("dh_mm"), " mm"),
                    _fmt_dhi(dhi_orig),
                    _fmt_dhi(dhi_4pt),
                    _fmt(dm.get("hdr")),
                    _fmt(dia.get("dia_deg"), "°"),
                ])
            else:
                disc_rows.append([
                    lvl,
                    _fmt(dm.get("dh_mm"), " mm"),
                    _fmt_dhi(dhi_orig),
                    _fmt(dm.get("hdr")),
                    _fmt(dia.get("dia_deg"), "°"),
                ])

            opt_4pt = (
                "四角点 DHI 标注线 (4pt)",
                cached.preview_path(prev.get("dhi_4pt") or f"previews/discs/disc_{lvl}_dhi_4pt.png"),
            )
            opt_dm = (
                "高度测量线 (DM: 前/中/后)",
                cached.preview_path(prev.get("dm") or f"previews/discs/disc_{lvl}_dm.png"),
            )
            opt_dia = (
                "倾斜角测量线 (DIA)",
                cached.preview_path(prev.get("dia") or f"previews/discs/disc_{lvl}_dia.png"),
            )
            ordered_opts = (
                [opt_4pt, opt_dm, opt_dia]
                if dhi_mode in ("four_corner", "both")
                else [opt_dm, opt_4pt, opt_dia]
            )
            sub_parts = [f"原始 DHI={_fmt_dhi(dhi_orig)}", f"四角点 DHI={_fmt_dhi(dhi_4pt)}"]
            if detail and detail.get("a_mm") is not None:
                sub_parts.append(
                    f"a={_fmt(detail.get('a_mm'))}, c={_fmt(detail.get('c_mm'))}, "
                    f"n={_fmt(detail.get('n_mm'))}, o={_fmt(detail.get('o_mm'))} mm"
                )
            disc_specs.append((f"椎间盘 {lvl}", " · ".join(sub_parts), ordered_opts))

        if dhi_mode == "four_corner":
            disc_headers = ["节段", "平均高 DH", "DHI (四角点)", "a / c (mm)", "n / o (mm)", "倾斜角 DIA"]
        elif dhi_mode == "both":
            disc_headers = ["节段", "平均高 DH", "DHI (原始)", "DHI (四角点)", "高径比 HDR", "倾斜角 DIA"]
        else:
            disc_headers = ["节段", "平均高度 DH", "DHI (原始)", "高径比 HDR", "倾斜角 DIA"]
        d_table = _make_table(disc_headers, disc_rows)
        d_table.currentCellChanged.connect(
            lambda row, _c, _pr, _pc: self._show_spec(disc_specs, row)
        )
        self._tabs.addTab(d_table, f"椎间盘 ({len(disc_rows)})")

        # Tab 3: 椎体指标（含矢状位前后缘高度线 vh 与轴位前后径深度线 ap 切换）
        vert_rows = []
        vert_specs = []
        for v in report.get("vertebrae") or []:
            if not isinstance(v, dict):
                continue
            lvl = str(v.get("level") or v.get("name") or "—")
            vh = v.get("vh") or {}
            ap = v.get("ap") or {}
            prev = v.get("previews") or {}
            vert_rows.append([
                lvl,
                _fmt(vh.get("anterior_mm"), " mm"),
                _fmt(vh.get("posterior_mm"), " mm"),
                _fmt(ap.get("ap_diameter_mm"), " mm"),
            ])
            vert_specs.append((
                f"椎体 {lvl}",
                "",
                [
                    ("矢状位前后缘高度 (VH)", cached.preview_path(prev.get("vh") or f"previews/vertebrae/vert_{lvl}_vh.png")),
                    ("轴位前后径/深度 (AP)", cached.preview_path(prev.get("ap") or f"previews/vertebrae/vert_{lvl}_ap.png")),
                ],
            ))
        v_table = _make_table(["椎体", "前缘高度", "后缘高度", "轴位前后径 AP"], vert_rows)
        v_table.currentCellChanged.connect(
            lambda row, _c, _pr, _pc: self._show_spec(vert_specs, row)
        )
        self._tabs.addTab(v_table, f"椎体 ({len(vert_rows)})")

        if 0 <= preserve_tab < self._tabs.count():
            self._tabs.setCurrentIndex(preserve_tab)
            active_widget = self._tabs.currentWidget()
            if isinstance(active_widget, QTableWidget) and active_widget.rowCount() > 0:
                target_row = preserve_row if 0 <= preserve_row < active_widget.rowCount() else 0
                active_widget.selectRow(target_row)
        elif global_specs:
            g_table.selectRow(1 if len(global_specs) > 1 else 0)

    def _show_spec(self, specs, row: int):
        if 0 <= row < len(specs):
            title, val, options = specs[row]
            heading = f"{title}：{val}" if val else title
            self._preview.show_options(heading, options)
