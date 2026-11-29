# -*- coding: utf-8 -*-
"""「导入 / 规范重命名单个检查文件夹」向导对话框。"""
from __future__ import annotations

import re
from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QButtonGroup,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QRadioButton,
    QVBoxLayout,
    QWidget,
)

from spine_reader.exam_import import (
    NAMING_TEMPLATES,
    build_target_folder_name,
    execute_exam_import,
    next_patient_code,
    normalize_date8,
    sanitize_token,
)


class ExamImportDialog(QDialog):
    """展示自动识别出的 DICOM 患者与序列信息，支持匹配已有患者、调整编号/姓名并预览重命名结果。"""

    def __init__(self, inspection: dict, data_root: str | Path, parent=None):
        super().__init__(parent)
        self.inspection = inspection
        self.data_root = Path(data_root)
        self.conventions = inspection["conventions"]
        self.import_result: dict | None = None

        self.setObjectName("examImportDialog")
        self.setWindowTitle("导入检查文件夹 · 自动识别与规范重命名")
        self.setMinimumWidth(620)
        self._build_ui()
        self._sync_from_candidate_choice()
        self._update_preview()

    def _build_ui(self):
        layout = QVBoxLayout(self)
        layout.setContentsMargins(18, 16, 18, 16)
        layout.setSpacing(10)

        info = self.inspection
        # ---- 1. 自动识别摘要卡片 ----
        summary_card = QFrame()
        summary_card.setObjectName("geometryToolsPanel")
        card_layout = QVBoxLayout(summary_card)
        card_layout.setContentsMargins(12, 10, 12, 10)
        card_layout.setSpacing(5)

        card_title = QLabel("一、DICOM 自动识别结果")
        card_title.setObjectName("panelHeader")
        card_layout.addWidget(card_title)

        src_lbl = QLabel(f"源文件夹：{info['source_dir']}")
        src_lbl.setWordWrap(True)
        src_lbl.setProperty("tone", "muted")
        card_layout.addWidget(src_lbl)

        dicom_line = (
            f"DICOM 姓名：{info['dicom_name'] or '(空)'}    ·    "
            f"PatientID：{info['dicom_patient_id'] or info['patient_id'] or '(空)'}    ·    "
            f"性别：{info['sex'] or '-'}"
        )
        if info.get("studyinfo_name_cn"):
            src_tag = "StudyInfo.dat" if info.get("has_studyinfo_file") else "原文件夹名"
            dicom_line += f"    ·    中文名({src_tag})：{info['studyinfo_name_cn']}"
        id_lbl = QLabel(dicom_line)
        id_lbl.setWordWrap(True)
        card_layout.addWidget(id_lbl)

        date_lbl = QLabel(
            f"DICOM 检查日期：{info['study_date_display']} ({info['study_date']})    ·    "
            f"{info['roles_summary']}"
        )
        date_lbl.setWordWrap(True)
        card_layout.addWidget(date_lbl)

        warnings = []
        if info.get("duplicate_info"):
            dup = info["duplicate_info"]
            warnings.append(
                f"⚠ 注意：当前数据目录中已存在相同 StudyInstanceUID 的检查「{dup.get('folder')}」，请确认是否重复导入。"
            )
        if len(info.get("distinct_dicom_names") or ()) > 1:
            warnings.append(
                f"⚠ 警告：该文件夹内检测到多个不同的 DICOM 姓名：{', '.join(info['distinct_dicom_names'])}！"
            )
        if len(info.get("distinct_dates") or ()) > 1:
            warnings.append(
                f"⚠ 提示：该文件夹内包含多个检查日期（{', '.join(info['distinct_dates'])}），建议按单次检查分文件夹导入。"
            )
        if not info.get("has_spine_mri"):
            warnings.append("⚠ 提示：未识别出标准腰椎原始 T2 矢状/轴位序列，导入后仍可在「全部序列」中查看。")

        for w_text in warnings:
            w_lbl = QLabel(w_text)
            w_lbl.setWordWrap(True)
            w_lbl.setStyleSheet("color: #B45309; font-weight: 600;")
            card_layout.addWidget(w_lbl)

        layout.addWidget(summary_card)

        # ---- 2. 归属与规范重命名设置 ----
        form_frame = QFrame()
        form_layout = QFormLayout(form_frame)
        form_layout.setContentsMargins(4, 4, 4, 4)
        form_layout.setSpacing(8)

        self.candidate_combo = QComboBox()
        self.candidate_combo.setObjectName("importCandidateCombo")
        self.candidate_combo.addItem("➕ 作为新患者自动分配编号", None)
        matched = info.get("matched_patient")
        matched_idx = 0
        for idx, cand in enumerate(info.get("candidates") or [], start=1):
            code_part = f"{cand['code']} · " if cand.get("code") else ""
            ids_part = f" (ID: {', '.join(cand['patient_ids'][:2])})" if cand.get("patient_ids") else ""
            label = f"已有患者：{code_part}{cand['name']} · 已有 {cand['exam_count']} 次检查{ids_part}"
            self.candidate_combo.addItem(label, cand)
            if matched is not None and cand is matched:
                matched_idx = idx
        self.candidate_combo.setCurrentIndex(matched_idx)
        form_layout.addRow("患者归属", self.candidate_combo)

        self.match_hint = QLabel()
        self.match_hint.setWordWrap(True)
        self.match_hint.setProperty("tone", "muted")
        form_layout.addRow("", self.match_hint)

        self.template_combo = QComboBox()
        self.template_combo.setObjectName("importTemplateCombo")
        for key, title in NAMING_TEMPLATES:
            self.template_combo.addItem(title, key)
        form_layout.addRow("重命名规则", self.template_combo)

        code_row = QWidget()
        code_row_layout = QHBoxLayout(code_row)
        code_row_layout.setContentsMargins(0, 0, 0, 0)
        code_row_layout.setSpacing(6)
        self.code_edit = QLineEdit(info["suggested_code"])
        self.code_edit.setObjectName("importCodeEdit")
        self.code_edit.setPlaceholderText("如 P0037 或 R0964")
        code_tip = QLabel("（检查日期 ≥2024-12-01 默认 Pxxxx，此前默认 Rxxxx；已有患者沿用原编号）")
        code_tip.setProperty("tone", "muted")
        code_row_layout.addWidget(self.code_edit, 1)
        code_row_layout.addWidget(code_tip)
        form_layout.addRow("患者编号", code_row)

        self.name_edit = QLineEdit(info["suggested_name"])
        self.name_edit.setObjectName("importNameEdit")
        self.name_edit.setPlaceholderText("输入患者中文姓名（或保留拼音）")
        form_layout.addRow("患者姓名", self.name_edit)

        self.pinyin_hint = QLabel("提示：源 DICOM 仅含拼音姓名，可直接在此输入患者中文姓名以便左侧列表归组。")
        self.pinyin_hint.setStyleSheet("color: #0F766E;")
        self.pinyin_hint.setWordWrap(True)
        show_pinyin_hint = bool(info["suggested_name"]) and not re.search(r"[\u4e00-\u9fff]", info["suggested_name"])
        self.pinyin_hint.setVisible(show_pinyin_hint)
        form_layout.addRow("", self.pinyin_hint)

        self.date_edit = QLineEdit(info["study_date"])
        self.date_edit.setObjectName("importDateEdit")
        self.date_edit.setPlaceholderText("YYYYMMDD，默认取自 DICOM StudyDate")
        form_layout.addRow("检查日期", self.date_edit)

        self.folder_preview_edit = QLineEdit(info["suggested_folder"])
        self.folder_preview_edit.setObjectName("importFolderPreview")
        self.folder_preview_edit.setReadOnly(True)
        form_layout.addRow("重命名结果", self.folder_preview_edit)

        self.dest_path_label = QLabel()
        self.dest_path_label.setWordWrap(True)
        self.dest_path_label.setProperty("tone", "muted")
        form_layout.addRow("目标完整路径", self.dest_path_label)

        # ---- 3. 文件操作方式 ----
        mode_box = QWidget()
        mode_layout = QVBoxLayout(mode_box)
        mode_layout.setContentsMargins(0, 2, 0, 2)
        mode_layout.setSpacing(4)
        self.mode_group = QButtonGroup(self)
        self.radio_copy = QRadioButton("复制到当前数据根目录并按新名称建夹（推荐，不改动原文件夹）")
        self.radio_move = QRadioButton("移动到当前数据根目录并重命名")
        self.radio_rename = QRadioButton("该文件夹已在数据根目录内，直接原地重命名")
        for rb in (self.radio_copy, self.radio_move, self.radio_rename):
            self.mode_group.addButton(rb)
            mode_layout.addWidget(rb)

        if info["inside_data_root"]:
            self.radio_rename.setChecked(True)
            self.radio_copy.setEnabled(False)
            self.radio_move.setEnabled(False)
        else:
            self.radio_copy.setChecked(True)
            self.radio_rename.setEnabled(False)
        form_layout.addRow("导入方式", mode_box)

        layout.addWidget(form_frame)

        # ---- 4. 底部按钮 ----
        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        self.ok_button = buttons.button(QDialogButtonBox.Ok)
        self.ok_button.setText("确认导入并打开")
        self.ok_button.setProperty("role", "primary")
        buttons.button(QDialogButtonBox.Cancel).setText("取消")
        buttons.accepted.connect(self._on_accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

        self.candidate_combo.currentIndexChanged.connect(self._sync_from_candidate_choice)
        self.template_combo.currentIndexChanged.connect(self._on_template_changed)
        self.code_edit.textChanged.connect(self._update_preview)
        self.name_edit.textChanged.connect(self._on_name_edited)
        self.date_edit.textChanged.connect(self._on_date_edited)
        self.folder_preview_edit.textChanged.connect(self._update_dest_label)

    def _sync_from_candidate_choice(self):
        cand = self.candidate_combo.currentData()
        info = self.inspection
        if cand is not None:
            if cand.get("code"):
                self.code_edit.setText(cand["code"])
            if cand.get("name"):
                self.name_edit.setText(cand["name"])
            reason = info["match_reason"] if cand is info.get("matched_patient") and info.get("match_reason") else "已选择归入该患者名下（同患者多次随访共用同一编号）"
            self.match_hint.setText(f"✓ {reason}")
        else:
            new_code = next_patient_code(self.conventions, self.date_edit.text())
            self.code_edit.setText(new_code)
            if info.get("matched_patient") is not None:
                fallback_name = info.get("studyinfo_name_cn") or info.get("dicom_name") or ""
                if fallback_name:
                    self.name_edit.setText(fallback_name)
            self.match_hint.setText(f"将作为新患者建档，自动顺延分配编号 {new_code}。")
        self._update_preview()

    def _on_template_changed(self):
        is_custom = self.template_combo.currentData() == "custom"
        self.folder_preview_edit.setReadOnly(not is_custom)
        self.code_edit.setEnabled(self.template_combo.currentData() == "code_name_date")
        if not is_custom:
            self._update_preview()

    def _on_name_edited(self, text: str):
        has_cn = bool(re.search(r"[\u4e00-\u9fff]", text or ""))
        self.pinyin_hint.setVisible(bool(text.strip()) and not has_cn)
        self._update_preview()

    def _on_date_edited(self):
        if self.candidate_combo.currentData() is None:
            self.code_edit.setText(next_patient_code(self.conventions, self.date_edit.text()))
        self._update_preview()

    def _update_preview(self):
        template = self.template_combo.currentData()
        if template == "custom":
            self._update_dest_label()
            return
        info = self.inspection
        current_folder = info["source_name"] if info["inside_data_root"] else ""
        generated = build_target_folder_name(
            template,
            code=self.code_edit.text(),
            name=self.name_edit.text(),
            patient_id=info["dicom_patient_id"] or info["patient_id"],
            study_date=self.date_edit.text(),
            existing_folders=self.conventions["existing_folders"],
            current_folder_name=current_folder,
        )
        self.folder_preview_edit.setText(generated)
        self._update_dest_label()

    def _update_dest_label(self):
        folder_name = sanitize_token(self.folder_preview_edit.text())
        self.dest_path_label.setText(str(self.data_root / folder_name) if folder_name else "")

    def selected_mode(self) -> str:
        if self.radio_rename.isChecked():
            return "rename"
        if self.radio_move.isChecked():
            return "move"
        return "copy"

    def _on_accept(self):
        folder_name = sanitize_token(self.folder_preview_edit.text())
        if not folder_name:
            QMessageBox.warning(self, "名称为空", "请填写有效的目标文件夹名称。")
            return
        if self.inspection.get("duplicate_info"):
            dup = self.inspection["duplicate_info"]
            ans = QMessageBox.question(
                self,
                "确认重复检查导入",
                f"当前数据目录中已有相同 StudyInstanceUID 的文件夹：\n{dup.get('folder')}\n\n仍要继续导入吗？",
                QMessageBox.Yes | QMessageBox.No,
                QMessageBox.No,
            )
            if ans != QMessageBox.Yes:
                return
        try:
            QApplication_override = True
            from PySide6.QtWidgets import QApplication
            QApplication.setOverrideCursor(Qt.WaitCursor)
            try:
                self.import_result = execute_exam_import(
                    self.inspection,
                    data_root=self.data_root,
                    target_folder_name=folder_name,
                    mode=self.selected_mode(),
                    patient_code=self.code_edit.text(),
                    patient_name=self.name_edit.text(),
                    study_date=normalize_date8(self.date_edit.text()),
                )
            finally:
                if QApplication_override:
                    QApplication.restoreOverrideCursor()
        except Exception as exc:  # noqa: BLE001
            QMessageBox.critical(self, "导入失败", str(exc))
            return
        self.accept()
