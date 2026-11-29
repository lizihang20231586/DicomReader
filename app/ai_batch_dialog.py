"""Review the selected exams before adding remote AI work to the queue."""
from __future__ import annotations

from datetime import datetime

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QAbstractItemView, QDialog, QDialogButtonBox, QHeaderView, QLabel,
    QTableWidget, QTableWidgetItem, QVBoxLayout,
)


def _study_date(exam):
    if isinstance(exam, dict):
        value = exam.get("study_date") or exam.get("study_date_display") or ""
    else:
        value = exam
    value = str(value or "").strip().replace("-", "").replace("/", "")
    try:
        return datetime.strptime(value, "%Y%m%d").strftime("%Y-%m-%d")
    except ValueError:
        return "日期未记录"


def confirm_ai_batch(parent, jobs, missing_count, duplicate_count, *, destination="") -> bool:
    """Return the explicit queue decision without connecting to any server."""
    if not jobs:
        return False
    anonymous = bool(getattr(parent, "_anonymized", False))
    dialog = QDialog(parent)
    dialog.setObjectName("aiBatchConfirm")
    dialog.setWindowTitle("核对批量 AI 预勾画")
    dialog.resize(640, 570)
    layout = QVBoxLayout(dialog)
    layout.setContentsMargins(18, 16, 18, 16)
    layout.setSpacing(10)

    heading = QLabel(f"将 {len(jobs)} 次检查加入 AI 队列")
    heading.setObjectName("panelHeader")
    layout.addWidget(heading)
    selection_hint = QLabel(
        "选中患者时，会包含目录中该患者所有有可用原始矢状 T2 的检查。"
        "只选某次检查时，处理那一次。")
    selection_hint.setWordWrap(True)
    layout.addWidget(selection_hint)

    table = QTableWidget(len(jobs), 3, dialog)
    table.setObjectName("aiBatchExamList")
    table.setAccessibleName("待上传的检查列表")
    table.setHorizontalHeaderLabels(("患者", "检查日期", "序列"))
    table.verticalHeader().hide()
    table.setEditTriggers(QAbstractItemView.NoEditTriggers)
    table.setSelectionBehavior(QAbstractItemView.SelectRows)
    table.setAlternatingRowColors(True)
    table.setWordWrap(False)
    table.setMinimumHeight(180)
    table.horizontalHeader().setSectionResizeMode(0, QHeaderView.Stretch)
    table.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeToContents)
    table.horizontalHeader().setSectionResizeMode(2, QHeaderView.ResizeToContents)
    for row, job in enumerate(jobs):
        patient = job.get("patient") or {}
        name = (patient.get("patient_name") or "姓名未记录") if isinstance(patient, dict) else str(patient)
        values = ("匿名患者" if anonymous else name, _study_date(job.get("exam")), "原始矢状 T2")
        for column, value in enumerate(values):
            table.setItem(row, column, QTableWidgetItem(value))
    layout.addWidget(table, 1)

    if missing_count or duplicate_count:
        omitted = QLabel(f"未找到可用序列 {missing_count} 次 · 重复项 {duplicate_count} 次")
        omitted.setProperty("tone", "muted")
        omitted.setWordWrap(True)
        layout.addWidget(omitted)
    endpoint = QLabel(f"发送至 Spinodyne · {destination}" if destination else "发送至你在 AI 设置中配置的 Spinodyne 服务")
    endpoint.setObjectName("aiBatchDestination")
    endpoint.setTextFormat(Qt.PlainText)
    endpoint.setWordWrap(True)
    layout.addWidget(endpoint)
    detail = QLabel(
        "阅片器最多同时提交并跟踪 3 个任务，实际同时推理由服务器决定。已有本地 AI 缓存的检查会跳过。"
        "上传的是不带 DICOM 元数据的 NIfTI，影像像素中烧录的姓名等文字仍可能保留。"
        "请确认这些影像可以发送到该服务。\n"
        "AI 结果单独保存供本地复核，不会写入或替换人工勾画。")
    detail.setWordWrap(True)
    layout.addWidget(detail)
    buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
    enqueue = buttons.button(QDialogButtonBox.Ok)
    enqueue.setText("加入队列")
    enqueue.setProperty("role", "primary")
    buttons.button(QDialogButtonBox.Cancel).setText("取消")
    buttons.button(QDialogButtonBox.Cancel).setDefault(True)
    buttons.accepted.connect(dialog.accept)
    buttons.rejected.connect(dialog.reject)
    layout.addWidget(buttons)
    try:
        return dialog.exec() == QDialog.Accepted
    finally:
        dialog.deleteLater()
