"""Presentation-only privacy helpers. The research source records stay intact."""
from __future__ import annotations

from PySide6.QtWidgets import QLabel, QLineEdit, QPushButton, QStatusBar

HIDDEN = "已隐藏（匿名显示）"
NOTICE = ("匿名显示只遮蔽界面文字，不会脱敏 DICOM 或修改原始记录。"
          "影像像素中烧录的姓名等文字仍可能出现，分享截图前请逐一检查。")

IDENTITY_KEYS = frozenset({
    "姓名", "PatientID", "性别 / 出生", "SeriesInstanceUID", "StudyInstanceUID",
    "FrameOfReferenceUID", "序列目录", "序列描述", "协议名",
})


def anonymous_payload(value, key=""):
    """Remove identifiers and uncontrolled descriptions from a remote response."""
    if isinstance(value, dict):
        return {name: anonymous_payload(item, name) for name, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [anonymous_payload(item, key) for item in value]
    if not isinstance(value, str) or not value:
        return value
    if key in {"patient", "patient_name", "display_name", "dicom_patient_name", "slice_patient_names"}:
        return "匿名患者"
    if (key.endswith(("_uid", "_dir", "_folder")) or key in {
            "patient_id", "dicom_patient_id", "slice_patient_ids",
            "series", "series_description", "protocol_name", "query", "text"}):
        return ""
    if key in {"error", "status_bar"}:
        return "详细信息已隐藏（匿名显示）"
    return value


class PrivacyLabel(QLabel):
    """Keep the original free text locally while hiding it in anonymous displays."""
    def __init__(self, text="", parent=None):
        self._private_text = str(text)
        self._private_tip = ""
        self._anonymous = False
        super().__init__(text, parent)

    def setText(self, text):
        self._private_text = str(text)
        super().setText(HIDDEN if self._anonymous and text else str(text))

    def clear(self):
        self.setText("")

    def setToolTip(self, text):
        self._private_tip = str(text)
        super().setToolTip(HIDDEN if self._anonymous and text else str(text))

    def set_anonymized(self, enabled):
        self._anonymous = bool(enabled)
        super().setText(HIDDEN if self._anonymous and self._private_text else self._private_text)
        super().setToolTip(HIDDEN if self._anonymous and self._private_tip else self._private_tip)


class PrivacyLineEdit(QLineEdit):
    def __init__(self, text="", parent=None):
        super().__init__(text, parent)
        self._private_tip = ""
        self._anonymous = False

    def setToolTip(self, text):
        self._private_tip = str(text)
        super().setToolTip(HIDDEN if self._anonymous and text else str(text))

    def set_anonymized(self, enabled):
        self._anonymous = bool(enabled)
        self.setEchoMode(QLineEdit.Password if enabled else QLineEdit.Normal)
        super().setToolTip(HIDDEN if enabled and self._private_tip else self._private_tip)


class PrivacyButton(QPushButton):
    """Buttons whose tooltips can contain local source or measurement paths."""
    def __init__(self, text="", parent=None, *, anonymous_tip="更改测量记录的保存文件夹。"):
        super().__init__(text, parent)
        self._private_tip = ""
        self._anonymous_tip = str(anonymous_tip)
        self._anonymous = False

    def setToolTip(self, text):
        self._private_tip = str(text)
        super().setToolTip(self._anonymous_tip if self._anonymous else str(text))

    def set_anonymized(self, enabled):
        self._anonymous = bool(enabled)
        self.setToolTip(self._private_tip)


class PrivacyStatusBar(QStatusBar):
    """Background failures and indexing messages may embed uncontrolled source paths."""
    def __init__(self, parent=None):
        super().__init__(parent)
        self._private_message = ""
        self._anonymous = False

    def showMessage(self, text, timeout=0):
        self._private_message = str(text)
        super().showMessage("状态详情已隐藏（匿名显示）" if self._anonymous and text else str(text), timeout)

    def set_anonymized(self, enabled):
        self._anonymous = bool(enabled)
        super().showMessage("状态详情已隐藏（匿名显示）" if enabled and self._private_message
                            else self._private_message)
