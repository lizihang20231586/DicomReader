# -*- coding: utf-8 -*-
"""派生冠状位窗口：由矢状位序列重采样得到，只查看，不可勾画。"""
from __future__ import annotations

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import QLabel, QVBoxLayout, QWidget

from app.viewer import SliceCanvas


class DerivedCoronalWindow(QWidget):
    closed = Signal()

    def __init__(self, parent=None):
        super().__init__(parent, Qt.Window)
        self.setObjectName("derivedWindow")
        self.setWindowTitle("派生冠状位 · DicomReader")
        self.resize(520, 760)
        self.volume = None
        layout = QVBoxLayout(self)
        layout.setContentsMargins(10, 10, 10, 10)
        layout.setSpacing(8)
        hint = QLabel(
            "由当前矢状位序列重采样得到，仅用于查看，不能勾画或测量体积。"
            "青色线是主窗口当前层面的位置；开启「联动定位」时，在矢状位点选可移动这里的切层。")
        hint.setWordWrap(True)
        hint.setProperty("tone", "muted")
        layout.addWidget(hint)
        self.canvas = SliceCanvas(self)
        self.canvas.set_anonymized(bool(getattr(parent, "_anonymized", False)))
        self.canvas.setObjectName("derived_canvas")
        self.canvas.set_placeholder("正在由矢状位序列重采样…")
        layout.addWidget(self.canvas, 1)

    def set_volume(self, volume):
        self.volume = volume
        self.canvas.set_volume(volume)

    def has_volume(self) -> bool:
        return self.volume is not None

    def showEvent(self, event):
        super().showEvent(event)
        self.canvas.set_active(True)

    def closeEvent(self, event):
        self.closed.emit()
        super().closeEvent(event)
