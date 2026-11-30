# -*- coding: utf-8 -*-
"""主窗口左下角自动渐隐浮窗提示（Toast），不抢焦点、不阻塞操作。"""
from __future__ import annotations

from typing import Callable

from PySide6.QtCore import (
    QEasingCurve,
    QPoint,
    QPropertyAnimation,
    Qt,
    QTimer,
)
from PySide6.QtWidgets import (
    QFrame,
    QGraphicsOpacityEffect,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)


class CornerToast(QFrame):
    """锚定在主窗口左下角（状态栏正上方）的轻量通知卡片，支持操作按钮与悬停暂停自动消失。"""

    def __init__(self, parent: QWidget):
        super().__init__(parent)
        self.setObjectName("cornerToast")
        self.setFocusPolicy(Qt.NoFocus)
        self.setAttribute(Qt.WA_ShowWithoutActivating, True)
        self.setFixedWidth(370)

        self._opacity_effect = QGraphicsOpacityEffect(self)
        self._opacity_effect.setOpacity(1.0)
        self.setGraphicsEffect(self._opacity_effect)

        self._fade_anim = QPropertyAnimation(self._opacity_effect, b"opacity", self)
        self._fade_anim.setDuration(380)
        self._fade_anim.setEasingCurve(QEasingCurve.InOutQuad)
        self._fade_anim.finished.connect(self._on_fade_finished)

        self._slide_anim = QPropertyAnimation(self, b"pos", self)
        self._slide_anim.setDuration(180)
        self._slide_anim.setEasingCurve(QEasingCurve.OutCubic)

        self._hide_timer = QTimer(self)
        self._hide_timer.setSingleShot(True)
        self._hide_timer.timeout.connect(self._start_fade_out)

        self._duration_ms = 5500
        self._fading_out = False
        self._action_callback: Callable[[], None] | None = None

        outer = QVBoxLayout(self)
        outer.setContentsMargins(14, 11, 12, 11)
        outer.setSpacing(6)

        top_row = QHBoxLayout()
        top_row.setSpacing(8)
        self._dot = QLabel("●")
        self._dot.setFixedWidth(14)
        self._title = QLabel()
        self._title.setWordWrap(True)
        self._title.setStyleSheet("color: #0F172A; font-size: 13px; font-weight: 700; background: transparent;")

        self.close_btn = QPushButton("×")
        self.close_btn.setFixedSize(24, 24)
        self.close_btn.setFocusPolicy(Qt.NoFocus)
        self.close_btn.setToolTip("关闭提示")
        self.close_btn.setStyleSheet(
            "QPushButton { background: transparent; color: #64748B; border: 0; "
            "font-size: 16px; font-weight: 700; padding: 0; min-height: 20px; border-radius: 4px; }"
            "QPushButton:hover { background: #E2E8F0; color: #0F172A; }"
        )
        self.close_btn.clicked.connect(self.close)

        top_row.addWidget(self._dot, 0, Qt.AlignTop)
        top_row.addWidget(self._title, 1)
        top_row.addWidget(self.close_btn, 0, Qt.AlignTop)
        outer.addLayout(top_row)

        self._detail = QLabel()
        self._detail.setWordWrap(True)
        self._detail.setStyleSheet("color: #475569; font-size: 12px; background: transparent; padding-left: 22px;")
        outer.addWidget(self._detail)

        self._btn_row_widget = QWidget(self)
        self._btn_row_widget.setStyleSheet("background: transparent;")
        btn_row = QHBoxLayout(self._btn_row_widget)
        btn_row.setContentsMargins(22, 2, 0, 0)
        btn_row.setSpacing(8)
        self.action_btn = QPushButton()
        self.action_btn.setFocusPolicy(Qt.NoFocus)
        self.action_btn.setMinimumHeight(26)
        self.action_btn.setStyleSheet(
            "QPushButton { background: #0F766E; color: #FFFFFF; border: 0; border-radius: 5px; "
            "padding: 3px 12px; font-size: 12px; font-weight: 700; min-height: 24px; }"
            "QPushButton:hover { background: #0D9488; }"
        )
        self.action_btn.clicked.connect(self._on_action_clicked)
        btn_row.addWidget(self.action_btn)
        btn_row.addStretch(1)
        outer.addWidget(self._btn_row_widget)

        self._apply_accent("#E11D48")
        self.hide()

    def _apply_accent(self, color_hex: str) -> None:
        self.setStyleSheet(
            f"QFrame#cornerToast {{ background: #FFFFFF; border: 1px solid #CBD5E1; "
            f"border-left: 4px solid {color_hex}; border-radius: 9px; }}"
        )
        self._dot.setStyleSheet(f"color: {color_hex}; font-size: 13px; font-weight: 900; background: transparent;")

    def text(self) -> str:
        return self._title.text()

    def setText(self, text: str) -> None:  # noqa: N802
        self._title.setText(str(text))
        self.adjustSize()
        self.reposition()

    def informativeText(self) -> str:  # noqa: N802
        return self._detail.text()

    def setInformativeText(self, text: str) -> None:  # noqa: N802
        content = str(text or "")
        self._detail.setText(content)
        self._detail.setVisible(bool(content))
        self.adjustSize()
        self.reposition()

    def buttons(self) -> list[QPushButton]:
        active = []
        if self._btn_row_widget.isVisible() and self.action_btn.text():
            active.append(self.action_btn)
        active.append(self.close_btn)
        return active

    def show_toast(
        self,
        title: str,
        detail: str = "",
        *,
        action_text: str = "",
        on_action: Callable[[], None] | None = None,
        accent: str = "#E11D48",
        duration_ms: int = 5500,
    ) -> None:
        self._fade_anim.stop()
        self._slide_anim.stop()
        self._hide_timer.stop()
        self._fading_out = False
        self._duration_ms = max(1200, int(duration_ms))
        self._action_callback = on_action

        self._apply_accent(accent)
        self._title.setText(str(title))
        self._detail.setText(str(detail or ""))
        self._detail.setVisible(bool(detail))

        if action_text and on_action is not None:
            self.action_btn.setText(action_text)
            self._btn_row_widget.setVisible(True)
        else:
            self.action_btn.setText("")
            self._btn_row_widget.setVisible(False)

        self._opacity_effect.setOpacity(1.0)
        self.adjustSize()
        target = self._target_pos()
        start = QPoint(target.x(), target.y() + 14)
        self.move(start)
        self.show()
        self.raise_()

        self._slide_anim.setStartValue(start)
        self._slide_anim.setEndValue(target)
        self._slide_anim.start()
        self._hide_timer.start(self._duration_ms)

    def _target_pos(self) -> QPoint:
        parent = self.parentWidget()
        if parent is None:
            return QPoint(16, 16)
        status_h = 0
        if hasattr(parent, "statusBar") and parent.statusBar() is not None and parent.statusBar().isVisible():
            status_h = parent.statusBar().height()
        x = 16
        y = max(16, parent.height() - status_h - self.height() - 14)
        return QPoint(x, y)

    def reposition(self) -> None:
        if self.isVisible() and not self._slide_anim.state():
            self.move(self._target_pos())
            self.raise_()

    def _on_action_clicked(self) -> None:
        cb = self._action_callback
        self.close()
        if cb is not None:
            cb()

    def _start_fade_out(self) -> None:
        if not self.isVisible():
            return
        self._fading_out = True
        self._fade_anim.stop()
        self._fade_anim.setStartValue(self._opacity_effect.opacity())
        self._fade_anim.setEndValue(0.0)
        self._fade_anim.start()

    def _on_fade_finished(self) -> None:
        if self._fading_out:
            self._fading_out = False
            self.hide()

    def enterEvent(self, event) -> None:  # noqa: N802
        self._hide_timer.stop()
        if self._fading_out:
            self._fade_anim.stop()
            self._fading_out = False
            self._opacity_effect.setOpacity(1.0)
        super().enterEvent(event)

    def leaveEvent(self, event) -> None:  # noqa: N802
        if self.isVisible():
            self._hide_timer.start(max(2200, self._duration_ms // 2))
        super().leaveEvent(event)

    def close(self) -> bool:
        self._hide_timer.stop()
        self._fade_anim.stop()
        self._slide_anim.stop()
        self._fading_out = False
        self.hide()
        return True
