# -*- coding: utf-8 -*-
"""Vector-drawn UI icons and brand emblem using QPainter (DPI-independent, no external assets)."""
from __future__ import annotations

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QIcon, QLinearGradient, QPainter, QPainterPath, QPen, QPixmap


def brand_badge_pixmap(size: int = 44) -> QPixmap:
    """Draw a rounded deep-teal medical emblem combining lumbar vertebrae & axial reticle."""
    pm = QPixmap(size, size)
    pm.fill(Qt.transparent)
    p = QPainter(pm)
    p.setRenderHint(QPainter.Antialiasing, True)

    rect = QRectF(1, 1, size - 2, size - 2)
    grad = QLinearGradient(rect.topLeft(), rect.bottomRight())
    grad.setColorAt(0.0, QColor("#1D887D"))
    grad.setColorAt(1.0, QColor("#125E57"))
    p.setBrush(grad)
    p.setPen(QPen(QColor("#0E4943"), max(1.0, size * 0.028)))
    radius = size * 0.24
    p.drawRoundedRect(rect, radius, radius)

    # Subtle inner crosshair ring
    cx, cy = size * 0.52, size * 0.50
    p.setPen(QPen(QColor(255, 255, 255, 70), max(1.0, size * 0.024)))
    p.setBrush(Qt.NoBrush)
    p.drawEllipse(QPointF(cx, cy), size * 0.31, size * 0.31)

    # Stylized lumbar vertebral blocks (left column)
    vx = size * 0.27
    vw = size * 0.23
    vh = size * 0.145
    gap = size * 0.045
    start_y = size * 0.22
    p.setPen(Qt.NoPen)
    for idx in range(3):
        y = start_y + idx * (vh + gap)
        p.setBrush(QColor("#FFFDF8") if idx != 1 else QColor("#A9F5E8"))
        p.drawRoundedRect(QRectF(vx, y, vw, vh), size * 0.04, size * 0.04)

    # Stylized herniation curve & measurement reticle on the right
    p.setPen(QPen(QColor("#C8FAF1"), max(1.4, size * 0.045), Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin))
    p.setBrush(Qt.NoBrush)
    canal = QPainterPath()
    canal.moveTo(size * 0.56, size * 0.22)
    canal.cubicTo(size * 0.56, size * 0.36, size * 0.69, size * 0.42, size * 0.69, size * 0.50)
    canal.cubicTo(size * 0.69, size * 0.58, size * 0.56, size * 0.64, size * 0.56, size * 0.78)
    p.drawPath(canal)

    p.setBrush(QColor("#FFD06B"))
    p.setPen(Qt.NoPen)
    p.drawEllipse(QPointF(size * 0.63, size * 0.50), size * 0.068, size * 0.068)
    p.end()
    return pm


def ui_icon(kind: str, color: str = "#35534F", size: int = 16) -> QIcon:
    """Create crisp 16x16 vector toolbar/button icons."""
    pm = QPixmap(size, size)
    pm.fill(Qt.transparent)
    p = QPainter(pm)
    p.setRenderHint(QPainter.Antialiasing, True)
    pen = QPen(QColor(color), 1.4, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin)
    p.setPen(pen)
    p.setBrush(Qt.NoBrush)
    s = float(size)

    if kind == "folder":
        path = QPainterPath()
        path.moveTo(s * 0.14, s * 0.26)
        path.lineTo(s * 0.42, s * 0.26)
        path.lineTo(s * 0.50, s * 0.36)
        path.lineTo(s * 0.86, s * 0.36)
        path.lineTo(s * 0.86, s * 0.78)
        path.lineTo(s * 0.14, s * 0.78)
        path.closeSubpath()
        p.drawPath(path)
    elif kind == "refresh":
        p.drawArc(QRectF(s * 0.20, s * 0.20, s * 0.60, s * 0.60), 35 * 16, 285 * 16)
        p.drawLine(QPointF(s * 0.76, s * 0.18), QPointF(s * 0.80, s * 0.38))
        p.drawLine(QPointF(s * 0.80, s * 0.38), QPointF(s * 0.61, s * 0.34))
    elif kind == "layout":
        p.drawRoundedRect(QRectF(s * 0.14, s * 0.18, s * 0.72, s * 0.64), 2, 2)
        p.drawLine(QPointF(s * 0.50, s * 0.18), QPointF(s * 0.50, s * 0.82))
    elif kind == "sync":
        p.drawEllipse(QPointF(s * 0.50, s * 0.50), s * 0.28, s * 0.28)
        p.drawLine(QPointF(s * 0.50, s * 0.12), QPointF(s * 0.50, s * 0.30))
        p.drawLine(QPointF(s * 0.50, s * 0.70), QPointF(s * 0.50, s * 0.88))
        p.drawLine(QPointF(s * 0.12, s * 0.50), QPointF(s * 0.30, s * 0.50))
        p.drawLine(QPointF(s * 0.70, s * 0.50), QPointF(s * 0.88, s * 0.50))
    elif kind == "contrast":
        p.drawEllipse(QPointF(s * 0.50, s * 0.50), s * 0.34, s * 0.34)
        p.setBrush(QColor(color))
        p.drawPie(QRectF(s * 0.16, s * 0.16, s * 0.68, s * 0.68), 90 * 16, 180 * 16)
    elif kind == "roi":
        pts = [
            QPointF(s * 0.24, s * 0.26),
            QPointF(s * 0.74, s * 0.20),
            QPointF(s * 0.82, s * 0.64),
            QPointF(s * 0.44, s * 0.82),
            QPointF(s * 0.18, s * 0.60),
        ]
        for a, b in zip(pts, [*pts[1:], pts[0]]):
            p.drawLine(a, b)
        p.setBrush(QColor("#D9822B"))
        p.setPen(Qt.NoPen)
        for pt in pts:
            p.drawEllipse(pt, 1.5, 1.5)
    elif kind == "hist":
        p.drawLine(QPointF(s * 0.16, s * 0.82), QPointF(s * 0.86, s * 0.82))
        bars = ((0.22, 0.52), (0.38, 0.28), (0.54, 0.40), (0.70, 0.60))
        p.setBrush(QColor(color))
        for bx, top in bars:
            p.drawRect(QRectF(s * bx, s * top, s * 0.10, s * (0.80 - top)))
    elif kind == "table":
        p.drawRoundedRect(QRectF(s * 0.16, s * 0.18, s * 0.68, s * 0.64), 1.5, 1.5)
        p.drawLine(QPointF(s * 0.16, s * 0.40), QPointF(s * 0.84, s * 0.40))
        p.drawLine(QPointF(s * 0.16, s * 0.61), QPointF(s * 0.84, s * 0.61))
        p.drawLine(QPointF(s * 0.48, s * 0.18), QPointF(s * 0.48, s * 0.82))
    elif kind == "export":
        p.drawLine(QPointF(s * 0.50, s * 0.62), QPointF(s * 0.50, s * 0.16))
        p.drawLine(QPointF(s * 0.32, s * 0.34), QPointF(s * 0.50, s * 0.16))
        p.drawLine(QPointF(s * 0.68, s * 0.34), QPointF(s * 0.50, s * 0.16))
        p.drawLine(QPointF(s * 0.20, s * 0.56), QPointF(s * 0.20, s * 0.82))
        p.drawLine(QPointF(s * 0.20, s * 0.82), QPointF(s * 0.80, s * 0.82))
        p.drawLine(QPointF(s * 0.80, s * 0.82), QPointF(s * 0.80, s * 0.56))
    elif kind == "copy":
        p.drawRoundedRect(QRectF(s * 0.32, s * 0.30, s * 0.48, s * 0.54), 1.5, 1.5)
        p.drawLine(QPointF(s * 0.20, s * 0.64), QPointF(s * 0.20, s * 0.18))
        p.drawLine(QPointF(s * 0.20, s * 0.18), QPointF(s * 0.62, s * 0.18))
    elif kind == "search":
        p.drawEllipse(QPointF(s * 0.44, s * 0.44), s * 0.24, s * 0.24)
        p.drawLine(QPointF(s * 0.62, s * 0.62), QPointF(s * 0.84, s * 0.84))
    elif kind in ("chevron-up", "chevron-down"):
        edge, center = (0.62, 0.36) if kind == "chevron-up" else (0.38, 0.64)
        p.drawLine(QPointF(s * 0.24, s * edge), QPointF(s * 0.50, s * center))
        p.drawLine(QPointF(s * 0.50, s * center), QPointF(s * 0.76, s * edge))
    elif kind == "ruler":
        p.save()
        p.translate(s * 0.50, s * 0.50)
        p.rotate(-45)
        p.drawRoundedRect(QRectF(-s * 0.38, -s * 0.15, s * 0.76, s * 0.30), 2, 2)
        for x in (-0.19, 0.0, 0.19):
            p.drawLine(QPointF(s * x, -s * 0.15), QPointF(s * x, -s * 0.02))
        p.restore()
    elif kind == "measure-line":
        start = QPointF(s * 0.20, s * 0.78)
        end = QPointF(s * 0.80, s * 0.22)
        p.drawLine(start, end)
        p.setBrush(QColor(color))
        for point in (start, end):
            p.drawEllipse(point, s * 0.055, s * 0.055)
    elif kind == "measure-angle":
        vertex = QPointF(s * 0.22, s * 0.76)
        p.drawLine(vertex, QPointF(s * 0.82, s * 0.76))
        p.drawLine(vertex, QPointF(s * 0.61, s * 0.20))
        p.drawArc(QRectF(s * -0.04, s * 0.50, s * 0.52, s * 0.52), 0, 55 * 16)
        p.setBrush(QColor(color))
        p.drawEllipse(vertex, s * 0.045, s * 0.045)
    elif kind == "measure-polyline":
        points = (
            QPointF(s * 0.18, s * 0.74),
            QPointF(s * 0.45, s * 0.25),
            QPointF(s * 0.82, s * 0.59),
        )
        for start, end in zip(points, points[1:]):
            p.drawLine(start, end)
        p.setBrush(QColor(color))
        for point in points:
            p.drawEllipse(point, s * 0.045, s * 0.045)
    elif kind == "measure-open_angle":
        # Two separate arms meet at a virtual vertex through dashed extensions.
        p.drawLine(QPointF(s * 0.14, s * 0.22), QPointF(s * 0.44, s * 0.42))
        p.drawLine(QPointF(s * 0.14, s * 0.82), QPointF(s * 0.44, s * 0.62))
        p.setPen(QPen(QColor(color), 1.0, Qt.DashLine, Qt.RoundCap))
        vertex = QPointF(s * 0.76, s * 0.52)
        p.drawLine(QPointF(s * 0.44, s * 0.42), vertex)
        p.drawLine(QPointF(s * 0.44, s * 0.62), vertex)
        p.setPen(pen)
        p.drawArc(QRectF(s * 0.48, s * 0.24, s * 0.56, s * 0.56), 146 * 16, 68 * 16)
    elif kind == "measure-cobb":
        # Endplates and their crossing perpendicular construction lines.
        p.drawLine(QPointF(s * 0.12, s * 0.18), QPointF(s * 0.72, s * 0.36))
        p.drawLine(QPointF(s * 0.28, s * 0.80), QPointF(s * 0.88, s * 0.62))
        p.setPen(QPen(QColor(color), 1.0, Qt.DashLine, Qt.RoundCap))
        p.drawLine(QPointF(s * 0.54, s * 0.31), QPointF(s * 0.39, s * 0.81))
        p.drawLine(QPointF(s * 0.54, s * 0.72), QPointF(s * 0.39, s * 0.22))
        p.setPen(pen)
        p.drawArc(QRectF(s * 0.35, s * 0.41, s * 0.24, s * 0.24), 73 * 16, 34 * 16)
    elif kind == "measure-four_point_angle":
        endpoints = (
            (QPointF(s * 0.18, s * 0.18), QPointF(s * 0.82, s * 0.82)),
            (QPointF(s * 0.18, s * 0.73), QPointF(s * 0.82, s * 0.28)),
        )
        for start, end in endpoints:
            p.drawLine(start, end)
        p.setBrush(QColor(color))
        for pair in endpoints:
            for point in pair:
                p.drawEllipse(point, s * 0.055, s * 0.055)
    elif kind in ("measure-undo", "measure-redo"):
        p.save()
        if kind == "measure-redo":
            p.translate(s, 0)
            p.scale(-1, 1)
        curve = QPainterPath()
        curve.moveTo(s * 0.81, s * 0.78)
        curve.cubicTo(s * 0.88, s * 0.28, s * 0.47, s * 0.17, s * 0.20, s * 0.43)
        p.drawPath(curve)
        p.drawLine(QPointF(s * 0.20, s * 0.18), QPointF(s * 0.20, s * 0.43))
        p.drawLine(QPointF(s * 0.20, s * 0.43), QPointF(s * 0.45, s * 0.43))
        p.restore()
    elif kind == "measure-clear":
        p.drawLine(QPointF(s * 0.19, s * 0.28), QPointF(s * 0.81, s * 0.28))
        p.drawLine(QPointF(s * 0.39, s * 0.14), QPointF(s * 0.61, s * 0.14))
        p.drawLine(QPointF(s * 0.39, s * 0.14), QPointF(s * 0.36, s * 0.28))
        p.drawLine(QPointF(s * 0.61, s * 0.14), QPointF(s * 0.64, s * 0.28))
        bin_path = QPainterPath()
        bin_path.moveTo(s * 0.27, s * 0.36)
        bin_path.lineTo(s * 0.31, s * 0.85)
        bin_path.lineTo(s * 0.69, s * 0.85)
        bin_path.lineTo(s * 0.73, s * 0.36)
        p.drawPath(bin_path)
        p.drawLine(QPointF(s * 0.43, s * 0.43), QPointF(s * 0.44, s * 0.74))
        p.drawLine(QPointF(s * 0.57, s * 0.43), QPointF(s * 0.56, s * 0.74))
    elif kind == "measure-exit":
        cursor = QPainterPath()
        cursor.moveTo(s * 0.22, s * 0.12)
        cursor.lineTo(s * 0.22, s * 0.78)
        cursor.lineTo(s * 0.42, s * 0.60)
        cursor.lineTo(s * 0.57, s * 0.87)
        cursor.lineTo(s * 0.70, s * 0.80)
        cursor.lineTo(s * 0.55, s * 0.53)
        cursor.lineTo(s * 0.81, s * 0.51)
        cursor.closeSubpath()
        p.drawPath(cursor)
    elif kind == "measure-record":
        p.drawRoundedRect(QRectF(s * 0.15, s * 0.14, s * 0.58, s * 0.70), 1.5, 1.5)
        p.drawLine(QPointF(s * 0.15, s * 0.36), QPointF(s * 0.73, s * 0.36))
        p.drawLine(QPointF(s * 0.15, s * 0.59), QPointF(s * 0.39, s * 0.59))
        p.drawLine(QPointF(s * 0.37, s * 0.14), QPointF(s * 0.37, s * 0.84))
        p.setPen(QPen(QColor(color), 1.9, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin))
        p.drawLine(QPointF(s * 0.50, s * 0.69), QPointF(s * 0.64, s * 0.82))
        p.drawLine(QPointF(s * 0.64, s * 0.82), QPointF(s * 0.88, s * 0.51))
    elif kind == "coronal":
        # 三层错开叠放的切面，最前一层带一条竖线
        p.drawRoundedRect(QRectF(s * 0.32, s * 0.12, s * 0.54, s * 0.44), 2, 2)
        p.drawRoundedRect(QRectF(s * 0.23, s * 0.27, s * 0.54, s * 0.44), 2, 2)
        p.setBrush(QColor("#E4F5F3"))
        p.drawRoundedRect(QRectF(s * 0.14, s * 0.42, s * 0.54, s * 0.44), 2, 2)
        p.drawLine(QPointF(s * 0.41, s * 0.50), QPointF(s * 0.41, s * 0.78))
    elif kind == "anon":
        # 被斜线划掉的眼睛
        eye = QPainterPath()
        eye.moveTo(s * 0.10, s * 0.50)
        eye.quadTo(s * 0.50, s * 0.10, s * 0.90, s * 0.50)
        eye.quadTo(s * 0.50, s * 0.90, s * 0.10, s * 0.50)
        p.drawPath(eye)
        p.setBrush(QColor(color))
        p.drawEllipse(QPointF(s * 0.50, s * 0.50), s * 0.12, s * 0.12)
        p.setBrush(Qt.NoBrush)
        p.drawLine(QPointF(s * 0.16, s * 0.88), QPointF(s * 0.86, s * 0.12))
    elif kind == "log":
        p.drawRoundedRect(QRectF(s * 0.22, s * 0.12, s * 0.56, s * 0.76), 2, 2)
        for y in (0.32, 0.50, 0.68):
            p.drawLine(QPointF(s * 0.32, s * y), QPointF(s * 0.68, s * y))
    p.end()
    return QIcon(pm)
