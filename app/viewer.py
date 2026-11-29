# -*- coding: utf-8 -*-
"""Render and edit one native DICOM slice without resampling its pixels."""
from __future__ import annotations

import math

import numpy as np
from PySide6.QtCore import QLineF, QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QFont, QImage, QPainter, QPen
from PySide6.QtWidgets import QWidget

from spine_reader.measure_geometry import (ANGLE_TOOLS, MIN_POINTS, format_measure, hit_test_segment,
                                           measure_values, measurement_segments, snap_axis)
from spine_reader.measure_history import MeasurementHistory

MEASURE_TOOLS = tuple(MIN_POINTS)
MEASURE_COLOR = "#C77DFF"
MEASURE_HIT_PX = 6.0


def _brush_segment(mask, start, end, radius_mm, spacing):
    """Set of pixel centers covered by a circular brush dragged from start to end."""
    di, dj = spacing
    i0 = max(0, math.ceil(min(start[0], end[0]) - radius_mm / di))
    j0 = max(0, math.ceil(min(start[1], end[1]) - radius_mm / dj))
    i1 = min(mask.shape[1], math.floor(max(start[0], end[0]) + radius_mm / di) + 1)
    j1 = min(mask.shape[0], math.floor(max(start[1], end[1]) + radius_mm / dj) + 1)
    ii = (np.arange(i0, i1)[None, :] - start[0]) * di
    jj = (np.arange(j0, j1)[:, None] - start[1]) * dj
    x, y = (end[0] - start[0]) * di, (end[1] - start[1]) * dj
    length2 = x * x + y * y
    t = np.clip((ii * x + jj * y) / length2, 0, 1) if length2 else 0
    hit = (ii - t * x) ** 2 + (jj - t * y) ** 2 <= radius_mm ** 2
    return mask[j0:j1, i0:i1], hit


def _fill_contour(mask, points):
    """Rasterize a closed contour with the pixel centers as sample points."""
    points = np.asarray(points, dtype=float)
    lo = np.ceil(points.min(axis=0)).astype(int)
    hi = np.floor(points.max(axis=0)).astype(int) + 1
    lo = np.maximum(lo, 0)
    hi = np.minimum(hi, [mask.shape[1], mask.shape[0]])
    if np.any(hi <= lo):
        return
    ii = np.arange(lo[0], hi[0])[None, :]
    jj = np.arange(lo[1], hi[1])[:, None]
    inside = np.zeros((hi[1] - lo[1], hi[0] - lo[0]), dtype=bool)
    on_edge = np.zeros_like(inside)
    for (x0, y0), (x1, y1) in zip(points, np.roll(points, -1, axis=0)):
        dx, dy = x1 - x0, y1 - y0
        if not dx and not dy:
            continue
        if dy:
            inside ^= ((y0 > jj) != (y1 > jj)) & (ii < x0 + dx * (jj - y0) / dy)
        on_edge |= ((np.abs((ii - x0) * dy - (jj - y0) * dx) <= 1e-7)
                    & (ii >= min(x0, x1)) & (ii <= max(x0, x1))
                    & (jj >= min(y0, y1)) & (jj <= max(y0, y1)))
    mask[lo[1]:hi[1], lo[0]:hi[0]] |= inside | on_edge


class SliceCanvas(QWidget):
    slice_changed = Signal(int)
    window_changed = Signal(float, float)
    activated = Signal()
    pixel_clicked = Signal(float, float)  # (i, j), measured from the first pixel center
    stroke_preview = Signal(int, object)  # (k, working 2D mask)
    stroke_committed = Signal(int, object)
    roi_changed = Signal()
    measurement_changed = Signal()   # 线段/角度/折线的取点、完成、选择或删除发生变化

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumSize(185, 210)
        self.setFocusPolicy(Qt.StrongFocus)
        self.setMouseTracking(True)
        self._vol = None
        self._k = 0
        self._ww, self._wc = 1.0, 0.0
        self._zoom = 1.0
        self._pan = QPointF()
        self._drag_mode = None
        self._press = QPointF()
        self._drag_start = QPointF()
        self._drag_ww, self._drag_wc = 0.0, 0.0
        self._did_pan = False
        self._stroke_dragged = False
        self._mask = None
        self._draft = None
        self._stroke_points = []
        self._hover_pixel = None
        self._tool = "browse"
        self._brush_diameter = 1.8
        self._reference = None
        self._reference_status = ""
        self._placeholder = "未加载序列"
        self._active = False
        self._anonymized = False
        self._private_tooltip = ""
        # ImageJ 式灰度测量 ROI（与突出物勾画完全独立，不写入测量掩膜）
        self._roi_mode = False
        self._roi_points = []
        self._roi_closed = False
        self._roi_dragged = False
        self._roi_undo = []
        # 独立的 Spinodyne AI 实时标注叠加层（一键切换，绝不干扰医生体积勾画和 ROI/RSI）
        self._ai_overlay = None
        self._ai_overlay_visible = False
        # 线段/角度/折线测量：与 ROI、突出物勾画完全独立，不写入测量掩膜。
        # 已完成的测量按所在层保存，换层时隐藏、回到该层再显示，换序列时清空。
        self._measure_tool = None
        self._measure_points = []
        self._measure_draft_redo = []
        self._measure_hover_raw = None
        self._measure_dragged = False
        self._measure_items = []
        self._measure_history = MeasurementHistory()
        self._measure_selected = None
        # 派生窗口里的额外参考线（主窗口当前层面的位置）。
        self._extra_references = []

    # ---------------- ROI（ImageJ 多边形 / 自由手绘） ----------------
    def set_roi_mode(self, enabled):
        enabled = bool(enabled)
        if enabled == self._roi_mode:
            return
        self.finish_stroke()
        self._roi_mode = enabled
        if not enabled and not self._roi_closed:
            self._reset_roi()
        self._hover_pixel = None
        self.setCursor(Qt.CrossCursor if (enabled or self._tool != "browse") else Qt.ArrowCursor)
        self.update()

    def roi_mode(self):
        return self._roi_mode

    def has_roi(self):
        return self._roi_closed and len(self._roi_points) >= 3

    def roi_points(self):
        return list(self._roi_points) if self.has_roi() else []

    def set_roi_points(self, points):
        pts = [(float(i), float(j)) for i, j in points]
        self._remember_roi()
        self._roi_points = pts
        self._roi_closed = len(pts) >= 3
        self.update()
        self.roi_changed.emit()

    def _remember_roi(self):
        self._roi_undo.append((self._roi_points.copy(), self._roi_closed))
        if len(self._roi_undo) > 50:
            del self._roi_undo[0]

    def can_undo_roi(self):
        return bool(self._roi_undo)

    def undo_roi(self):
        if not self._roi_undo:
            return
        self._roi_points, self._roi_closed = self._roi_undo.pop()
        self._hover_pixel = None
        if self._drag_mode == "roi":
            self._drag_mode = None
        self.update()
        self.roi_changed.emit()

    def _reset_roi(self):
        self._roi_points = []
        self._roi_closed = False
        self._roi_undo.clear()
        self._hover_pixel = None
        if self._drag_mode == "roi":
            self._drag_mode = None
        self.roi_changed.emit()

    def clear_roi(self):
        if self._roi_points:
            self._remember_roi()
            self._roi_points, self._roi_closed = [], False
            self._hover_pixel = None
            if self._drag_mode == "roi":
                self._drag_mode = None
            self.update()
            self.roi_changed.emit()

    def roi_mask(self):
        if not self.has_roi() or not self._has_pixels():
            return None
        from spine_reader.roi_stats import polygon_mask
        return polygon_mask(self._vol.array.shape[1:3], self._roi_points)

    def _close_roi(self):
        if len(self._roi_points) >= 3:
            self._roi_closed = True
        else:
            self._roi_points = []
            self._roi_closed = False
        self._hover_pixel = None
        self.update()
        self.roi_changed.emit()

    def _roi_drawing(self):
        return bool(self._roi_points) and not self._roi_closed

    # ---------------- 线段 / 角度 / 折线测量 ----------------
    def set_measure_tool(self, tool):
        if tool not in (None, *MEASURE_TOOLS):
            raise ValueError(f"未知测量工具：{tool}")
        tool = tool or None
        if tool == self._measure_tool:
            return
        self.finish_stroke()
        self._cancel_measure_progress()
        self._measure_tool = tool
        self._measure_selected = None
        self._hover_pixel = None
        self.setCursor(Qt.CrossCursor if (tool or self._roi_mode or self._tool != "browse") else Qt.ArrowCursor)
        self.update()
        self.measurement_changed.emit()

    def measure_tool(self):
        return self._measure_tool

    def _measure_drawing(self):
        return self._measure_tool is not None and bool(self._measure_points)

    def slice_measurements(self):
        """当前层上已完成的测量，按完成顺序。"""
        return [dict(item) for item in self._measure_items if item["slice_index"] == self._k]

    def current_measurement(self):
        """选中的测量；没有选中时取当前层最后完成的一条。"""
        items = self._measure_items
        selected = self._measure_selected
        if selected is not None and selected < len(items) and items[selected]["slice_index"] == self._k:
            return dict(items[selected])
        return next((dict(item) for item in reversed(items) if item["slice_index"] == self._k), None)

    def can_undo_measure(self):
        return self._measure_drawing() or self._measure_history.can_undo(self._k)

    def can_redo_measure(self):
        return bool(self._measure_draft_redo) or (
            not self._measure_drawing() and self._measure_history.can_redo(self._k))

    def can_clear_measure(self):
        return self._measure_drawing() or any(item["slice_index"] == self._k for item in self._measure_items)

    def _replace_slice_measurements(self, items, selected=None, *, undoable=False):
        if undoable:
            self._measure_history.record(self._k, self.slice_measurements(), items)
        self._measure_items = [item for item in self._measure_items if item["slice_index"] != self._k]
        if selected is not None:
            selected += len(self._measure_items)
        self._measure_items.extend(items)
        self._measure_selected = selected
        self.update()
        self.measurement_changed.emit()

    def clear_measurements(self, *, all_slices=False):
        self._cancel_measure_progress()
        self._hover_pixel = None
        if all_slices:
            for k in {item["slice_index"] for item in self._measure_items if item["slice_index"] != self._k}:
                self._measure_history.record(k, [item for item in self._measure_items if item["slice_index"] == k], [])
            self._measure_items = [item for item in self._measure_items if item["slice_index"] == self._k]
        self._replace_slice_measurements([], undoable=True)

    def undo_measure(self):
        if self._measure_drawing():
            self._measure_draft_redo.append(self._measure_points.pop())
            self._hover_pixel = None
            if not self._measure_points:
                self._drag_mode = None
            self.update()
            self.measurement_changed.emit()
        else:
            self._measure_draft_redo.clear()
            previous = self._measure_history.undo(self._k)
            if previous is not None:
                self._replace_slice_measurements(previous)

    def redo_measure(self):
        if self._measure_draft_redo:
            self._measure_points.append(self._measure_draft_redo.pop())
            self._hover_pixel = None
            self.update()
            self.measurement_changed.emit()
        elif not self._measure_drawing():
            following = self._measure_history.redo(self._k)
            if following is not None:
                self._replace_slice_measurements(following)

    def _delete_measure(self):
        selected = self._measure_selected
        if selected is not None and selected < len(self._measure_items):
            item = self._measure_items[selected]
            if item["slice_index"] == self._k:
                self._replace_slice_measurements([
                    other for other in self._measure_items if other["slice_index"] == self._k and other is not item
                ], undoable=True)

    def _cancel_measure_progress(self):
        self._measure_points = []
        self._measure_draft_redo.clear()
        self._measure_hover_raw = None
        self._measure_dragged = False
        if self._drag_mode == "measure":
            self._drag_mode = None

    def _measure_hit(self, point):
        """返回被点中的已完成测量的序号（仅当前层），没有则返回 None。"""
        hit_point = (point.x(), point.y())
        for index in reversed(range(len(self._measure_items))):
            item = self._measure_items[index]
            if item["slice_index"] != self._k or len(item["points"]) < 2:
                continue
            for segment in measurement_segments(item["kind"], item["points"]):
                start, end = [self.pixel_to_widget(*pixel) for pixel in segment]
                if hit_test_segment(hit_point, (start.x(), start.y()), (end.x(), end.y()), MEASURE_HIT_PX):
                    return index
        return None

    def _measure_candidate(self, pixel, modifiers):
        if pixel is None or not self._measure_points or not modifiers & Qt.ShiftModifier:
            return pixel
        count = len(self._measure_points)
        if self._measure_tool in ("line", "angle") or (self._measure_tool in ANGLE_TOOLS and count % 2):
            return snap_axis(self._measure_points[-1], pixel, self.pixel_spacing())
        return pixel

    def _measure_press(self, pixel, pos, modifiers):
        """测量模式下左键按下：选中已有测量，或为当前测量取一个点。"""
        if not self._measure_drawing():
            hit = self._measure_hit(pos)
            if hit is not None:
                self._measure_selected = hit
                self.update()
                self.measurement_changed.emit()
                return
            self._measure_selected = None
            self._measure_points = [pixel]
        elif (self._measure_tool == "polyline" and len(self._measure_points) >= 2
              and (pos - self.pixel_to_widget(*self._measure_points[0])).manhattanLength() <= 8):
            self._finish_measure()          # 折线点回起点即闭合
            return
        else:
            pixel = self._measure_candidate(pixel, modifiers)
            if pixel == self._measure_points[-1]:
                return
            self._measure_points.append(pixel)
        self._measure_draft_redo.clear()
        self._measure_dragged = False
        self._measure_hover_raw = None
        self._hover_pixel = None
        if self._measure_tool != "polyline" and len(self._measure_points) >= MIN_POINTS[self._measure_tool]:
            self._finish_measure()          # 线段两点、角度三点即完成
            return
        self._drag_mode = "measure"
        self.update()
        self.measurement_changed.emit()

    def add_measurement(self, kind, points):
        """直接在当前层添加一条已完成的测量（供远程控制使用），返回该测量。"""
        if not self._has_pixels():
            raise ValueError("当前窗格没有已加载的影像")
        if kind not in MEASURE_TOOLS:
            raise ValueError(f"未知测量工具：{kind}")
        if len(points) < MIN_POINTS[kind]:
            raise ValueError(f"{kind} 至少需要 {MIN_POINTS[kind]} 个点")
        if kind != "polyline" and len(points) != MIN_POINTS[kind]:
            raise ValueError(f"{kind} 需要 {MIN_POINTS[kind]} 个点")
        rows, cols = self._vol.array.shape[1:3]
        if any(not (-0.5 <= col <= cols - 0.5 and -0.5 <= row <= rows - 0.5) for col, row in points):
            raise ValueError("测量点须位于图像内")
        frame = self.current_geometry()
        spacing = self.measurement_spacing()
        if kind in ANGLE_TOOLS and spacing is not None and measure_values(kind, points, spacing)["angle_deg"] is None:
            raise ValueError("无法测量角度：请为每条线选择两个不同的点")
        self._cancel_measure_progress()
        self._hover_pixel = None
        item = {
            "kind": kind,
            "points": [(float(i), float(j)) for i, j in points],
            "slice_index": self._k,
            "sop_uid": frame.sop_uid if frame is not None else "",
        }
        records = self.slice_measurements()
        self._replace_slice_measurements([*records, item], len(records), undoable=True)
        return dict(item)

    def _finish_measure(self):
        kind = self._measure_tool
        points = [(float(i), float(j)) for i, j in self._measure_points]
        self._hover_pixel = None
        if kind is not None and len(points) >= MIN_POINTS[kind]:
            try:
                return self.add_measurement(kind, points)
            except ValueError:
                self._measure_points.pop()
                self._measure_dragged = False
                self._drag_mode = None
        self.update()
        self.measurement_changed.emit()
        return None

    def _draw_measurements(self, painter):
        spacing = self.measurement_spacing()
        font = QFont(self.font())
        font.setPointSize(9)
        font.setBold(True)
        painter.setFont(font)
        painter.setRenderHint(QPainter.Antialiasing, True)
        painter.setBrush(Qt.NoBrush)

        def label(text, anchor):
            painter.setPen(QColor(8, 13, 20, 230))
            painter.drawText(anchor + QPointF(1, 1), text)
            painter.setPen(QColor("#FFFFFF"))
            painter.drawText(anchor, text)

        for index, item in enumerate(self._measure_items):
            if item["slice_index"] != self._k:
                continue
            selected = index == self._measure_selected
            color = QColor("#FFFFFF" if selected else MEASURE_COLOR)
            pts = [self.pixel_to_widget(*p) for p in item["points"]]
            painter.setPen(QPen(color, 2.0 if selected else 1.5))
            for index_segment, (start, end) in enumerate(measurement_segments(item["kind"], item["points"])):
                painter.setPen(QPen(color, 2.0 if selected else 1.5,
                                    Qt.DashLine if item["kind"] == "four_point_angle" and index_segment >= 4 else Qt.SolidLine))
                painter.drawLine(QLineF(self.pixel_to_widget(*start), self.pixel_to_widget(*end)))
            if item["kind"] == "angle" and len(pts) == 3:
                vertex, first, last = pts[1], pts[0], pts[2]
                arms = [(first - vertex), (last - vertex)]
                if all(math.hypot(arm.x(), arm.y()) > 1e-6 for arm in arms):
                    angles = [math.degrees(math.atan2(-arm.y(), arm.x())) for arm in arms]
                    sweep = (angles[1] - angles[0] + 540.0) % 360.0 - 180.0
                    painter.drawArc(QRectF(vertex.x() - 11, vertex.y() - 11, 22, 22),
                                    int(angles[0] * 16), int(sweep * 16))
            painter.setBrush(color)
            for pt in pts:
                painter.drawEllipse(pt, 2.6, 2.6)
            painter.setBrush(Qt.NoBrush)
            text = (format_measure(item["kind"], item["points"], spacing)
                    if spacing is not None else "像素间距未知")
            if item["kind"] in ANGLE_TOOLS - {"angle"} and spacing is not None:
                text = f"{measure_values(item['kind'], item['points'], spacing)['kind']} {text}"
            anchor = pts[len(pts) // 2] if item["kind"] == "polyline" else pts[1]
            label(text, anchor + QPointF(6, -6))
        if self._measure_drawing():
            points = list(self._measure_points)
            if self._hover_pixel is not None and self._drag_mode != "measure":
                points.append(self._hover_pixel)
            painter.setPen(QPen(QColor(MEASURE_COLOR), 1.4, Qt.DashLine))
            for start, end in measurement_segments(self._measure_tool, points):
                painter.drawLine(QLineF(self.pixel_to_widget(*start), self.pixel_to_widget(*end)))
            painter.setPen(QPen(QColor(MEASURE_COLOR), 1.4))
            painter.setBrush(QColor(MEASURE_COLOR))
            for point in self._measure_points:
                painter.drawEllipse(self.pixel_to_widget(*point), 3.0, 3.0)
            painter.setBrush(Qt.NoBrush)

    def set_reference_lines(self, lines):
        """设置额外的参考线（派生窗口里标出主窗口当前层面的位置）。"""
        self._extra_references = [
            tuple(tuple(float(value) for value in point) for point in line) for line in (lines or [])
        ]
        self.update()

    def set_volume(self, vol):
        self.finish_stroke()
        self._reset_roi()
        self._cancel_measure_progress()
        self._measure_items = []
        self._measure_history.clear()
        self._measure_selected = None
        self._extra_references = []
        self._vol = vol
        self.setToolTip("")
        self._mask = None
        self._ai_overlay = None
        self._k = 0
        self._zoom = 1.0
        self._pan = QPointF()
        self._reference = None
        self._reference_status = ""
        if self._has_pixels():
            self._auto_window_from_dicom_or_pixels()
        self.update()

    def set_placeholder(self, text):
        self._placeholder = text
        self.update()

    def set_active(self, active):
        self._active = active
        self.update()

    def set_reference(self, endpoints=None, status=""):
        self._reference = endpoints
        self._reference_status = status
        self.update()

    def set_anonymized(self, enabled):
        self._anonymized = bool(enabled)
        super().setToolTip("详细信息已隐藏（匿名显示）" if enabled and getattr(self, "_private_tooltip", "")
                           else getattr(self, "_private_tooltip", ""))
        self.update()

    def setToolTip(self, text):
        self._private_tooltip = str(text)
        super().setToolTip("详细信息已隐藏（匿名显示）"
                           if getattr(self, "_anonymized", False) and text else str(text))

    def set_mask(self, mask):
        if mask is not None and (not self._has_pixels() or mask.shape != self._vol.array.shape):
            raise ValueError("勾画尺寸与当前影像不一致")
        self._discard_draft()
        self._mask = mask
        self.update()

    def set_ai_overlay(self, overlay):
        """设置独立的 AI 标注叠加层（dict: ldh_mask / step2_labels / detected_levels 等），不改动医生掩码。"""
        self._ai_overlay = overlay
        self.update()

    def set_ai_overlay_visible(self, visible: bool):
        visible = bool(visible)
        if visible != self._ai_overlay_visible:
            self._ai_overlay_visible = visible
            self.update()

    def ai_overlay_visible(self) -> bool:
        return self._ai_overlay_visible

    def set_edit_tool(self, tool):
        if tool not in ("browse", "draw", "brush", "erase"):
            raise ValueError(f"未知勾画工具：{tool}")
        if tool != self._tool:
            self.finish_stroke()
            self._tool = tool
            self.setCursor(Qt.CrossCursor if tool != "browse" else Qt.ArrowCursor)

    def set_brush_diameter(self, diameter_mm):
        self._brush_diameter = max(float(diameter_mm), 0.1)

    def _has_pixels(self):
        return self._vol is not None and self._vol.array is not None and self._vol.array.size

    def _auto_window_from_dicom_or_pixels(self):
        array = self._vol.array
        if array.ndim == 4 and array.shape[-1] == 3 and array.dtype == np.uint8:
            self._ww, self._wc = 255.0, 127.5
            return
        # Use window tags when present, falling back to a robust pixel range.
        import pydicom
        if self._vol.files:
            try:
                ds = pydicom.dcmread(self._vol.files[0], stop_before_pixels=True, force=True)
            except (OSError, ValueError):
                ds = None
            if ds is not None:
                try:
                    ww, wc = float(ds.WindowWidth), float(ds.WindowCenter)
                    if ww >= 1 and np.isfinite(wc) and np.isfinite(ww):
                        self._ww, self._wc = ww, wc
                        return
                except (AttributeError, TypeError, ValueError):
                    pass
                try:
                    lo = float(ds.SmallestImagePixelValue)
                    hi = float(ds.LargestImagePixelValue)
                    if lo < hi:
                        self._ww, self._wc = hi - lo, (hi + lo) / 2
                        return
                except (AttributeError, TypeError, ValueError):
                    pass
        self._window_from_pixels(self._vol.array.shape[0] // 2)

    def _window_from_pixels(self, k):
        lo, hi = np.percentile(self._vol.array[k], (1, 99))
        self._ww = max(float(hi - lo), 1e-6)
        self._wc = float((hi + lo) / 2)

    def auto_window_percentile(self):
        if self._has_pixels():
            self._window_from_pixels(self._k)
            self.update()
            self.window_changed.emit(self._ww, self._wc)

    def _render_qimage(self):
        if not self._has_pixels():
            return None
        arr = self._vol.array[self._k].astype(float)
        lo = self._wc - self._ww / 2
        scaled = np.clip((arr - lo) / self._ww * 255, 0, 255).astype(np.uint8)
        # QImage accepts the explicit stride, with no assumption about 4-byte row alignment.
        if scaled.ndim == 3 and scaled.shape[-1] == 3:
            rgb = np.ascontiguousarray(scaled)
            h, w, _ = rgb.shape
            return QImage(rgb.data, w, h, rgb.strides[0], QImage.Format_RGB888).copy()
        h, w = scaled.shape
        return QImage(scaled.data, w, h, w, QImage.Format_Grayscale8).copy()

    def current_geometry(self):
        if self._vol is None:
            return None
        slices = getattr(self._vol, "slices", ())
        return slices[self._k] if self._k < len(slices) else None

    def pixel_spacing(self):
        frame = self.current_geometry()
        if frame is not None and frame.valid:
            return frame.pixel_i_mm, frame.pixel_j_mm
        spacing = getattr(self._vol, "spacing", (1.0, 1.0))
        return tuple(s if s is not None and np.isfinite(s) and s > 0 else 1.0
                     for s in spacing[:2])

    def measurement_spacing(self):
        frame = self.current_geometry()
        if frame is None or frame.pixel_i_mm is None or frame.pixel_j_mm is None:
            return None
        return frame.pixel_i_mm, frame.pixel_j_mm

    def image_rect(self):
        """Widget rectangle mapping the complete array, including half-pixel edges."""
        if not self._has_pixels():
            return QRectF()
        rows, cols = self._vol.array.shape[1:3]
        di, dj = self.pixel_spacing()
        width, height = cols * di, rows * dj
        scale = min(self.width() / width, self.height() / height) * self._zoom
        w, h = width * scale, height * scale
        return QRectF((self.width() - w) / 2 + self._pan.x(),
                      (self.height() - h) / 2 + self._pan.y(), w, h)

    def pixel_to_widget(self, i, j):
        rect = self.image_rect()
        rows, cols = self._vol.array.shape[1:3]
        return QPointF(rect.left() + (i + 0.5) * rect.width() / cols,
                       rect.top() + (j + 0.5) * rect.height() / rows)

    def widget_to_pixel(self, point, *, clamp=False):
        rect = self.image_rect()
        if rect.isEmpty() or (not clamp and not rect.contains(point)):
            return None
        rows, cols = self._vol.array.shape[1:3]
        i = (point.x() - rect.left()) * cols / rect.width() - 0.5
        j = (point.y() - rect.top()) * rows / rect.height() - 0.5
        return (max(-0.5, min(i, cols - 0.5)), max(-0.5, min(j, rows - 0.5)))

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor("#080D14"))
        image = self._render_qimage()
        if image is None:
            painter.setPen(QColor("#8296AA"))
            painter.drawText(self.rect().adjusted(24, 24, -24, -24),
                             Qt.AlignCenter | Qt.TextWordWrap, self._placeholder)
        else:
            rect = self.image_rect()
            painter.setRenderHint(QPainter.SmoothPixmapTransform, True)
            painter.drawImage(rect, image, QRectF(image.rect()))
            painter.save()
            painter.setClipRect(rect)
            if not self._roi_mode:
                if self._ai_overlay_visible and self._ai_overlay is not None:
                    self._draw_ai_overlay(painter, rect)
                self._draw_mask(painter, rect)
            if self._reference is not None:
                pen = QPen(QColor("#51ecff"), 1.5)
                painter.setPen(pen)
                painter.drawLine(QLineF(*(self.pixel_to_widget(*p) for p in self._reference)))
            if self._extra_references:
                painter.setPen(QPen(QColor("#51ecff"), 1.5))
                for line in self._extra_references:
                    painter.drawLine(QLineF(*(self.pixel_to_widget(*p) for p in line)))
            if self._tool == "draw" and self._stroke_points:
                pts = [self.pixel_to_widget(*p) for p in self._stroke_points]
                if self._tool == "draw" and self._drag_mode is None and self._hover_pixel is not None:
                    pts = [*pts, self.pixel_to_widget(*self._hover_pixel)]
                painter.setRenderHint(QPainter.Antialiasing, True)
                painter.setPen(QPen(QColor("#ffb256"), 1.5))
                for start, end in zip(pts, pts[1:]):
                    painter.drawLine(QLineF(start, end))
                if len(pts) >= 2:
                    close_pen = QPen(QColor("#ffe066"), 1.3, Qt.DashLine)
                    painter.setPen(close_pen)
                    painter.drawLine(QLineF(pts[-1], pts[0]))
                painter.setPen(QPen(QColor("#ffffff"), 1.0))
                painter.setBrush(QColor("#ff6b4a"))
                painter.drawEllipse(pts[0], 3.0, 3.0)
                if len(pts) >= 2:
                    painter.setBrush(QColor("#51ecff"))
                    painter.drawEllipse(pts[-1], 3.0, 3.0)
                painter.setBrush(Qt.NoBrush)
            if self._roi_mode:
                self._draw_roi(painter)
            if self._measure_tool is not None:
                self._draw_measurements(painter)
            painter.restore()
            self._draw_labels(painter)
        painter.setPen(QPen(QColor("#35D0C5" if self._active else "#263446"), 3.0 if self._active else 1.0))
        painter.drawRect(self.rect().adjusted(1, 1, -2, -2))

    def _draw_roi(self, painter):
        if not self._roi_points:
            return
        pts = [self.pixel_to_widget(*p) for p in self._roi_points]
        drawing = not self._roi_closed
        if drawing and self._hover_pixel is not None and self._drag_mode != "roi":
            pts = [*pts, self.pixel_to_widget(*self._hover_pixel)]
        painter.setRenderHint(QPainter.Antialiasing, True)
        painter.setBrush(Qt.NoBrush)
        painter.setPen(QPen(QColor("#ffff00"), 1.4))
        for start, end in zip(pts, pts[1:]):
            painter.drawLine(QLineF(start, end))
        if len(pts) >= 3:
            painter.setPen(QPen(QColor("#ffff00"), 1.4, Qt.SolidLine if not drawing else Qt.DashLine))
            painter.drawLine(QLineF(pts[-1], pts[0]))
        if drawing:
            painter.setPen(QPen(QColor("#ffffff"), 1.0))
            painter.setBrush(QColor("#ffff00"))
            painter.drawEllipse(pts[0], 3.0, 3.0)
            painter.setBrush(Qt.NoBrush)

    def _draw_ai_overlay(self, painter, rect):
        """渲染独立的 Spinodyne AI 标注层：椎体/椎间盘/椎管（半透明+描边+文字标签）与高亮洋红色 LDH 突出物。"""
        data = self._ai_overlay
        if not data or not self._has_pixels():
            return
        rows, cols = self._vol.array.shape[1:3]
        overlay = np.zeros((rows, cols, 4), dtype=np.uint8)
        step2 = data.get("step2_labels")
        ldh = data.get("ldh_mask")
        label_centers = []

        if step2 is not None and self._k < step2.shape[0]:
            s2 = step2[self._k]
            if s2.any():
                # 1=脊髓, 2=椎管/CSF, 11-50=椎体与骶骨, 63-100=椎间盘
                canal = (s2 == 1) | (s2 == 2)
                verts = ((s2 >= 11) & (s2 <= 50))
                discs = ((s2 >= 63) & (s2 <= 100))
                overlay[canal] = (72, 160, 255, 58)
                overlay[verts] = (46, 204, 175, 52)
                overlay[discs] = (88, 224, 120, 82)
                # 椎体与椎间盘加细轮廓线，视觉更利落
                if rows > 2 and cols > 2:
                    for region, edge_rgba in (
                        (verts, (74, 232, 206, 155)),
                        (discs, (124, 250, 156, 195)),
                    ):
                        if region.any():
                            er = region.copy()
                            er[1:-1, 1:-1] &= (
                                region[:-2, 1:-1] & region[2:, 1:-1]
                                & region[1:-1, :-2] & region[1:-1, 2:]
                            )
                            overlay[region & ~er] = edge_rgba

                # 提取腰椎椎体和下腰椎间盘质心用于写解剖文字标签
                _ANAT_NAMES = {
                    32: "T12", 41: "L1", 42: "L2", 43: "L3", 44: "L4", 45: "L5", 50: "S1",
                    91: "T12/L1", 92: "L1/2", 93: "L2/3", 94: "L3/4", 95: "L4/5", 100: "L5/S1",
                }
                for code in np.unique(s2):
                    code_i = int(code)
                    name = _ANAT_NAMES.get(code_i)
                    if not name:
                        continue
                    ys, xs = np.nonzero(s2 == code_i)
                    if ys.size >= 18:
                        is_disc = code_i >= 90
                        label_centers.append((float(xs.mean()), float(ys.mean()), name, is_disc))

        if ldh is not None and self._k < ldh.shape[0]:
            m = ldh[self._k]
            if m.any():
                # 洋红高亮标注 AI 检出的 LDH 突出物，与医生橙黄色掩码形成清晰色差
                overlay[m] = (255, 56, 136, 148)
                if rows > 2 and cols > 2:
                    er = m.copy()
                    er[1:-1, 1:-1] &= (
                        m[:-2, 1:-1] & m[2:, 1:-1] & m[1:-1, :-2] & m[1:-1, 2:]
                    )
                    overlay[m & ~er] = (255, 110, 180, 245)

        if overlay[:, :, 3].any():
            image = QImage(overlay.data, cols, rows, cols * 4, QImage.Format_RGBA8888)
            painter.setRenderHint(QPainter.SmoothPixmapTransform, False)
            painter.drawImage(rect, image, QRectF(image.rect()))

        if label_centers:
            painter.save()
            font = QFont(self.font())
            font.setPointSize(8)
            font.setBold(True)
            painter.setFont(font)
            for cx, cy, name, is_disc in label_centers:
                pt = self.pixel_to_widget(cx, cy)
                painter.setPen(QColor(8, 13, 20, 220))
                painter.drawText(QPointF(pt.x() - 10 + 1, pt.y() + 4 + 1), name)
                painter.setPen(QColor("#9EF8B4" if is_disc else "#B8F6EE"))
                painter.drawText(QPointF(pt.x() - 10, pt.y() + 4), name)
            painter.restore()

    def _draw_mask(self, painter, rect):
        mask = self._draft if self._draft is not None else (
            self._mask[self._k] if self._mask is not None else None)
        if mask is None or not mask.any():
            return
        rows, cols = mask.shape
        overlay = np.zeros((rows, cols, 4), dtype=np.uint8)
        fill_alpha = 88 if self._draft is not None else 115
        overlay[mask] = (255, 176, 74, fill_alpha)
        eroded = mask.copy()
        if rows > 2 and cols > 2:
            eroded[1:-1, 1:-1] &= (
                mask[:-2, 1:-1] & mask[2:, 1:-1] & mask[1:-1, :-2] & mask[1:-1, 2:]
            )
            edge = mask & ~eroded
            overlay[edge] = (255, 196, 88, 210)
        image = QImage(overlay.data, cols, rows, cols * 4, QImage.Format_RGBA8888)
        painter.setRenderHint(QPainter.SmoothPixmapTransform, False)
        painter.drawImage(rect, image, QRectF(image.rect()))

    def dicom_identity_label(self) -> tuple[str, str]:
        """返回当前切片直接来自 DICOM 头 (0010,0010)/(0010,0020) 的姓名与 ID 显示文本及颜色。"""
        if getattr(self, "_anonymized", False):
            return "患者信息已隐藏", "#A7B6C7"
        vol = self._vol
        meta = (vol.meta if vol is not None else None) or {}
        slice_names = meta.get("slice_patient_names") or ()
        slice_ids = meta.get("slice_patient_ids") or ()
        name = str(slice_names[self._k] if self._k < len(slice_names) else (meta.get("patient_name") or "")).strip()
        pid = str(slice_ids[self._k] if self._k < len(slice_ids) else (meta.get("patient_id") or "")).strip()
        mixed = bool(meta.get("mixed_patient_names"))
        if name and pid:
            text = f"DICOM: {name} · ID {pid}"
        elif name:
            text = f"DICOM: {name}"
        elif pid:
            text = f"DICOM: (无姓名) · ID {pid}"
        else:
            text = "DICOM: (无姓名)"
        color = "#F0CB8E" if (mixed or not name) else ("#E8FBF7" if self._active else "#EDF4FB")
        return text, color

    def _draw_labels(self, painter):
        vol = self._vol
        font = QFont(self.font())
        font.setPointSize(9)
        painter.setFont(font)
        metrics = painter.fontMetrics()
        plane = ("派生冠状位" if vol.meta.get("derived")
                 else {"sagittal": "矢状位", "axial": "轴位", "coronal": "冠状位"}.get(vol.plane, "序列"))
        layers = f"{plane} · {self._k + 1}/{vol.array.shape[0]}"
        window = f"W {self._ww:.0f} / L {self._wc:.0f}"
        header = f"{layers}    {window}"
        text_width = self.width() - 32
        accent = "#A8F3E5" if self._active else "#DEE8F3"
        title_rows = [self.dicom_identity_label()]
        if metrics.horizontalAdvance(header) <= text_width:
            title_rows.append((header, accent))
        else:
            title_rows.extend(((layers, accent), (window, "#DEE8F3")))
        description = ("序列名称已隐藏" if getattr(self, "_anonymized", False)
                       else vol.meta.get("series_description"))
        if description:
            title_rows.append((description, "#A7B6C7"))
        self._draw_overlay(painter, title_rows)

        status_rows = []
        if self._ai_overlay_visible and self._ai_overlay is not None and not self._roi_mode:
            detected = "、".join(self._ai_overlay.get("detected_levels") or []) or "未检出阳性"
            ldh = self._ai_overlay.get("ldh_mask")
            cur_px = int(np.count_nonzero(ldh[self._k])) if (ldh is not None and self._k < ldh.shape[0]) else 0
            status_rows.append((f"AI标注开 · 检出: {detected} · 本层突出: {cur_px} px（洋红）", "#FF9AD0"))
        if vol.meta.get("mixed_patient_names") and not getattr(self, "_anonymized", False):
            status_rows.append(("序列内各层 DICOM 姓名不一致", "#F0CB8E"))
        if vol.multi_orientation:
            status_rows.append(("多采集朝向", "#CED9E4"))
        if vol.meta.get("derived"):
            status_rows.append(("由矢状位重采样 · 仅供查看，不可勾画", "#F0CB8E"))
        if vol.repair.has_broken:
            status_rows.append((f"修复 {vol.repair.n_broken}/{vol.repair.n_total} 层（8-bit）", "#F0CB8E"))
        if self._reference_status:
            status = self._reference_status
            lines = status.split(" · ") if metrics.horizontalAdvance(status) > text_width else [status]
            status_rows.extend((line, "#F0CB8E") for line in lines)
        if status_rows:
            self._draw_overlay(painter, status_rows, bottom=True)

    def _draw_overlay(self, painter, rows, *, bottom=False):
        margin, padding_x, padding_y = 8, 8, 5
        metrics = painter.fontMetrics()
        text_width = self.width() - 2 * (margin + padding_x)
        texts = [(metrics.elidedText(text, Qt.ElideRight, text_width), color) for text, color in rows]
        width = max(metrics.horizontalAdvance(text) for text, _ in texts) + 2 * padding_x
        height = len(texts) * metrics.lineSpacing() + 2 * padding_y
        y = self.height() - margin - height if bottom else margin
        painter.save()
        painter.setRenderHint(QPainter.Antialiasing)
        painter.setBrush(QColor(13, 21, 31, 224))
        painter.setPen(QColor(68, 102, 128, 130) if not self._active else QColor(88, 198, 180, 145))
        painter.drawRoundedRect(QRectF(margin, y, width, height), 6, 6)
        baseline = y + padding_y + metrics.ascent()
        for index, (text, color) in enumerate(texts):
            painter.setPen(QColor(color))
            painter.drawText(margin + padding_x, baseline + index * metrics.lineSpacing(), text)
        painter.restore()

    def wheelEvent(self, event):
        if not self._has_pixels():
            return
        dy = event.angleDelta().y()
        if not dy:
            return
        self.activated.emit()
        if event.modifiers() & Qt.ControlModifier:
            self._zoom = float(np.clip(self._zoom * (1.1 ** (dy / 120)), 0.05, 30))
            self.update()
        else:
            step = max(1, abs(dy) // 120)
            self.goto_slice(self._k + (step if dy < 0 else -step))
        event.accept()

    def mousePressEvent(self, event):
        self.activated.emit()
        if not self._has_pixels():
            return
        button, pos = event.button(), event.position()
        self._press = self._drag_start = pos
        self._did_pan = False
        if button == Qt.RightButton:
            self._drag_mode = "wl"
            self._drag_ww, self._drag_wc = self._ww, self._wc
        elif button == Qt.LeftButton and self._roi_mode:
            pixel = self.widget_to_pixel(pos)
            if pixel is not None:
                if (self._roi_drawing() and len(self._roi_points) >= 3
                        and (pos - self.pixel_to_widget(*self._roi_points[0])).manhattanLength() <= 8):
                    self._close_roi()
                    event.accept()
                    return
                self._remember_roi()
                if not self._roi_drawing():
                    self._roi_points = [pixel]
                    self._roi_closed = False
                else:
                    self._roi_points.append(pixel)
                self._roi_dragged = False
                self._drag_mode = "roi"
                self.roi_changed.emit()
                self.update()
        elif button == Qt.LeftButton and self._measure_tool is not None:
            pixel = self.widget_to_pixel(pos)
            if pixel is not None:
                self._measure_press(pixel, pos, event.modifiers())
        elif button == Qt.MiddleButton or (button == Qt.LeftButton and self._tool == "browse"):
            self._drag_mode = "pan"
        elif button == Qt.LeftButton and self._can_edit():
            pixel = self.widget_to_pixel(pos)
            if pixel is not None:
                if (
                    self._tool == "draw"
                    and self._draft is not None
                    and len(self._stroke_points) >= 3
                    and (pos - self.pixel_to_widget(*self._stroke_points[0])).manhattanLength() <= 8
                ):
                    self.finish_stroke(close_contour=True)
                    event.accept()
                    return
                if self._tool == "draw":
                    self._drag_mode = "contour"
                else:
                    self._drag_mode = "stroke"
                self._stroke_dragged = False
                if self._draft is None:
                    self._draft = self._mask[self._k].copy()
                self._update_stroke(pixel)
        event.accept()

    def mouseMoveEvent(self, event):
        pos = event.position()
        delta = pos - self._drag_start
        if self._drag_mode == "wl":
            self._ww = float(np.clip(self._drag_ww * (1 + delta.x() * 0.01), 1e-3, 1e9))
            self._wc = self._drag_wc - delta.y() * 0.5
            self.window_changed.emit(self._ww, self._wc)
        elif self._drag_mode == "pan":
            if self._did_pan or (pos - self._press).manhattanLength() >= 4:
                self._pan += delta
                self._drag_start = pos
                self._did_pan = True
        elif self._drag_mode == "stroke":
            self._update_stroke(self.widget_to_pixel(pos, clamp=True))
        elif self._drag_mode == "roi":
            if self._roi_dragged or (pos - self._press).manhattanLength() >= 3:
                self._roi_dragged = True
                pixel = self.widget_to_pixel(pos, clamp=True)
                if pixel is not None and pixel != self._roi_points[-1]:
                    self._roi_points.append(pixel)
        elif self._drag_mode == "measure":
            # 按住拖动：线段取起止两点，折线沿途取点；角度只支持逐点单击。
            if self._measure_drawing() and self._measure_tool in ("line", "polyline"):
                self._measure_dragged |= (pos - self._press).manhattanLength() >= 3
                pixel = self.widget_to_pixel(pos, clamp=True)
                if self._measure_dragged and pixel is not None:
                    if self._measure_tool == "line":
                        if event.modifiers() & Qt.ShiftModifier:
                            pixel = snap_axis(self._measure_points[0], pixel, self.pixel_spacing())
                        self._measure_points = [self._measure_points[0], pixel]
                    elif pixel != self._measure_points[-1]:
                        self._measure_points.append(pixel)
        elif self._measure_drawing():
            self._measure_hover_raw = self.widget_to_pixel(pos, clamp=True)
            self._hover_pixel = self._measure_candidate(self._measure_hover_raw, event.modifiers())
            self.update()
        elif self._roi_mode and self._roi_drawing():
            self._hover_pixel = self.widget_to_pixel(pos, clamp=True)
            self.update()
        elif self._drag_mode == "contour":
            self._stroke_dragged |= (pos - self._press).manhattanLength() >= 3
            if self._stroke_dragged:
                self._update_stroke(self.widget_to_pixel(pos, clamp=True))
        elif self._tool == "draw" and self._draft is not None:
            self._hover_pixel = self.widget_to_pixel(pos, clamp=True)
            self.update()
        if self._drag_mode is not None:
            self.update()

    def mouseReleaseEvent(self, event):
        drag, self._drag_mode = self._drag_mode, None
        if drag == "roi":
            # 按住拖动 = 自由手绘，松开即闭合；单击 = 多边形逐点，双击/回车/点回起点闭合
            if self._roi_dragged:
                self._close_roi()
            self.update()
            return
        if drag == "measure":
            if (self._measure_dragged and self._measure_tool in ("line", "polyline")
                    and len(self._measure_points) >= 2):
                if self._measure_tool == "line":
                    point = self.widget_to_pixel(event.position(), clamp=True)
                    if point is not None:
                        if event.modifiers() & Qt.ShiftModifier:
                            point = snap_axis(self._measure_points[0], point, self.pixel_spacing())
                        self._measure_points[-1] = point
                self._finish_measure()
            else:
                self.update()
                self.measurement_changed.emit()
            return
        if drag == "stroke":
            self._update_stroke(self.widget_to_pixel(event.position(), clamp=True))
            self.finish_stroke()
        elif drag == "contour" and self._stroke_dragged:
            self._update_stroke(self.widget_to_pixel(event.position(), clamp=True))
            self.finish_stroke(close_contour=True)
        elif drag == "pan" and event.button() == Qt.LeftButton and not self._did_pan:
            pixel = self.widget_to_pixel(event.position())
            if pixel is not None:
                self.pixel_clicked.emit(*pixel)

    def mouseDoubleClickEvent(self, event):
        if self._measure_tool is not None and event.button() == Qt.LeftButton:
            if self._measure_tool == "polyline" and len(self._measure_points) >= 2:
                self._finish_measure()
            event.accept()
            return
        if self._roi_mode and event.button() == Qt.LeftButton:
            if self._roi_drawing():
                self._close_roi()
            event.accept()
            return
        if self._tool == "browse" and event.button() == Qt.LeftButton:
            self._zoom = 1.0
            self._pan = QPointF()
            self.update()
        elif self._tool == "draw" and event.button() == Qt.LeftButton and self._draft is not None:
            self._update_stroke(self.widget_to_pixel(event.position()))
            self.finish_stroke(close_contour=True)
        else:
            self.mousePressEvent(event)

    def keyPressEvent(self, event):
        if self._measure_drawing() and event.key() == Qt.Key_Shift:
            self._hover_pixel = self._measure_candidate(self._measure_hover_raw, Qt.ShiftModifier)
            self.update()
            event.accept()
        elif self._measure_tool is not None and event.key() in (Qt.Key_Return, Qt.Key_Enter):
            if self._measure_tool == "polyline" and len(self._measure_points) >= 2:
                self._finish_measure()
            event.accept()
        elif self._measure_tool is not None and event.key() == Qt.Key_Escape:
            if self._measure_drawing():
                self._cancel_measure_progress()
            else:
                self._measure_selected = None
            self._hover_pixel = None
            self.update()
            self.measurement_changed.emit()
            event.accept()
        elif (self._measure_tool is not None and not self._measure_drawing()
              and event.key() in (Qt.Key_Delete, Qt.Key_Backspace)):
            self._delete_measure()
            event.accept()
        elif self._measure_drawing() and event.key() == Qt.Key_Backspace:
            self.undo_measure()
            event.accept()
        elif self._roi_mode and self._roi_drawing() and event.key() in (Qt.Key_Return, Qt.Key_Enter):
            self._close_roi()
            event.accept()
        elif self._roi_mode and self._roi_points and event.key() in (Qt.Key_Escape, Qt.Key_Delete):
            self.clear_roi()
            event.accept()
        elif self._draft is not None and event.key() == Qt.Key_Escape:
            self.cancel_stroke()
            event.accept()
        elif (self._draft is not None and self._tool == "draw"
              and event.key() in (Qt.Key_Return, Qt.Key_Enter)):
            self.finish_stroke(close_contour=True)
            event.accept()
        else:
            super().keyPressEvent(event)

    def keyReleaseEvent(self, event):
        if self._measure_drawing() and event.key() == Qt.Key_Shift:
            self._hover_pixel = self._measure_hover_raw
            self.update()
            event.accept()
        else:
            super().keyReleaseEvent(event)

    def _can_edit(self):
        frame = self.current_geometry()
        return self._mask is not None and frame is not None and frame.valid and bool(frame.sop_uid)

    def _update_stroke(self, pixel):
        if self._draft is None or pixel is None:
            return
        last = self._stroke_points[-1] if self._stroke_points else pixel
        if self._stroke_points and pixel == last:
            return
        self._stroke_points.append(pixel)
        if self._tool == "draw":
            self._draft[:] = self._mask[self._k]
            if len(self._stroke_points) >= 3:
                _fill_contour(self._draft, self._stroke_points)
        else:
            region, hit = _brush_segment(self._draft, last, pixel,
                                         self._brush_diameter / 2, self.pixel_spacing())
            region[hit] = self._tool == "brush"
        self.stroke_preview.emit(self._k, self._draft)
        self.update()

    def _discard_draft(self):
        self._draft = None
        self._stroke_points = []
        self._hover_pixel = None
        if self._drag_mode in ("contour", "stroke"):
            self._drag_mode = None

    def cancel_stroke(self):
        if self._draft is not None:
            self._discard_draft()
            self.stroke_preview.emit(self._k, self._mask[self._k])
            self.update()

    def finish_stroke(self, *, close_contour=False):
        if self._draft is None:
            return
        if self._tool == "draw" and (not close_contour or len(self._stroke_points) < 3):
            self.cancel_stroke()
            return
        draft = self._draft
        self._discard_draft()
        self.stroke_committed.emit(self._k, draft)
        self.update()

    def goto_slice(self, k):
        if self._has_pixels():
            k = min(max(0, int(k)), self._vol.array.shape[0] - 1)
            if k != self._k:
                self.finish_stroke()
                self._k = k
                self._reset_roi()
                self._cancel_measure_progress()
                self._measure_selected = None
                self.slice_changed.emit(k)
                self.update()

    def current_slice(self):
        return self._k

    def has_slice_draft(self):
        return self._draft is not None or self._roi_drawing() or self._measure_drawing()
