# -*- coding: utf-8 -*-
"""线段、折线和角度的毫米换算，供画布测量与结果表共用。

点用图像像素坐标 (列 i, 行 j) 表示，与 ROI 多边形同一口径；spacing 为 (列间距, 行间距) 毫米。
开放角、Cobb 角及中点连线角采用 Weasis 对交点两侧较远端的夹角口径。
"""
from __future__ import annotations

import math

# 结果表和图像标签里的名称，与测量面板上的按钮名称保持一致。
MEASURE_KINDS = {
    "line": "线段",
    "polyline": "折线",
    "angle": "三点角",
    "open_angle": "开放角",
    "cobb": "Cobb 角",
    "four_point_angle": "中点连线角",
}
# 每种工具单击取点时的最少点数；达到即完成。折线不设上限，由回车或双击结束。
MIN_POINTS = {
    "line": 2, "angle": 3, "polyline": 2,
    "open_angle": 4, "cobb": 4, "four_point_angle": 8,
}
ANGLE_TOOLS = frozenset(("angle", "open_angle", "cobb", "four_point_angle"))


def segment_length_mm(start, end, spacing) -> float:
    di, dj = spacing
    return math.hypot((end[0] - start[0]) * di, (end[1] - start[1]) * dj)


def polyline_length_mm(points, spacing) -> float:
    return float(sum(segment_length_mm(a, b, spacing) for a, b in zip(points, points[1:])))


def angle_deg(first, vertex, last, spacing) -> float:
    """以 vertex 为顶点的夹角（度），单击顺序为 起点、顶点、终点。"""
    di, dj = spacing
    ax, ay = (first[0] - vertex[0]) * di, (first[1] - vertex[1]) * dj
    cx, cy = (last[0] - vertex[0]) * di, (last[1] - vertex[1]) * dj
    norm = math.hypot(ax, ay) * math.hypot(cx, cy)
    if norm <= 0.0:
        return 0.0
    return math.degrees(math.acos(max(-1.0, min(1.0, (ax * cx + ay * cy) / norm))))


def _cross(first, second):
    return first[0] * second[1] - first[1] * second[0]


def _physical_vector(start, end, spacing):
    di, dj = spacing
    vector = ((end[0] - start[0]) * di, (end[1] - start[1]) * dj)
    if (di <= 0 or dj <= 0 or not all(math.isfinite(value) for value in (*spacing, *vector))
            or math.hypot(*vector) == 0):
        return None
    return vector


def open_angle_deg(points, spacing) -> float | None:
    """AB、CD 各点两端，共四点；取交点朝各段较远端的夹角，范围为 0–180°。

    按 Weasis OpenAngleToolGraphic 的口径，Cobb 角也使用这个值。
    平行或共线为 0°，任一边退化或物理间距无效时返回 None。
    """
    if len(points) < 4:
        return None
    a, b, c, d = points[:4]
    u, v = _physical_vector(a, b, spacing), _physical_vector(c, d, spacing)
    if u is None or v is None:
        return None
    u_length, v_length = math.hypot(*u), math.hypot(*v)
    u_unit = (u[0] / u_length, u[1] / u_length)
    v_unit = (v[0] / v_length, v[1] / v_length)
    cross = _cross(u_unit, v_unit)
    if abs(cross) <= 1e-12:
        return 0.0
    # 仅求交点在线段上的参数，不构造可能很远的交点坐标。
    offset = ((c[0] - a[0]) * spacing[0], (c[1] - a[1]) * spacing[1])
    r = _cross(offset, v_unit) / (u_length * cross)
    s = _cross(offset, u_unit) / (v_length * cross)
    if not math.isfinite(r) or not math.isfinite(s):
        return None
    # 与上游相同：两端等距时选该段的第一个端点。
    sign_u = 1.0 if r < 0.5 else -1.0
    sign_v = 1.0 if s < 0.5 else -1.0
    dot = (u_unit[0] * v_unit[0] + u_unit[1] * v_unit[1]) * sign_u * sign_v
    return math.degrees(math.atan2(abs(cross), dot))


def _midpoint(first, second):
    return ((first[0] + second[0]) / 2, (first[1] + second[1]) / 2)


def four_point_angle_deg(points, spacing) -> float | None:
    """依次点 AB、CD、EF、GH 共八个端点，测四个中点所定义的两条中线夹角。"""
    if len(points) < 8:
        return None
    pairs = [(points[i], points[i + 1]) for i in range(0, 8, 2)]
    if any(_physical_vector(start, end, spacing) is None for start, end in pairs):
        return None
    midpoints = [_midpoint(start, end) for start, end in pairs]
    return open_angle_deg(midpoints, spacing)


def measurement_segments(kind, points) -> list:
    """供绘制及命中检查使用的独立线段；部分完成的工具仅返回已有的完整段。"""
    if kind == "line":
        return [(points[0], points[1])] if len(points) >= 2 else []
    if kind in ("angle", "polyline"):
        used = points[:3] if kind == "angle" else points
        return list(zip(used, used[1:]))
    if kind in ("open_angle", "cobb"):
        return [(points[i], points[i + 1]) for i in range(0, min(len(points), 4) - 1, 2)]
    if kind == "four_point_angle":
        segments = []
        for index in range(0, min(len(points), 8) - 1, 2):
            segments.append((points[index], points[index + 1]))
            if index % 4 == 2:
                segments.append((_midpoint(points[index - 2], points[index - 1]),
                                 _midpoint(points[index], points[index + 1])))
        return segments
    return []


def snap_axis(start, end, spacing) -> tuple:
    """将终点投影到经过起点的最近水平或垂直轴，按毫米比较，等距时选水平。"""
    dx = abs((end[0] - start[0]) * spacing[0])
    dy = abs((end[1] - start[1]) * spacing[1])
    return (end[0], start[1]) if dx >= dy else (start[0], end[1])


def measure_values(kind: str, points, spacing) -> dict:
    """返回 {"kind": 名称, "length_mm": …, "angle_deg": …}；不适用的量为 None。"""
    length = angle = None
    if kind == "angle" and len(points) >= 3:
        angle = angle_deg(points[0], points[1], points[2], spacing)
    elif kind in ("open_angle", "cobb"):
        angle = open_angle_deg(points, spacing)
    elif kind == "four_point_angle":
        angle = four_point_angle_deg(points, spacing)
    elif kind == "line" and len(points) >= 2:
        length = segment_length_mm(points[0], points[1], spacing)
    elif kind == "polyline" and len(points) >= 2:
        length = polyline_length_mm(points, spacing)
    return {"kind": MEASURE_KINDS.get(kind, kind), "length_mm": length, "angle_deg": angle}


def format_measure(kind: str, points, spacing) -> str:
    values = measure_values(kind, points, spacing)
    if values["angle_deg"] is not None:
        return f"{values['angle_deg']:.1f}°"
    if values["length_mm"] is not None:
        return f"{values['length_mm']:.2f} mm"
    return ""


def hit_test_segment(point, start, end, radius) -> bool:
    """点到线段 start–end 的距离是否不超过 radius（均为同一像素坐标系）。"""
    px, py = point
    sx, sy = start
    ex, ey = end
    dx, dy = ex - sx, ey - sy
    length2 = dx * dx + dy * dy
    t = 0.0 if length2 <= 0.0 else max(0.0, min(1.0, ((px - sx) * dx + (py - sy) * dy) / length2))
    return math.hypot(px - (sx + t * dx), py - (sy + t * dy)) <= radius
