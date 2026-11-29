# -*- coding: utf-8 -*-
"""测量面板新增功能的界面回归：撤销/恢复/清空三个键、开放角/Cobb 角/中点连线角、Shift 锁定水平或竖直。

影像、窗口和基础操作复用 test_reader_features_offscreen 的合成数据与辅助函数。
"""
from __future__ import annotations

import math
import os
import sys
import tempfile
from pathlib import Path

import numpy as np
from PySide6.QtCore import QEvent, QPointF, Qt
from PySide6.QtGui import QMouseEvent
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

sys.path.insert(0, str(Path(__file__).resolve().parent))

import test_gui_offscreen as base
import test_reader_features_offscreen as features
from app.main_window import MainWindow
from spine_reader.measure_geometry import MEASURE_KINDS, measure_values, open_angle_deg

SHIFT = Qt.ShiftModifier
CTRL = Qt.ControlModifier
TOL = 0.06          # 点击位置取整到屏幕像素后，取到的像素坐标与整数格之间的最大偏差


def _kinds(canvas):
    return [item["kind"] for item in canvas.slice_measurements()]


def _points(canvas):
    return canvas.current_measurement()["points"]


def _value(kind, points, spacing):
    return measure_values(kind, points, spacing)["angle_deg"]


def _click(canvas, i, j, *, shift=False):
    """在整数像素位置点击（可按住 Shift），返回画布实际采用的像素坐标。

    取点中返回最后一个草稿点，取满点数后返回这条测量的最后一个点；
    按住 Shift 时返回的是锁定之后的点，而不是点击位置的原始像素。
    """
    pos = canvas.pixel_to_widget(i, j).toPoint()
    QTest.mouseClick(canvas, Qt.LeftButton, SHIFT if shift else Qt.NoModifier, pos)
    if canvas._measure_drawing():
        return canvas._measure_points[-1]
    return canvas.current_measurement()["points"][-1]


def _move(canvas, i, j, modifiers=Qt.NoModifier):
    """发送带修饰键的鼠标移动事件（QTest.mouseMove 不能带修饰键）。"""
    local = canvas.pixel_to_widget(i, j)
    event = QMouseEvent(QEvent.MouseMove, local, QPointF(canvas.mapToGlobal(local.toPoint())),
                        Qt.NoButton, Qt.LeftButton, modifiers)
    QApplication.sendEvent(canvas, event)


def _vertical(start, end):
    assert abs(end[0] - start[0]) < TOL, f"应为竖直线：{start} -> {end}"


def _horizontal(start, end):
    assert abs(end[1] - start[1]) < TOL, f"应为水平线：{start} -> {end}"


def _check_history_buttons(window):
    """撤销、恢复、清空本层三个键：启用状态与实际效果。"""
    sag = window._canvases["sagittal"]
    window._set_active("sagittal")
    undo, redo, clear = (window.measure_undo_button, window.measure_redo_button, window.measure_clear_button)
    panel = window.measurement_panel
    assert (undo.text(), redo.text(), clear.text()) == ("撤销", "恢复", "清空本层")
    assert all(button.isVisible() for button in (undo, redo, clear))
    assert not (undo.isEnabled() or redo.isEnabled() or clear.isEnabled())
    rows_before = len(window._results().rows)
    mask_before = panel.mask.copy()
    roi = [(4, 4), (8, 4), (8, 8)]

    features._tool(window, "line")
    assert not (undo.isEnabled() or redo.isEnabled() or clear.isEnabled())      # 还没有任何测量

    # 画一条线：撤销和清空可用，恢复不可用。撤销后测量消失，恢复后原样回来。
    line = [features._click(sag, 10, 10), features._click(sag, 13, 14)]
    assert undo.isEnabled() and clear.isEnabled() and not redo.isEnabled()
    QTest.mouseClick(undo, Qt.LeftButton)
    assert sag.slice_measurements() == [] and not undo.isEnabled() and not clear.isEnabled()
    assert redo.isEnabled()
    QTest.mouseClick(redo, Qt.LeftButton)
    assert _kinds(sag) == ["line"] and undo.isEnabled() and not redo.isEnabled()
    np.testing.assert_allclose(_points(sag), line)

    # 再画一个角度：逐步撤销、逐步恢复，先后顺序保持。
    features._tool(window, "angle")
    for i, j in ((6, 24), (14, 24), (14, 30)):
        features._click(sag, i, j)
    assert _kinds(sag) == ["line", "angle"]
    QTest.mouseClick(undo, Qt.LeftButton)
    assert _kinds(sag) == ["line"] and redo.isEnabled()
    QTest.mouseClick(undo, Qt.LeftButton)
    assert _kinds(sag) == [] and redo.isEnabled() and not undo.isEnabled()
    QTest.mouseClick(redo, Qt.LeftButton)
    QTest.mouseClick(redo, Qt.LeftButton)
    assert _kinds(sag) == ["line", "angle"] and not redo.isEnabled()

    # 清空本层：一次清掉当前层的全部测量；一次撤销即整体恢复。
    QTest.mouseClick(clear, Qt.LeftButton)
    assert sag.slice_measurements() == [] and not clear.isEnabled() and undo.isEnabled()
    QTest.mouseClick(undo, Qt.LeftButton)
    assert _kinds(sag) == ["line", "angle"]

    # 删除可以撤销。Ctrl+Z 逐步撤销，Ctrl+Y 和 Ctrl+Shift+Z 都能恢复。
    base._mouse(sag, 14, 24)                          # 点中角度的顶点
    assert sag.current_measurement()["kind"] == "angle"
    QTest.keyClick(sag, Qt.Key_Delete)
    assert _kinds(sag) == ["line"] and undo.isEnabled() and not redo.isEnabled()
    QTest.keyClick(sag, Qt.Key_Z, CTRL)               # 撤销删除
    assert _kinds(sag) == ["line", "angle"]
    QTest.keyClick(sag, Qt.Key_Z, CTRL)               # 撤销画角度
    assert _kinds(sag) == ["line"]
    QTest.keyClick(sag, Qt.Key_Y, CTRL)               # 恢复画角度
    assert _kinds(sag) == ["line", "angle"]
    QTest.keyClick(sag, Qt.Key_Z, CTRL | SHIFT)       # 恢复删除
    assert _kinds(sag) == ["line"] and not redo.isEnabled()

    # 取点中：撤销退回刚取的点，恢复把它取回来。
    features._tool(window, "line")
    draft = features._click(sag, 24, 6)
    assert sag._measure_drawing() and undo.isEnabled() and not redo.isEnabled()
    QTest.mouseClick(undo, Qt.LeftButton)
    assert not sag._measure_drawing() and redo.isEnabled()
    QTest.mouseClick(redo, Qt.LeftButton)
    assert sag._measure_drawing() and undo.isEnabled() and not redo.isEnabled()
    np.testing.assert_allclose(sag._measure_points, [draft])
    # 取点中清空：放弃未完成的取点，并清掉当前层已完成的测量；撤销只恢复完成的测量。
    QTest.mouseClick(clear, Qt.LeftButton)
    assert not sag._measure_drawing() and _kinds(sag) == [] and undo.isEnabled()
    assert not clear.isEnabled()
    QTest.mouseClick(undo, Qt.LeftButton)
    assert _kinds(sag) == ["line"] and not sag._measure_drawing()

    # 撤销之后有了新操作，就不能再恢复到原来的分支。
    QTest.mouseClick(undo, Qt.LeftButton)              # 再撤销一步：被删除的角度回来
    assert _kinds(sag) == ["line", "angle"] and redo.isEnabled()
    features._click(sag, 20, 20)
    features._click(sag, 24, 24)                       # 新画一条线
    assert _kinds(sag) == ["line", "angle", "line"] and not redo.isEnabled()
    new_line = _points(sag)

    # 历史按层隔离：另一层上没有可撤销的操作，回到本层后仍然可以撤销。
    layer = sag.current_slice()
    other = (layer + 1) % sag._vol.array.shape[0]
    sag.goto_slice(other)
    assert not (undo.isEnabled() or redo.isEnabled() or clear.isEnabled())
    features._click(sag, 6, 6)
    features._click(sag, 10, 10)
    assert undo.isEnabled() and clear.isEnabled()
    QTest.mouseClick(clear, Qt.LeftButton)
    assert sag.slice_measurements() == []
    QTest.mouseClick(undo, Qt.LeftButton)
    assert len(sag.slice_measurements()) == 1
    sag.goto_slice(layer)
    assert undo.isEnabled() and clear.isEnabled() and not redo.isEnabled()
    np.testing.assert_allclose(_points(sag), new_line)

    # 三个键作用于当前窗格：切到没有测量的轴位窗格时都不可用。
    window._set_active("axial")
    assert not (undo.isEnabled() or redo.isEnabled() or clear.isEnabled())
    window._set_active("sagittal")
    assert undo.isEnabled() and clear.isEnabled()

    # 退出测量模式后三个键不可用，重新进入后恢复可用。
    features._tool(window, None)
    assert not (undo.isEnabled() or redo.isEnabled() or clear.isEnabled())
    features._tool(window, "line")
    assert undo.isEnabled() and clear.isEnabled()

    # 这些操作不碰结果表、突出物掩膜和 ROI。
    assert len(window._results().rows) == rows_before
    np.testing.assert_array_equal(panel.mask, mask_before)
    sag.set_roi_points(roi)
    QTest.mouseClick(clear, Qt.LeftButton)
    assert sag.roi_points() == roi and sag.slice_measurements() == []
    sag.clear_roi()

    # 换序列后测量和历史一并清空。
    features._open(window, features._exam_item(window, features.SECOND_ID))
    window._set_active("sagittal")
    assert sag.measure_tool() == "line" and sag.slice_measurements() == []
    assert not (undo.isEnabled() or redo.isEnabled() or clear.isEnabled())
    features._tool(window, None)


def _check_angle_tools(window):
    """Weasis 的另外三种角度工具：开放角、Cobb 角、中点连线角。"""
    sag = window._canvases["sagittal"]
    window._set_active("sagittal")
    spacing = sag.pixel_spacing()                    # 列 0.8 mm，行 1.3 mm
    assert {kind: button.text() for kind, button in window.measure_buttons.items()} == {
        "line": "线段", "angle": "三点角", "polyline": "折线",
        "open_angle": "开放角", "cobb": "Cobb 角", "four_point_angle": "中点连线角"}
    # 结果表和图像标签里的名称必须与面板按钮一致，同一个工具不能有两个名字。
    assert all(MEASURE_KINDS[kind] == window._MEASURE_PALETTE[kind][0] for kind in window.measure_buttons)
    assert all("Shift" in window.measure_buttons[kind].toolTip()
               for kind in ("angle", "open_angle", "cobb", "four_point_angle"))

    # 开放角：每条线点两个端点，共四点；取两条线延长后的交点朝两段较远端的夹角。
    features._tool(window, "open_angle")
    assert window.measure_buttons["open_angle"].isChecked() and "Shift" in window.measure_hint.text()
    points = [features._click(sag, 6, 20), features._click(sag, 16, 20)]
    assert sag._measure_drawing() and sag.slice_measurements() == []   # 第一条线画完，还在取点
    points += [features._click(sag, 14, 6), features._click(sag, 18, 14)]
    item = sag.current_measurement()
    assert item["kind"] == "open_angle" and not sag._measure_drawing()
    np.testing.assert_allclose(item["points"], points)
    # 第一条线水平；第二条线从右上向右下延伸，交点落在第一条线右端之外，夹角约 73°。
    value = _value("open_angle", points, spacing)
    assert 70 < value < 75, value
    features._record(window, sag)
    row = features._last_row(window)
    assert (row["measure_kind"], row["length_mm"]) == ("开放角", None)
    assert abs(row["angle_deg"] - value) < 1e-9
    # 点中其中一条线即选中这条测量；Delete 删除。
    base._mouse(sag, 16, 20)
    assert sag.current_measurement()["kind"] == "open_angle" and sag._measure_selected is not None
    QTest.keyClick(sag, Qt.Key_Delete)
    assert sag.slice_measurements() == []

    # Cobb 角：取值口径与开放角相同，常用于沿上下终板各画一条线。
    features._tool(window, "cobb")
    assert window.measure_buttons["cobb"].isChecked() and "Cobb 角" in window.measure_hint.text()
    points = [features._click(sag, i, j) for i, j in ((6, 26), (14, 26), (18, 30), (28, 29))]
    item = sag.current_measurement()
    assert item["kind"] == "cobb"
    value = _value("cobb", points, spacing)
    assert 8 < value < 11, value                        # 两条线近乎平行
    assert abs(value - open_angle_deg(points, spacing)) < 1e-9
    features._record(window, sag)
    row = features._last_row(window)
    assert (row["measure_kind"], row["length_mm"]) == ("Cobb 角", None)
    assert abs(row["angle_deg"] - value) < 1e-9

    # 中点连线角：依次画四条短线，前两条和后两条各取中点连成中线，量两条中线的夹角。
    features._tool(window, "four_point_angle")
    assert window.measure_buttons["four_point_angle"].isChecked()
    positions = ((3, 30), (3, 35), (9, 30), (9, 35), (13, 33), (19, 33), (15, 35), (21, 35))
    points = []
    for index, (i, j) in enumerate(positions):
        points.append(features._click(sag, i, j))
        assert sag._measure_drawing() == (index < 7), index
    item = sag.current_measurement()
    assert item["kind"] == "four_point_angle" and len(item["points"]) == 8
    np.testing.assert_allclose(item["points"], points)
    value = _value("four_point_angle", points, spacing)
    assert 119 < value < 124, value                      # 第一条中线水平，第二条向右下倾斜
    features._record(window, sag)
    row = features._last_row(window)
    assert (row["measure_kind"], row["length_mm"]) == ("中点连线角", None)
    assert abs(row["angle_deg"] - value) < 1e-9
    # 中线也能点中（第一条中线在第 32.5 行）。
    QTest.mouseClick(sag, Qt.LeftButton, pos=sag.pixel_to_widget(6, 32.5).toPoint())
    assert sag.current_measurement()["kind"] == "four_point_angle" and sag._measure_selected is not None

    # 同一条线的两个端点重合时忽略这次点击，取点继续。
    QTest.keyClick(sag, Qt.Key_Delete)
    features._click(sag, 6, 6)
    features._click(sag, 6, 6)
    assert sag._measure_drawing() and len(sag._measure_points) == 1

    features._tool(window, None)
    for canvas in window._canvases.values():
        canvas.clear_measurements()


def _check_shift_lock(window):
    """按住 Shift 取点：当前线段锁为影像的水平线或竖直线（按毫米取较近的一个）。"""
    sag = window._canvases["sagittal"]
    window._set_active("sagittal")
    spacing = sag.pixel_spacing()
    slope = math.degrees(math.atan2(12 * spacing[1], 10 * spacing[0]))   # 横 10 列、纵 12 行的斜线

    features._tool(window, "line")
    # 不按 Shift：斜线保持原样。
    start = _click(sag, 10, 10)
    end = _click(sag, 14, 14)
    assert abs(end[0] - start[0]) > 1 and abs(end[1] - start[1]) > 1
    # 竖直偏差 5.2 mm 大于水平偏差 3.2 mm：锁成竖直。
    sag.clear_measurements()
    start = _click(sag, 10, 10)
    _vertical(start, _click(sag, 14, 14, shift=True))
    # 水平偏差 3.2 mm 大于竖直偏差 1.3 mm：锁成水平。
    sag.clear_measurements()
    start = _click(sag, 10, 10)
    _horizontal(start, _click(sag, 14, 11, shift=True))

    # 按住左键拖画：拖动过程中的预览线和松开时的结果都锁定。
    sag.clear_measurements()
    press = sag.pixel_to_widget(20, 20).toPoint()
    QTest.mousePress(sag, Qt.LeftButton, SHIFT, press)
    start = sag.widget_to_pixel(press)
    assert sag._measure_drawing() and sag._drag_mode == "measure"
    QTest.mouseMove(sag, sag.pixel_to_widget(24, 26).toPoint())
    assert sag._measure_drawing()
    _move(sag, 24, 26, SHIFT)
    moving = sag._measure_points[-1]
    _vertical(start, moving)
    QTest.mouseRelease(sag, Qt.LeftButton, SHIFT, sag.pixel_to_widget(24, 26).toPoint())
    assert _kinds(sag) == ["line"] and not sag._measure_drawing()
    _vertical(*_points(sag))
    assert abs(_points(sag)[1][1] - moving[1]) < TOL

    # 取点中的预览线：按下 Shift 时锁定，松开后回到原位置。
    sag.clear_measurements()
    start = _click(sag, 10, 10)
    QTest.mouseMove(sag, sag.pixel_to_widget(14, 14).toPoint())
    raw = sag._measure_hover_raw
    assert raw is not None and sag._hover_pixel == raw
    sag.setFocus()
    QTest.keyPress(sag, Qt.Key_Shift)
    _vertical(start, sag._hover_pixel)
    assert abs(sag._hover_pixel[1] - raw[1]) < TOL
    QTest.keyRelease(sag, Qt.Key_Shift)
    assert sag._hover_pixel == raw

    # 三点角：两条边都按住 Shift 取点，只能是 90°。
    sag.clear_measurements()
    features._tool(window, "angle")
    first = _click(sag, 6, 20)
    vertex = _click(sag, 14, 14, shift=True)          # 相对起点：竖直偏差 7.8 mm 大于水平偏差 6.4 mm
    _vertical(first, vertex)
    end = _click(sag, 16, 10, shift=True)             # 相对顶点：水平偏差 8 mm 大于竖直偏差 5.2 mm
    _horizontal(vertex, end)
    points = _points(sag)
    np.testing.assert_allclose(points, [first, vertex, end])
    assert abs(_value("angle", points, spacing) - 90.0) < 1e-6

    # 一条边自由画，另一条边用 Shift 锁成水平：量的是这条斜线与水平面的夹角。
    sag.clear_measurements()
    _click(sag, 10, 20)
    vertex = _click(sag, 20, 8)
    end = _click(sag, 14, 10, shift=True)             # 锁成水平，指向左侧
    _horizontal(vertex, end)
    points = _points(sag)
    assert abs(_value("angle", points, spacing) - slope) < 1.5
    # 锁成竖直（指向下方）：量的是同一条斜线与垂直面的夹角。
    sag.clear_measurements()
    _click(sag, 10, 20)
    vertex = _click(sag, 20, 8)
    end = _click(sag, 22, 14, shift=True)
    _vertical(vertex, end)
    points = _points(sag)
    assert abs(_value("angle", points, spacing) - (90.0 - slope)) < 1.5
    features._record(window, sag)
    assert abs(features._last_row(window)["angle_deg"] - _value("angle", points, spacing)) < 1e-9

    # 开放角：每条线的终点可以锁定；第二条线的起点没有参照，按住 Shift 也不变。
    sag.clear_measurements()
    features._tool(window, "open_angle")
    a = _click(sag, 6, 20)
    b = _click(sag, 14, 16, shift=True)
    _horizontal(a, b)
    c = _click(sag, 20, 10, shift=True)
    np.testing.assert_allclose(c, features._pixel_at(sag, 20, 10))
    d = _click(sag, 24, 18, shift=True)
    _vertical(c, d)
    assert _kinds(sag) == ["open_angle"]
    assert abs(_value("open_angle", _points(sag), spacing) - 90.0) < 1e-6

    # Cobb 角：第一条线锁成水平，第二条线自由画，得到它与水平面的夹角。
    # 交点落在第一条线的右半段和第二条线的左半段，两条线离交点较远的端点都在右侧。
    sag.clear_measurements()
    features._tool(window, "cobb")
    a = _click(sag, 21, 26)
    b = _click(sag, 29, 22, shift=True)
    _horizontal(a, b)
    _click(sag, 20, 30)
    _click(sag, 30, 21)
    assert _kinds(sag) == ["cobb"]
    assert abs(_value("cobb", _points(sag), spacing)
               - math.degrees(math.atan2(9 * spacing[1], 10 * spacing[0]))) < 1.5

    # 中点连线角：四条短线的终点都可以锁定。
    sag.clear_measurements()
    features._tool(window, "four_point_angle")
    pairs = []
    for free, locked in (((4, 20), (8, 24)), ((10, 20), (14, 24)),
                         ((16, 14), (20, 12)), ((22, 14), (26, 12))):
        start = _click(sag, *free)
        pairs.append((start, _click(sag, *locked, shift=True)))
    for start, end in pairs[:2]:
        _vertical(start, end)
    for start, end in pairs[2:]:
        _horizontal(start, end)
    assert _kinds(sag) == ["four_point_angle"]

    features._tool(window, None)
    for canvas in window._canvases.values():
        canvas.clear_measurements()


def main():
    QApplication.instance() or QApplication(sys.argv)
    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp)
        # 患者分组和日志都写到临时目录，不碰本机的真实设置。
        os.environ["LOCALAPPDATA"] = str(root / "settings")
        first = base._make_exam(root, "20240121", True, patient_id=features.FIRST_ID)
        second = base._make_exam(root, "20241122", False, patient_id=features.SECOND_ID)
        features._name_exam(first, features.FIRST_NAME, features.FIRST_ID)
        features._name_exam(second, features.SECOND_NAME, features.SECOND_ID)
        catalog = base.load_catalog_module().build_catalog(root)
        store = base.MeasurementStore(root=root / "records", legacy_root=root / "legacy")
        window = MainWindow(data_root=root, autoload_catalog=False, measurement_store=store,
                            measurement_rater=base.SESSION_RATER)
        window.show()
        window._on_catalog_done(catalog)
        features._open(window, features._exam_item(window, features.FIRST_ID))
        _check_history_buttons(window)
        _check_angle_tools(window)
        _check_shift_lock(window)
        features._close(window)
    print("Measure tools passed: undo / redo / clear buttons, open angle, Cobb angle, "
          "midline angle, and Shift locking to horizontal or vertical.")


if __name__ == "__main__":
    main()
