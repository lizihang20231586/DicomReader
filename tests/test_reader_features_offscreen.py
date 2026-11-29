# -*- coding: utf-8 -*-
"""新增功能的界面回归：长度角度测量、派生冠状位、双向定位、匿名显示、运行日志。

影像和基础操作复用 test_gui_offscreen 的合成数据与辅助函数，两份测试的几何口径一致。
合成影像带虚构的姓名和编号，用来验证匿名显示与日志脱敏。
"""
from __future__ import annotations

import json
import logging
import os
import sys
import tempfile
from dataclasses import replace
from pathlib import Path

import numpy as np
import pydicom
from PySide6.QtCore import Qt
from PySide6.QtGui import QImage
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QToolBar

sys.path.insert(0, str(Path(__file__).resolve().parent))

import test_gui_offscreen as base
from app.main_window import MainWindow, ROLE_DATA, ROLE_KIND
from spine_reader import geometry
from spine_reader import patient_groups as groups
from spine_reader.measure_geometry import measure_values

# 虚构的测试身份。姓名不带 ^：DICOM 姓名里的 ^ 会被清理成空格。
FIRST_NAME, FIRST_ID = "测试甲", "DEMO-A"
SECOND_NAME, SECOND_ID = "测试乙", "DEMO-B"
HIDDEN = "已隐藏（匿名显示）"


def _name_exam(exam, name, patient_id):
    """给合成影像写上虚构的姓名、编号和出生日期（声明 UTF-8，中文才能正确存取）。"""
    for path in Path(exam["exam_dir"]).rglob("*.dcm"):
        ds = pydicom.dcmread(path)
        ds.SpecificCharacterSet = "ISO_IR 192"
        ds.PatientName, ds.PatientID, ds.PatientBirthDate = name, patient_id, "19600101"
        ds.save_as(path, enforce_file_format=True)


def _patient_item(window, patient_id):
    for item in window._patient_items:
        if (item.data(0, ROLE_DATA) or {}).get("patient_id") == patient_id:
            return item
    raise AssertionError(f"目录里没有编号 {patient_id} 的患者")


def _exam_item(window, patient_id):
    """患者下面第一次检查的目录项（每位合成患者只有一次检查）。"""
    item = _patient_item(window, patient_id)
    assert item.childCount() == 1 and item.child(0).data(0, ROLE_KIND) == "exam"
    return item.child(0)


def _open(window, exam_item):
    window.tree.setCurrentItem(exam_item)
    base._wait(lambda: window._exam is not None and window._ready and not window._load_requests)
    assert window._exam_item is exam_item, "没有打开目标检查"
    assert window._volumes.get("sagittal") is not None


def _pixel_at(canvas, i, j):
    """点击整数像素位置时，画布实际取到的像素坐标（点击位置会取整到屏幕像素）。"""
    return canvas.widget_to_pixel(canvas.pixel_to_widget(i, j).toPoint())


def _click(canvas, i, j):
    base._mouse(canvas, i, j)
    return _pixel_at(canvas, i, j)


def _drag(canvas, start, end):
    QTest.mousePress(canvas, Qt.LeftButton, pos=canvas.pixel_to_widget(*start).toPoint())
    middle = ((start[0] + end[0]) / 2, (start[1] + end[1]) / 2)
    for point in (middle, end):
        QTest.mouseMove(canvas, canvas.pixel_to_widget(*point).toPoint())
    QTest.mouseRelease(canvas, Qt.LeftButton, pos=canvas.pixel_to_widget(*end).toPoint())


def _tool(window, kind):
    button = window.measure_exit_button if kind is None else window.measure_buttons[kind]
    if button.isEnabled():
        QTest.mouseClick(button, Qt.LeftButton)
    assert window.canvas.measure_tool() == kind


def _last_row(window):
    return window._results().rows[-1]


def _record(window, canvas):
    """按 Ctrl+M 记录几何结果，焦点保留在阅片窗。"""
    canvas.setFocus()
    QTest.keyClick(canvas, Qt.Key_M, Qt.ControlModifier)
    QApplication.processEvents()
    assert not window._results_window.isVisible()


def _axial_index_at_z(window, z):
    return next(k for k, frame in enumerate(window._volumes["axial"].slices)
                if abs(frame.origin[2] - z) < 1e-6)


def _meta(window, key):
    for row in range(window.meta_table.rowCount()):
        if window.meta_table.item(row, 0).text() == key:
            return window.meta_table.item(row, 1).text()
    raise AssertionError(f"元数据里没有「{key}」这一行")


def _tree_texts(window):
    return [item.text(0) for item in window._patient_items]


def _close(window):
    window.close()
    base._wait(lambda: not window.isVisible())


def _check_toolbars(window):
    """新增控件不能把任何一行工具栏挤进溢出菜单。"""
    QApplication.processEvents()
    for toolbar in window.findChildren(QToolBar):
        assert toolbar.sizeHint().width() <= toolbar.width(), (
            toolbar.objectName(), toolbar.sizeHint().width(), toolbar.width())


def _check_measure(window):
    sag, ax = (window._canvases[role] for role in ("sagittal", "axial"))
    panel = window.measurement_panel
    assert all(button.isVisible() and button.isEnabled() and not button.isChecked()
               for button in window.measure_buttons.values())
    assert not window.measure_record_button.isEnabled() and not window.measure_exit_button.isEnabled()
    assert all(canvas.measure_tool() is None for canvas in window._canvases.values())
    mask_before = panel.mask.copy()
    spacing = sag.pixel_spacing()

    # 线段：点两个点。取点不触发定位，也不写突出物掩膜。
    _tool(window, "line")
    assert window.measure_buttons["line"].isChecked() and "两个端点" in window.measure_hint.text()
    assert all(canvas.measure_tool() == "line" for canvas in window._canvases.values())
    assert sag._tool == "browse" and panel.tools["browse"].isChecked()
    assert not window.roi_button.isChecked()
    axial_k, layer = ax.current_slice(), sag.current_slice()
    points = [_click(sag, 10, 10), _click(sag, 13, 14)]
    line = sag.current_measurement()
    assert (line["kind"], line["slice_index"]) == ("line", layer)
    np.testing.assert_allclose(line["points"], points)
    assert line["sop_uid"] == sag.current_geometry().sop_uid
    values = measure_values("line", points, spacing)
    assert 5.5 < values["length_mm"] < 6.0                    # 3 列 × 0.8 与 4 行 × 1.3 的斜边
    assert ax.current_slice() == axial_k and "两个端点" in window.statusBar().currentMessage()
    np.testing.assert_array_equal(panel.mask, mask_before)
    assert not sag.grab().isNull()

    # Ctrl+M 在测量模式下记录长度，灰度统计列留空。
    assert window.measure_record_button.isEnabled()
    QTest.mouseClick(window.measure_record_button, Qt.LeftButton)
    row = _last_row(window)
    assert (row["measure_kind"], row["slice"], row["plane"]) == ("线段", layer + 1, "sagittal")
    assert abs(row["length_mm"] - values["length_mm"]) < 1e-9
    assert row["angle_deg"] is None and row["mean"] is None and row["n_pixels"] is None

    # 角度：起点、顶点、终点，顶点是中间那个点。
    _tool(window, "angle")
    points = [_click(sag, 10, 14), _click(sag, 16, 14), _click(sag, 16, 20)]
    angle = sag.current_measurement()
    assert angle["kind"] == "angle" and angle["slice_index"] == layer
    np.testing.assert_allclose(angle["points"], points)
    values = measure_values("angle", points, spacing)
    assert abs(values["angle_deg"] - 90.0) < 1.5
    _record(window, sag)
    assert abs(_last_row(window)["angle_deg"] - values["angle_deg"]) < 1e-9
    assert _last_row(window)["length_mm"] is None and _last_row(window)["measure_kind"] == "三点角"

    # 折线：逐点点击，回车结束。
    _tool(window, "polyline")
    for i, j in ((20, 9), (26, 9), (26, 17)):
        base._mouse(sag, i, j)
    assert sag._measure_drawing() and len(sag.slice_measurements()) == 2
    QTest.keyClick(sag, Qt.Key_Return)
    polyline = sag.current_measurement()
    assert polyline["kind"] == "polyline" and not sag._measure_drawing()
    expected_mm = 6 * spacing[0] + 8 * spacing[1]
    assert abs(measure_values("polyline", polyline["points"], spacing)["length_mm"] - expected_mm) < 1.5, (polyline, spacing)

    # 折线：双击结束。线段：按住拖动。
    base._mouse(sag, 5, 5)
    base._mouse(sag, 9, 5)
    QTest.mouseDClick(sag, Qt.LeftButton, pos=sag.pixel_to_widget(9, 9).toPoint())
    double_clicked = sag.current_measurement()
    assert double_clicked["kind"] == "polyline" and not sag._measure_drawing()
    np.testing.assert_allclose(double_clicked["points"][0], _pixel_at(sag, 5, 5))
    _tool(window, "line")
    _drag(sag, (20, 20), (24, 26))
    dragged = sag.current_measurement()
    assert dragged["kind"] == "line" and len(dragged["points"]) == 2
    np.testing.assert_allclose(dragged["points"], [(20, 20), (24, 26)], atol=0.6)

    # 点中已有的测量即选中，Delete 删除选中的那条。
    count = len(sag.slice_measurements())
    base._mouse(sag, 11, 14)                                  # 角度第一条边的中点，不靠近其他测量
    assert sag.current_measurement()["kind"] == "angle"
    assert len(sag.slice_measurements()) == count
    QTest.keyClick(sag, Qt.Key_Delete)
    assert len(sag.slice_measurements()) == count - 1
    assert all(item["kind"] != "angle" for item in sag.slice_measurements())
    # Ctrl+Z 撤销上一步操作，这里是删除，被删的角度回来；Ctrl+Y 把删除再做一次。
    QTest.keyClick(sag, Qt.Key_Z, Qt.ControlModifier)
    assert len(sag.slice_measurements()) == count
    assert any(item["kind"] == "angle" for item in sag.slice_measurements())
    QTest.keyClick(sag, Qt.Key_Y, Qt.ControlModifier)
    assert len(sag.slice_measurements()) == count - 1
    assert all(item["kind"] != "angle" for item in sag.slice_measurements())
    # 取点中按 Ctrl+Z 退回上一个点，不改变已完成的测量。
    base._mouse(sag, 3, 3)
    assert sag._measure_drawing()
    QTest.keyClick(sag, Qt.Key_Z, Qt.ControlModifier)
    assert not sag._measure_drawing() and len(sag.slice_measurements()) == count - 1
    assert window._undo_shortcut.isEnabled()
    # 清空之后仍然可以撤销。
    sag.clear_measurements()
    assert sag.slice_measurements() == [] and window._undo_shortcut.isEnabled()
    assert not window.measure_clear_button.isEnabled() and window.measure_undo_button.isEnabled()

    # 测量只属于画它的那一层：换层隐藏，回来再显示。
    base._mouse(sag, 10, 10)
    base._mouse(sag, 13, 14)
    assert len(sag.slice_measurements()) == 1
    empty = (layer + 1) % sag._vol.array.shape[0]
    sag.goto_slice(empty)
    assert sag.current_measurement() is None and not window._undo_shortcut.isEnabled()
    sag.goto_slice(layer)
    assert sag.current_measurement()["kind"] == "line" and window._undo_shortcut.isEnabled()

    # 退出测量模式后不再显示，重新进入仍然保留。
    _tool(window, None)
    assert sag.measure_tool() is None and len(sag._measure_items) == 1
    assert not sag.grab().isNull()
    _tool(window, "line")
    assert sag.current_measurement()["kind"] == "line"

    # 选择勾画工具、进入 ROI 都会退出测量；进入测量会退出 ROI。
    panel.tools["draw"].click()
    assert not any(button.isChecked() for button in window.measure_buttons.values())
    assert sag.measure_tool() is None and sag._tool == "draw"
    _tool(window, "angle")
    window.roi_button.click()
    assert sag.measure_tool() is None and sag.roi_mode()
    assert not any(button.isChecked() for button in window.measure_buttons.values())
    window.roi_button.click()
    assert not sag.roi_mode()
    window.roi_button.click()
    _tool(window, "line")
    assert not window.roi_button.isChecked() and not sag.roi_mode()

    # 没有测量时 Ctrl+M 不新增行；在轴位窗格上同样能量。
    rows = len(window._results().rows)
    sag.goto_slice(empty)
    _record(window, sag)
    assert len(window._results().rows) == rows and "还没有完成的测量" in window.statusBar().currentMessage()
    points = [_click(sag, 4, 4), _click(sag, 4, 10)]
    _record(window, sag)
    assert abs(_last_row(window)["length_mm"] - measure_values("line", points, spacing)["length_mm"]) < 1e-9
    window._set_active("axial")
    _tool(window, "line")
    points = [_click(ax, 4, 4), _click(ax, 10, 4)]
    _record(window, ax)
    row = _last_row(window)
    assert (row["plane"], row["series"], row["measure_kind"]) == ("axial", "Ax T2", "线段")
    assert abs(row["length_mm"] - measure_values("line", points, ax.pixel_spacing())["length_mm"]) < 1e-9
    original_volume = ax._vol
    frames = list(original_volume.slices)
    index = ax.current_slice()
    frames[index] = replace(frames[index], pixel_i_mm=None)
    try:
        ax._vol = replace(original_volume, slices=tuple(frames))
        rows = len(window._results().rows)
        _record(window, ax)
        assert len(window._results().rows) == rows and "缺少有效像素间距" in window.statusBar().currentMessage()
    finally:
        ax._vol = original_volume
    _tool(window, None)
    for canvas in window._canvases.values():
        canvas.clear_measurements()

    # 测量全程不改动突出物掩膜；之后照常保存，记录写的是真实姓名。
    np.testing.assert_array_equal(panel.mask, mask_before)
    assert not panel._dirty
    window._set_active("sagittal")
    sag.goto_slice(layer)
    edited = panel.mask[panel._k].copy()
    edited[8:11, 8:11] = True
    panel.apply_slice(panel._k, edited)
    panel.level.setCurrentIndex(panel.level.findData("L4/5"))
    panel.save_button.click()
    assert not panel._dirty and panel._entry.record["kind"] == "positive"
    assert panel._entry.record["source"]["patient_name"] == FIRST_NAME


def _check_locate(window):
    sag, ax, cor = (window._canvases[role] for role in ("sagittal", "axial", "coronal"))
    z13 = _axial_index_at_z(window, 13.0)
    window._set_layout_mode("horizontal")
    window._set_active("sagittal")
    assert window.sync_button.isChecked()
    status = lambda: window.statusBar().currentMessage()  # noqa: E731

    # 轴位点选：矢状位跳到覆盖该点的层（x = 0 对应第 3 层）。
    sag.goto_slice(0)
    window.measurement_panel.tools["draw"].click()
    base._mouse(sag, 8, 8)
    base._mouse(sag, 12, 8)
    assert sag.has_slice_draft()
    base._mouse(ax, 14, 14)
    assert sag.current_slice() == 0 and sag.has_slice_draft() and "保留当前层" in status()
    sag.cancel_stroke()
    window.measurement_panel.tools["browse"].click()
    base._mouse(ax, 14, 14)
    assert sag.current_slice() == 2 and "矢状位第 3 层" in status()
    # 超出矢状位视野的点不跳层。
    base._mouse(ax, 0, 14)
    assert sag.current_slice() == 2 and "没有可验证的矢状位覆盖" in status()
    # 关闭联动时不定位。
    window.sync_button.click()
    base._mouse(ax, 16, 14)
    assert sag.current_slice() == 2
    window.sync_button.click()
    # 单窗时不定位（单窗显示的是当前窗格，这里切回矢状位）。
    sag.goto_slice(0)
    ax.goto_slice(0)
    window._set_active("sagittal")
    window._set_layout_mode("single")
    assert not sag.isHidden() and ax.isHidden()
    base._mouse(sag, 14, 4)
    assert ax.current_slice() == 0
    window._set_layout_mode("horizontal")

    # 矢状位点选的行为不变：只跳转轴位，冠状位不动。
    sag.goto_slice(0)
    cor.goto_slice(0)
    ax.goto_slice(0)
    base._mouse(sag, 14, 4)                          # z = 12.8 mm，落在 z = 13 的轴位层内
    assert ax.current_slice() == z13 and cor.current_slice() == 0
    assert "轴位第" in status()
    base._mouse(sag, 14, 14)                         # z = -0.2 mm，落在两组轴位采集之间
    assert ax.current_slice() == z13 and "该点没有可验证的轴位覆盖" in status()

    # 三窗：冠状位点选，矢状位和轴位都跳。冠状位列间距 0.8 mm，第 18 列对应 x = 0.4 mm。
    window._set_layout_mode("three")
    sag.goto_slice(0)
    ax.goto_slice(0)
    cor.goto_slice(0)
    assert abs(cor.current_geometry().pixel_to_lps(18, 4)[0] - 0.4) < 1e-9
    base._mouse(cor, 18, 4)
    assert sag.current_slice() == 2 and ax.current_slice() == z13
    window._set_layout_mode("horizontal")


def _check_derived(window, second_item, second):
    sag, ax = window._canvases["sagittal"], window._canvases["axial"]
    z13 = _axial_index_at_z(window, 13.0)
    window._set_layout_mode("horizontal")
    button = window.derived_button
    assert button.isEnabled() and not button.isChecked() and window._derived_window is None

    button.click()
    popup = window._derived_window
    assert popup is not None and popup.isVisible() and button.isChecked()
    base._wait(lambda: popup.has_volume())
    canvas, volume = popup.canvas, popup.volume
    assert volume.array.shape == (32, 36, 13) and volume.meta["derived"] == "coronal"
    assert volume.meta["study_uid"] == window._volumes["sagittal"].meta["study_uid"]
    assert volume.files == [] and all(frame.sop_uid == "" for frame in volume.slices)
    assert popup.windowTitle() == "派生冠状位 · DicomReader" and window._derive_pending is False
    assert canvas._mask is None and not canvas._can_edit() and canvas.measure_tool() is None
    assert "仅查看" in window.statusBar().currentMessage()
    assert all(frame.any() for frame in volume.array)          # 首末层之间没有空白层
    assert not canvas.grab().isNull()

    # 参考线：主窗口当前矢状位层面在冠状位上的位置，随翻层更新，关闭联动即清除。
    def expected_line():
        return geometry.reference_line(canvas.current_geometry(), sag.current_geometry(),
                                       check_frame=False)

    assert expected_line() in canvas._extra_references
    assert geometry.reference_line(canvas.current_geometry(), sag.current_geometry()) is None
    sag.goto_slice(3)
    assert expected_line() in canvas._extra_references
    window.sync_button.click()
    assert canvas._extra_references == []
    window.sync_button.click()
    assert canvas._extra_references

    # 矢状位点选：派生切层移到被点的那一列（前后位置）。
    base._mouse(sag, 20, 10)
    assert canvas.current_slice() == 20
    # 派生窗口点选：矢状位、轴位跳到覆盖该点的层。
    canvas.goto_slice(5)
    sag.goto_slice(0)
    ax.goto_slice(0)
    base._mouse(canvas, 7, 4)                        # x ≈ -0.2 mm，z ≈ 12.8 mm
    assert sag.current_slice() == 2 and ax.current_slice() == z13

    # 再点一次按钮关闭窗口。
    button.click()
    assert not popup.isVisible() and not button.isChecked() and not popup.has_volume()

    # 换检查：窗口开着时自动跟随新的矢状位序列，并停留在相同的前后位置。
    button.click()
    base._wait(lambda: popup.has_volume())
    popup.canvas.goto_slice(10)
    old = popup.volume
    window.tree.setCurrentItem(second_item)
    base._wait(lambda: window._volumes.get("sagittal") is not None and not window._load_requests
               and popup.has_volume() and popup.volume is not old)
    assert popup.volume.meta["study_uid"] == second["study_uid"]
    assert popup.canvas.current_slice() == 10 and popup.isVisible() and button.isChecked()
    assert window._volumes.get("coronal") is None      # 派生窗口不占用原始冠状位窗格

    # 矢状位网格无效：窗口说明原因，按钮禁用。
    window._volumes["sagittal"] = replace(window._volumes["sagittal"], grid=None)
    window._update_layout()
    assert not button.isEnabled() and not popup.has_volume() and popup.isVisible()
    assert "没有可用的三维网格" in popup.canvas._placeholder

    # 关闭主窗口时一并关闭。
    _close(window)
    assert not popup.isVisible()


def _check_anonymize(window, catalog):
    first = _patient_item(window, FIRST_ID)
    assert FIRST_NAME in first.text(0)
    window._set_active("sagittal")
    assert _meta(window, "姓名") == FIRST_NAME and _meta(window, "PatientID") == FIRST_ID
    assert _meta(window, "序列目录") == window._volumes["sagittal"].series_dir
    assert "匿名显示" not in window.windowTitle()

    # 开启：目录、提示、元数据、标题和远程状态都不再出现身份信息。
    window.anon_button.click()
    assert window._anonymized and window.anon_button.isChecked()
    assert set(_tree_texts(window)) == {"匿名患者"}
    for item in window._patient_items:
        assert FIRST_NAME not in item.toolTip(0) and SECOND_NAME not in item.toolTip(0)
        assert FIRST_ID not in item.toolTip(0) and SECOND_ID not in item.toolTip(0)
    for key in ("姓名", "PatientID", "性别 / 出生", "序列目录", "SeriesInstanceUID",
                "StudyInstanceUID", "FrameOfReferenceUID"):
        assert _meta(window, key) == HIDDEN, key
    assert _meta(window, "检查日期") == "20240121" and _meta(window, "序列描述") == HIDDEN
    assert window.windowTitle().endswith("匿名显示")
    record, error = window._measure_context()
    assert not error and (record["patient"], record["patient_id"]) == (FIRST_NAME, FIRST_ID)
    patient = window._remote_server.collect_status()["patient"]
    assert (patient["patient_name"], patient["patient_id"], patient["display_name"]) == (
        "匿名患者", "", "匿名患者")
    assert not window.tree.grab().isNull()

    # 匿名时仍可按姓名搜索、切换视图，目录里照样不显示姓名。
    window.search_edit.setText("甲")
    base._wait(lambda: window.search_info.isVisible())
    assert "1 位患者" in window.search_info.text()
    assert set(_tree_texts(window)) == {"匿名患者"}
    window.search_edit.clear()
    base._wait(lambda: not window.search_info.isVisible())
    window.patient_view.setCurrentIndex(window.patient_view.findData(groups.MRI))
    assert set(_tree_texts(window)) == {"匿名患者"}
    window.patient_view.setCurrentIndex(window.patient_view.findData(groups.ALL))
    assert set(_tree_texts(window)) == {"匿名患者"}

    # 匿名只影响显示：保存的记录仍写入真实姓名。
    panel = window.measurement_panel
    edited = panel.mask[panel._k].copy()
    edited[12:14, 12:14] = True
    panel.apply_slice(panel._k, edited)
    panel.level.setCurrentIndex(panel.level.findData("L5/S1"))
    panel.save_button.click()
    assert not panel._dirty and panel._entry.record["source"]["patient_name"] == FIRST_NAME

    # 关闭：恢复原来的显示。
    window.anon_button.click()
    assert not window._anonymized
    assert sum(FIRST_NAME in text for text in _tree_texts(window)) == 1
    assert sum(SECOND_NAME in text for text in _tree_texts(window)) == 1
    assert _meta(window, "姓名") == FIRST_NAME and _meta(window, "PatientID") == FIRST_ID
    assert _meta(window, "序列目录") == window._volumes["sagittal"].series_dir
    assert window.windowTitle() == "重吸收阅片器 DicomReader"
    assert window._remote_server.collect_status()["patient"]["patient_name"] == FIRST_NAME

    # 匿名开启时重新载入目录：一开始就不显示姓名。
    window.anon_button.click()
    window._on_catalog_done(catalog)
    assert set(_tree_texts(window)) == {"匿名患者"}
    window.anon_button.click()
    assert sum(FIRST_NAME in text for text in _tree_texts(window)) == 1


class _FakeSocket:
    def __init__(self):
        self.lines = []

    def write(self, data):
        self.lines.append(bytes(data))
        return len(data)

    def flush(self):
        pass


def _remote(window, action, **params):
    socket = _FakeSocket()
    window._remote_server._dispatch_action(socket, action, dict(params), 4000)
    if not socket.lines:
        base._wait(lambda: socket.lines)
    reply = json.loads(socket.lines[-1].decode("utf-8"))
    assert reply.get("action") == action, reply
    return reply


def _check_remote(window, temp):
    sag, ax = (window._canvases[role] for role in ("sagittal", "axial"))
    window._set_active("sagittal")
    window._set_layout_mode("horizontal")

    reply = _remote(window, "set_measure_tool", tool="angle")
    assert reply["ok"] and reply["measure_tool"] == "angle" and window.measure_buttons["angle"].isChecked()
    reply = _remote(window, "set_measure_tool", tool="no-such-tool")
    assert not reply["ok"] and window.measure_buttons["angle"].isChecked()
    reply = _remote(window, "add_measurement", role="sagittal", kind="angle",
                    points=[[10, 14], [16, 14], [16, 20]], record=True)
    assert reply["ok"] and abs(reply["measurement"]["angle_deg"] - 90.0) < 1e-9
    assert _last_row(window)["measure_kind"] == "三点角" and len(sag.slice_measurements()) == 1
    reply = _remote(window, "add_measurement", role="sagittal", kind="line", points=[[0, 0]])
    assert not reply["ok"] and len(sag.slice_measurements()) == 1
    reply = _remote(window, "clear_measurements")
    assert reply["ok"] and sag.slice_measurements() == []
    _remote(window, "set_measure_tool", tool="none")
    assert not any(button.isChecked() for button in window.measure_buttons.values())

    reply = _remote(window, "locate", **{"from": "axial", "i": 14, "j": 14})
    assert reply["ok"] and sag.current_slice() == 2
    reply = _remote(window, "locate", **{"from": "nope"})
    assert not reply["ok"]

    reply = _remote(window, "set_anonymize", enabled=True)
    assert reply["ok"] and reply["anonymized"]
    assert reply["status"]["patient"]["patient_name"] == "匿名患者"
    whole, active = temp / "whole.png", temp / "active.png"
    reply = _remote(window, "screenshot", out_path=str(whole))          # 默认仍是整个窗口
    assert reply["ok"] and whole.is_file() and reply["anonymized"]
    reply = _remote(window, "screenshot", out_path=str(active), target="active")
    assert reply["ok"] and active.is_file()
    assert QImage(str(active)).width() < QImage(str(whole)).width()    # 只抓当前窗格
    _remote(window, "set_anonymize", enabled=False)
    assert not window._anonymized
    assert window._remote_server.collect_status()["patient"]["patient_name"] == FIRST_NAME

    reply = _remote(window, "derived_coronal", open=True)
    assert reply["ok"] and reply["derived_coronal"] == {
        "open": True, "loaded": True, "n_slices": 32, "slice_number": 1}
    assert window._derive_pending is False
    reply = _remote(window, "derived_coronal", open=True)
    assert reply["ok"] and reply["derived_coronal"]["open"]
    reply = _remote(window, "derived_coronal", open=False)
    assert reply["ok"] and not reply["derived_coronal"]["open"] and not window.derived_button.isChecked()
    reply = _remote(window, "status")
    assert reply["ok"] and reply["status"]["measure_tool"] is None

    # 原有动作的参数与返回不变。
    reply = _remote(window, "goto_slice", role="sagittal", slice_number=3)
    assert reply["ok"] and sag.current_slice() == 2
    reply = _remote(window, "set_layout", mode="three")
    assert reply["ok"] and window._layout_mode == "three" and reply["status"]["layout_mode"] == "three"
    window._set_layout_mode("horizontal")
    reply = _remote(window, "no_such_action")
    assert not reply["ok"] and "未知操作" in reply["error"]


def _check_logging(window, catalog, temp):
    from app import logging_setup
    from spine_reader import config

    real_directory = logging_setup.log_directory
    logger = logging.getLogger(logging_setup.LOGGER_NAME)
    hook = sys.excepthook
    logging_setup.log_directory = lambda: temp / "logs"
    try:
        assert logging_setup.setup_logging() == temp / "logs"
        assert logging_setup.setup_logging() == temp / "logs" and len(logger.handlers) == 1
        window._on_catalog_done(catalog)
        _open(window, window._patient_items[0].child(0))
        window._set_anonymized(True)
        window._set_anonymized(False)
        app_log = logging.getLogger("dicom-reader.app")
        private = Path(config.DATA_ROOT) / "R0001_张三_20200101" / "ser001" / "1.dcm"
        app_log.error("读取失败 %s: 文件被截断", private)
        app_log.warning("跳过 R0002_李四_20200102；合成样例 case_20240101 保留")
        try:
            raise RuntimeError(f"打不开 {private}")
        except RuntimeError:
            sys.excepthook(*sys.exc_info())
        text = (temp / "logs" / logging_setup.LOG_FILE).read_text(encoding="utf-8")
        assert "目录索引完成：2 位患者 / 2 次检查" in text
        assert "已加载矢状位：6 层" in text and "匿名显示开启" in text and "匿名显示关闭" in text
        assert "未捕获的异常" in text and "RuntimeError" in text
        assert "读取失败 <数据路径>: 文件被截断" in text
        assert "跳过 R0002_<患者>_20200102" in text and "case_20240101" in text
        assert str(config.DATA_ROOT) not in text
        for secret in ("张三", "李四", FIRST_NAME, SECOND_NAME, FIRST_ID, SECOND_ID):
            assert secret not in text, secret
    finally:
        sys.excepthook = hook
        for handler in list(logger.handlers):
            logger.removeHandler(handler)
            handler.close()
        from PySide6.QtCore import qInstallMessageHandler
        qInstallMessageHandler(None)
        logging_setup.log_directory = real_directory
        logging_setup._private_root_cache = None


def main():
    QApplication.instance() or QApplication(sys.argv)
    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp)
        # 患者分组和日志都写到临时目录，不碰本机的真实设置。
        os.environ["LOCALAPPDATA"] = str(root / "settings")
        first = base._make_exam(root, "20240121", True, patient_id=FIRST_ID)
        second = base._make_exam(root, "20241122", False, patient_id=SECOND_ID)
        _name_exam(first, FIRST_NAME, FIRST_ID)
        _name_exam(second, SECOND_NAME, SECOND_ID)
        catalog = base.load_catalog_module().build_catalog(root)
        names = [patient["display_name"] for patient in catalog["patients"]]
        assert len(names) == 2 and any(FIRST_NAME in name for name in names), names
        store = base.MeasurementStore(root=root / "records", legacy_root=root / "legacy")

        def new_window():
            window = MainWindow(data_root=root, autoload_catalog=False, measurement_store=store,
                                measurement_rater=base.SESSION_RATER)
            window.show()
            window._on_catalog_done(catalog)
            return window

        window = new_window()
        _check_toolbars(window)
        _check_logging(window, catalog, root)        # 会重新载入目录，目录项要在它之后取
        _open(window, _exam_item(window, FIRST_ID))  # 这次检查带原始冠状位
        assert set(window._volumes) == {"sagittal", "axial", "coronal"}
        assert window.derived_button.isEnabled() and not window.derived_button.isChecked()
        _check_locate(window)
        _check_measure(window)
        _check_anonymize(window, catalog)
        _close(window)

        # 另开窗口验证派生冠状位和远程控制，避免受上面改动过的状态影响。
        derived = new_window()
        _open(derived, _exam_item(derived, FIRST_ID))
        _check_derived(derived, _exam_item(derived, SECOND_ID), second)

        remote = new_window()
        _open(remote, _exam_item(remote, FIRST_ID))
        _check_remote(remote, root)
        _close(remote)
    print("Reader features passed: measurement tools, derived coronal, two-way locate, "
          "anonymised display, remote actions and identity-free logging.")


if __name__ == "__main__":
    main()
