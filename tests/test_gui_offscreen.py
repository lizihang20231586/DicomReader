# -*- coding: utf-8 -*-
"""Offscreen test of the regular exam and annotation workflow using local fixtures."""
from __future__ import annotations

import json
import os
import sys
import tempfile
from pathlib import Path
from time import monotonic, sleep
from unittest.mock import patch

import numpy as np
from pydicom.dataset import FileDataset, FileMetaDataset
from pydicom.uid import ExplicitVRLittleEndian, MRImageStorage, SecondaryCaptureImageStorage, generate_uid

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from PySide6.QtCore import QPoint, QPointF, Qt
from PySide6.QtGui import QWheelEvent
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QMessageBox

from app.main_window import MainWindow, ROLE_SERIES_DIR
from app.measurement_panel import MeasurementPanel
from spine_reader.catalog import load_catalog_module
from spine_reader.export import export_series
from spine_reader.geometry import reference_line
from spine_reader.load import load_series
from spine_reader.measurements import MeasurementStore, measure_mask

SAG = (0, 1, 0, 0, 0, -1)
AX = (1, 0, 0, 0, 1, 0)
OBLIQUE = (1, 0, 0, 0, 0.96, 0.28)
COR = (1, 0, 0, 0, 0, -1)
SESSION_RATER = "本次测量者"


def _series(exam, key, name, frame, specs, *, spacing=(1.3, 0.8), image_type="ORIGINAL"):
    folder = Path(exam["exam_dir"]) / key
    folder.mkdir(parents=True)
    series = generate_uid()
    data = {}
    for i, (orientation, origin) in enumerate(specs):
        uid = generate_uid()
        meta = FileMetaDataset()
        meta.TransferSyntaxUID = ExplicitVRLittleEndian
        meta.MediaStorageSOPClassUID = MRImageStorage
        meta.MediaStorageSOPInstanceUID = uid
        path = folder / f"{i + 1}.dcm"
        ds = FileDataset(path, {}, file_meta=meta, preamble=b"\0" * 128)
        ds.SOPClassUID, ds.SOPInstanceUID = MRImageStorage, uid
        ds.StudyInstanceUID, ds.SeriesInstanceUID = exam["study_uid"], series
        ds.FrameOfReferenceUID = frame
        ds.PatientID = exam["patient_id"]
        ds.StudyDate = exam["study_date"]
        ds.Modality = "MR"
        ds.BodyPartExamined = "LSPINE"
        ds.SeriesDescription = name
        ds.ImageType = [image_type, "PRIMARY"]
        ds.Rows, ds.Columns = 36, 32
        ds.InstanceNumber = i + 1
        ds.ImagePositionPatient = list(origin)
        ds.ImageOrientationPatient = list(orientation)
        ds.PixelSpacing = list(spacing)
        ds.SliceThickness = 2.0
        ds.PhotometricInterpretation = "MONOCHROME2"
        ds.SamplesPerPixel = 1
        ds.BitsAllocated = ds.BitsStored = 16
        ds.HighBit = 15
        ds.PixelRepresentation = 0
        pixels = np.arange(ds.Rows * ds.Columns, dtype="<u2").reshape(ds.Rows, ds.Columns)
        ds.PixelData = (pixels + i).tobytes()
        ds.save_as(path, enforce_file_format=True)
    data.update(series_dir=str(folder), series_uid=series, series_description=name, n_files=len(specs))
    return data


def _make_exam(root, date, with_coronal, *, series_prefix=Path(), patient_id="DEMO"):
    exam = dict(
        study_uid=generate_uid(), exam_dir=str(root / date),
        study_date=date, study_date_display=date, patient_id=patient_id, series_count=5,
    )
    frame = generate_uid()
    sagittal = [(SAG, (4 - 2 * k, -8, 18)) for k in range(6)]
    axial = [(AX, (-14, -15, z)) for z in (7, 10, 13)]
    axial += [(OBLIQUE, (-14, -15, z)) for z in (-19, -16, -13)]
    exam["sagittal"] = _series(exam, series_prefix / "sag", "Sag T2", frame, sagittal)
    exam["axial"] = _series(exam, series_prefix / "ax", "Ax T2", frame, axial, spacing=(1.0, 1.0))
    _series(exam, series_prefix / "alt_sag", "Sag T2 FS", frame, sagittal)
    _series(exam, series_prefix / "mpr", "Sag T2 MPR", frame, sagittal, image_type="DERIVED")
    if with_coronal:
        coronal = [(COR, (-14, 6 - 2 * k, 18)) for k in range(6)]
        _series(exam, series_prefix / "cor", "Cor STIR", frame, coronal)
    return exam


def _write_color_capture(exam, folder, pixels):
    folder.mkdir(parents=True)
    path = folder / "capture.dcm"
    meta = FileMetaDataset()
    meta.TransferSyntaxUID = ExplicitVRLittleEndian
    meta.MediaStorageSOPClassUID = SecondaryCaptureImageStorage
    meta.MediaStorageSOPInstanceUID = generate_uid()
    ds = FileDataset(path, {}, file_meta=meta, preamble=b"\0" * 128)
    ds.SOPClassUID = meta.MediaStorageSOPClassUID
    ds.SOPInstanceUID = meta.MediaStorageSOPInstanceUID
    ds.StudyInstanceUID, ds.SeriesInstanceUID = exam["study_uid"], generate_uid()
    ds.PatientID, ds.StudyDate = exam["patient_id"], exam["study_date"]
    ds.Modality = "OT"
    ds.SeriesDescription = "Color Secondary Capture"
    ds.ImageType = ["DERIVED", "SECONDARY"]
    ds.Rows, ds.Columns, ds.SamplesPerPixel = pixels.shape
    ds.PhotometricInterpretation = "RGB"
    ds.PlanarConfiguration = 0
    ds.BitsAllocated = ds.BitsStored = 8
    ds.HighBit = 7
    ds.PixelRepresentation = 0
    ds.PixelData = pixels.tobytes()
    ds.save_as(path, enforce_file_format=True)


def _wait(condition):
    deadline = monotonic() + 8
    while not condition():
        if monotonic() >= deadline:
            raise AssertionError("等待 Qt 后台事件超时")
        QApplication.processEvents()
        sleep(0.01)


def _wheel(canvas, dy, mods=Qt.NoModifier):
    at = canvas.rect().center()
    event = QWheelEvent(QPointF(at), QPointF(canvas.mapToGlobal(at)), QPoint(), QPoint(0, dy),
                        Qt.NoButton, mods, Qt.NoScrollPhase, False)
    QApplication.sendEvent(canvas, event)


def _visible(window):
    return {role for role, canvas in window._canvases.items() if canvas.isVisible()}


def _mouse(canvas, i, j, button=Qt.LeftButton):
    QTest.mouseClick(canvas, button, pos=canvas.pixel_to_widget(i, j).toPoint())


def _check_search_navigation(window, first, second):
    prev, next_ = window.search_prev_btn, window.search_next_btn
    assert all(not button.isEnabled() and not button.icon().isNull() for button in (prev, next_))
    window.search_edit.setText("DEMO")
    _wait(lambda: prev.isEnabled() and next_.isEnabled())
    next_.click()
    assert window.tree.currentItem() is first
    prev.click()
    assert window.tree.currentItem() is second
    next_.click()
    assert window.tree.currentItem() is first
    window.search_edit.setText("20241122")
    next_.click()  # The pending filter runs before stepping through the old result list.
    assert window.tree.currentItem() is first
    assert not prev.isEnabled() and not next_.isEnabled()
    QTest.keyClick(window.search_edit, Qt.Key_Return)
    assert window.tree.currentItem() is second
    window.search_edit.clear()
    _wait(lambda: not window.search_info.isVisible())


def _check_geometry(window, exam_item):
    sag, ax, cor = (window._canvases[role] for role in ("sagittal", "axial", "coronal"))
    assert _visible(window) == {"sagittal", "axial"}
    assert window._layout_mode == "horizontal"
    assert window.layout_actions["three"].isEnabled()
    assert not sag.grab().isNull()
    assert sag._reference and ax._reference and cor._reference is None

    # The preferred coronal series opens alone; reselecting the exam restores two panes.
    window.tree.setCurrentItem(exam_item.child(2))
    assert _visible(window) == {"coronal"}
    assert sag._reference is None and ax._reference is None and cor._reference is None
    window.tree.setCurrentItem(exam_item)
    assert _visible(window) == {"sagittal", "axial"}
    window.layout_actions["three"].trigger()
    assert _visible(window) == {"sagittal", "axial", "coronal"}
    assert sag._reference and ax._reference and cor._reference

    sag_before, axial_before = sag._reference, ax._reference
    for _ in range(4):
        _wheel(ax, -120)
    assert ax.current_slice() == 4
    assert sag_before != sag._reference and axial_before != ax._reference
    assert ax.current_geometry().direction_j == OBLIQUE[3:]
    assert sag._reference == reference_line(sag.current_geometry(), ax.current_geometry())
    assert ax._reference == reference_line(ax.current_geometry(), sag.current_geometry())
    assert cor._reference == reference_line(cor.current_geometry(), ax.current_geometry())

    axial_k = ax.current_slice()
    sag_k = sag.current_slice()
    axial_before = ax._reference
    _wheel(sag, -120)
    assert sag.current_slice() == sag_k + 1 and ax.current_slice() == axial_k
    assert axial_before != ax._reference
    assert sag._reference == reference_line(sag.current_geometry(), ax.current_geometry())
    assert ax._reference == reference_line(ax.current_geometry(), sag.current_geometry())

    # Choose a pixel in the line's interior for the second acquisition orientation.
    line = reference_line(sag.current_geometry(), window._volumes["axial"].slices[4])
    i, j = np.mean(line, axis=0)
    ax.goto_slice(0)
    _wheel(sag, 120, Qt.ControlModifier)
    start = sag.pixel_to_widget(i, j).toPoint()
    QTest.mousePress(sag, Qt.MiddleButton, pos=start)
    QTest.mouseMove(sag, start + QPoint(20, -10))
    QTest.mouseRelease(sag, Qt.MiddleButton, pos=start + QPoint(20, -10))
    np.testing.assert_allclose(sag.widget_to_pixel(sag.pixel_to_widget(i, j)), [i, j])
    _mouse(sag, i, j)
    assert ax.current_slice() == 4

    # A point between axial acquisitions leaves the current layer intact.
    _mouse(sag, i, (18 - 0) / 1.3)
    assert ax.current_slice() == 4 and "没有" in window.statusBar().currentMessage()

    window.sync_button.click()
    assert sag._reference is None and ax._reference is None and cor._reference is None
    ax.goto_slice(0)
    _mouse(sag, i, j)
    assert ax.current_slice() == 0
    window.layout_actions["single"].trigger()
    assert _visible(window) == {"sagittal"}
    assert not window.sync_button.isEnabled()
    window.layout_actions["horizontal"].trigger()
    assert _visible(window) == {"sagittal", "axial"}
    assert ax.current_slice() == 0 and sag._reference is None and ax._reference is None
    window.sync_button.click()
    assert sag._reference is not None and ax._reference is not None
    assert cor._reference is None


def _check_annotation(window, item, other, root):
    panel = window.measurement_panel
    sag = window._canvases["sagittal"]
    ax = window._canvases["axial"]
    panel.tools["brush"].click()
    _mouse(sag, 14, 14)
    u_path = [sag.pixel_to_widget(i, j).toPoint() for i, j in ((19, 20), (19, 28), (27, 28), (27, 20))]
    QTest.mousePress(sag, Qt.LeftButton, pos=u_path[0])
    for point in u_path[1:]:
        QTest.mouseMove(sag, point)
    QTest.mouseRelease(sag, Qt.LeftButton, pos=u_path[-1])
    original_k = sag.current_slice()
    original = panel.mask[original_k].copy()
    assert original[14, 14] and original.sum() > 1
    assert original[24, 19] and original[28, 23] and original[24, 27]
    assert not original[24, 23]
    assert panel.info.text().count("mm") >= 2
    _mouse(ax, 14, 14)
    # 点选轴位现在会把矢状位定位到覆盖该点的层（双向定位，见 test_reader_features_offscreen）；
    # 这里回到原来的层，继续检查下一层的勾画。
    assert sag.current_slice() == 2
    sag.goto_slice(original_k)
    np.testing.assert_array_equal(panel.mask[original_k], original)
    assert panel.mask.sum() == original.sum()

    _wheel(sag, -120)
    k = sag.current_slice()
    assert k == original_k + 1
    panel.tools["draw"].click()
    for i, j in ((11, 11), (18, 11), (18, 18), (11, 18)):
        _mouse(sag, i, j)
    assert not panel.mask[k].any()
    assert not panel.save_button.isEnabled()
    panel.level.setCurrentIndex(panel.level.findData("L4/5"))
    assert not panel.save_button.isEnabled()
    QTest.keyClick(sag, Qt.Key_Return)
    assert panel.save_button.isEnabled()
    assert panel.mask[k, 14, 14] and not panel.mask[k, 19, 19]
    drawn = panel.mask[k].copy()
    panel.tools["erase"].click()
    _mouse(sag, 14, 14)
    assert not panel.mask[k, 14, 14]
    _wheel(sag, 120)
    sag.setFocus()
    QTest.keyClick(sag, Qt.Key_Z, Qt.ControlModifier)
    assert sag.current_slice() == k
    np.testing.assert_array_equal(panel.mask[k], drawn)

    states = {
        role: (canvas._vol, canvas.current_slice(), canvas._ww, canvas._wc,
               canvas._zoom, canvas._pan)
        for role, canvas in window._canvases.items()
    }
    layouts = (
        ("vertical", {"sagittal", "axial"}, Qt.Vertical),
        ("three", {"sagittal", "axial", "coronal"}, Qt.Horizontal),
        ("single", {"sagittal"}, Qt.Horizontal),
        ("horizontal", {"sagittal", "axial"}, Qt.Horizontal),
    )
    for mode, visible, orientation in layouts:
        window.layout_actions[mode].trigger()
        assert _visible(window) == visible
        assert window.review.orientation() == orientation
        for role, canvas in window._canvases.items():
            assert (canvas._vol, canvas.current_slice(), canvas._ww, canvas._wc,
                    canvas._zoom, canvas._pan) == states[role]
        np.testing.assert_array_equal(panel.mask[k], drawn)

    all_series = item.child(item.childCount() - 1)
    derived = next(all_series.child(i) for i in range(all_series.childCount())
                   if Path(all_series.child(i).data(0, ROLE_SERIES_DIR)).name == "mpr")
    window.tree.setCurrentItem(derived)
    _wait(lambda: window._volumes.get("other") is not None)
    assert _visible(window) == {"other"} and not window.sidebar.isTabEnabled(0)
    assert window._canvases["other"]._mask is None
    window.tree.setCurrentItem(item)
    assert _visible(window) == {"sagittal", "axial"}
    assert window.sidebar.isTabEnabled(0) and sag.current_slice() == k
    np.testing.assert_array_equal(panel.mask[k], drawn)

    # Cancel a dirty transition to an alternate original sagittal series.
    alternate = next(all_series.child(i) for i in range(all_series.childCount())
                     if Path(all_series.child(i).data(0, ROLE_SERIES_DIR)).name == "alt_sag")
    with patch("app.measurement_panel.QMessageBox.question", return_value=QMessageBox.Cancel):
        window.tree.setCurrentItem(alternate)
    assert window.tree.currentItem() == item
    assert window.measurement_panel.volume.series_dir.endswith("sag")
    np.testing.assert_array_equal(panel.mask[k], drawn)

    # Cancel a dirty transition to another study, then save and reopen the same source.
    with patch("app.measurement_panel.QMessageBox.question", return_value=QMessageBox.Cancel):
        window.tree.setCurrentItem(other)
    assert window.tree.currentItem() == item
    panel.level.setCurrentIndex(panel.level.findData("L4/5"))
    assert panel.rater.text() == SESSION_RATER
    panel.save_button.click()
    assert not panel._dirty and panel._entry.record["kind"] == "positive"
    assert panel._entry.record["rater"] == SESSION_RATER
    expected = panel.mask.copy()
    source_sop = panel.volume.slices[k].sop_uid
    assert panel._entry.record["current_sop_uid"] == source_sop
    assert set(export_series(panel.volume, "sagittal", out_dir=root / "bridge",
                             formats=("nrrd", "npy", "json", "meta"))) == {"nrrd", "npy", "json", "meta"}
    return expected, source_sop


def _check_roi(window):
    panel = window.measurement_panel
    sag, ax = (window._canvases[role] for role in ("sagittal", "axial"))
    mask = panel.mask.copy()
    volume = panel._entry.record["volume_mm3"]
    original_k = sag.current_slice()
    window._set_active("sagittal")

    def draw_roi(canvas, corners):
        for i, j in corners:
            _mouse(canvas, i, j)
        QTest.keyClick(canvas, Qt.Key_Return)
        assert canvas.has_roi()

    def draws_volume():
        drawn = False
        original = sag._draw_mask

        def track_draw(painter, rect):
            nonlocal drawn
            drawn = True
            original(painter, rect)

        with patch.object(sag, "_draw_mask", new=track_draw):
            sag.grab()
        return drawn

    csf = ((6, 7), (10, 7), (10, 12), (6, 12))
    lesion = ((18, 17), (23, 17), (23, 22), (18, 22))
    assert draws_volume()
    window.roi_button.click()
    assert not draws_volume()

    assert window._show_histogram() is None
    assert "先在当前层圈一个 ROI" in window.statusBar().currentMessage()
    draw_roi(sag, csf)
    baseline_points = sag.roi_points()
    reference, error = window._measure_context()
    assert not error and reference["can_set_reference"]
    window._set_reference_roi(reference)

    _mouse(sag, 21, 17)
    assert not sag.has_roi()
    sag.setFocus()
    QTest.keyClick(sag, Qt.Key_Z, Qt.ControlModifier)
    assert sag.roi_points() == baseline_points
    _mouse(sag, 21, 17)
    assert panel.roi_undo_button.isEnabled()
    panel.roi_undo_button.click()
    assert sag.roi_points() == baseline_points

    draw_roi(sag, lesion)
    sag_points = sag.roi_points()
    record, error = window._measure_context()
    assert not error and record["sop_uid"] == reference["sop_uid"]
    image = panel.volume.array[original_k]
    expected_rsi = float(image[sag.roi_mask()].mean() / reference["mean"])
    assert record["ref_ratio_raw"] == expected_rsi

    draw_roi(ax, lesion)
    axial_record, error = window._measure_context()
    assert not error and axial_record["series_uid"] != record["series_uid"]
    assert axial_record["ref_ratio_raw"] is None
    QTest.keyClick(ax, Qt.Key_Z, Qt.ControlModifier)
    assert not ax.has_roi() and sag.roi_points() == sag_points

    window._set_active("sagittal")
    sag.goto_slice(original_k - 1)
    draw_roi(sag, lesion)
    next_layer, error = window._measure_context()
    assert not error and next_layer["sop_uid"] != reference["sop_uid"]
    assert next_layer["ref_ratio_raw"] is None
    sag.goto_slice(original_k)
    draw_roi(sag, lesion)
    window.roi_button.click()
    assert draws_volume()
    whole_layer, error = window._measure_context()
    assert not error and whole_layer["n_pixels"] == image.size
    assert whole_layer["mean"] == float(image.mean())
    assert whole_layer["ref_ratio_raw"] is None
    np.testing.assert_array_equal(panel.mask, mask)
    assert not panel._dirty and measure_mask(panel.volume, panel.mask)["volume_mm3"] == volume


def _check_measurement_save_path(root, exam, original_mask):
    config_path = root / "config.json"
    old_root = root / "records"
    new_root = root / "自定义测量位置"
    new_root.mkdir()
    original_config = {"measurement_root": str(old_root), "export_root": str(root / "bridge")}
    config_path.write_text(json.dumps(original_config), encoding="utf-8")
    volume = load_series(exam["sagittal"]["series_dir"])
    with patch("spine_reader.config._CONFIG_FILE", config_path):
        panel = MeasurementPanel(rater="路径切换时的测量者")
        assert panel.save_path_button.isEnabled()
        panel.set_context(volume, exam, {})
        old_record = panel._entry
        original_manifest = old_record.path.read_bytes()
        assert old_record.record["rater"] == SESSION_RATER
        assert panel.rater.text() == "路径切换时的测量者" and not panel._dirty
        np.testing.assert_array_equal(panel.mask, original_mask)

        layer = panel._k
        edited_layer = panel.mask[layer].copy()
        edited_layer[-1, -1] = not edited_layer[-1, -1]
        panel.apply_slice(layer, edited_layer)
        edited_mask = panel.mask.copy()
        with patch("app.measurement_panel.QFileDialog.getExistingDirectory", return_value=""):
            panel.save_path_button.click()
        assert panel.store.root == old_root
        assert json.loads(config_path.read_text(encoding="utf-8")) == original_config

        with (patch("app.measurement_panel.QFileDialog.getExistingDirectory",
                    return_value=str(root / "missing")), patch.object(QMessageBox, "warning") as warning):
            panel.save_path_button.click()
            warning.assert_called_once()
        assert panel.store.root == old_root and panel._dirty
        assert json.loads(config_path.read_text(encoding="utf-8")) == original_config

        with (patch("app.measurement_panel.QFileDialog.getExistingDirectory", return_value=str(new_root)),
              patch.object(QMessageBox, "warning", side_effect=AssertionError("更换保存路径失败"))):
            panel.save_path_button.click()
            assert panel.store.root == new_root
            assert panel._entry.path == old_record.path and panel._dirty
            np.testing.assert_array_equal(panel.mask, edited_mask)
            panel.save_button.click()
        assert not panel._dirty
        saved = panel._entry
        assert saved.path.is_relative_to(new_root)
        assert saved.record["parent_revision_id"] == old_record.record["revision_id"]
        assert saved.record["rater"] == "路径切换时的测量者"
        assert old_record.path.read_bytes() == original_manifest
        settings = json.loads(config_path.read_text(encoding="utf-8"))
        assert settings["measurement_root"] == str(new_root)
        assert settings["export_root"] == original_config["export_root"]

        fresh = MeasurementPanel(rater="查看记录的测量者")
        assert fresh.store.root == new_root
        fresh.set_context(volume, exam, {})
        assert fresh._entry.path == saved.path
        np.testing.assert_array_equal(fresh.mask, edited_mask)
        old_index = next(index for index, ref in enumerate(fresh._refs, 1)
                         if ref.path == old_record.path)
        fresh.history.setCurrentIndex(old_index)
        assert fresh._entry.path == old_record.path
        assert fresh.rater.text() == "查看记录的测量者" and not fresh._dirty
        np.testing.assert_array_equal(fresh.mask, original_mask)
        fresh.close()
        fresh.deleteLater()
        panel.close()
        panel.deleteLater()
        QApplication.processEvents()


def main():
    qt = QApplication.instance() or QApplication(sys.argv)
    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp)
        first = _make_exam(root, "20240121", True)
        nested_prefix = Path("DICOM", "DICOM")
        second = _make_exam(root, "20241122", False, series_prefix=nested_prefix, patient_id="DEMO-B")
        capture_dir = Path(second["exam_dir"]) / nested_prefix / "capture"
        colors = np.full((4, 5, 3), (17, 91, 183), dtype=np.uint8)
        colors[1, -1] = (170, 55, 12)
        _write_color_capture(second, capture_dir, colors)
        catalog = load_catalog_module().build_catalog(root)
        assert not catalog["skipped"]
        assert catalog["patient_count"] == 2
        exams = [exam for patient in catalog["patients"] for exam in patient["exams"]]
        assert [exam["study_uid"] for exam in exams] == [first["study_uid"], second["study_uid"]]
        assert [exam["series_count"] for exam in exams] == [5, 5]
        store = MeasurementStore(root=root / "records", legacy_root=root / "legacy")
        window = MainWindow(data_root=root, autoload_catalog=False, measurement_store=store,
                            measurement_rater=SESSION_RATER)
        window.show()
        assert not window.sidebar.isTabEnabled(0)
        assert window.measurement_panel.save_path_button.isVisible()
        assert window.measurement_panel.save_path_button.isEnabled()
        window._on_catalog_done(catalog)
        first_patient, second_patient = (window.tree.topLevelItem(i) for i in range(2))
        left, right = first_patient.child(0), second_patient.child(0)
        first_patient.setExpanded(True)
        second_patient.setExpanded(True)
        left.setExpanded(True)
        _check_search_navigation(window, left, right)
        window.tree.setCurrentItem(left)
        _wait(lambda: len(window._volumes) == 3)
        _check_geometry(window, left)
        mask, sop = _check_annotation(window, left, right, root)
        _check_roi(window)
        prior = window._volumes["sagittal"]
        stale = window._exam_request
        window.tree.setCurrentItem(right)
        _wait(lambda: len(window._volumes) == 2)
        assert _visible(window) == {"sagittal", "axial"}
        assert not window.layout_actions["three"].isEnabled()
        assert "无原始冠状位" in window.layout_actions["three"].toolTip()
        window._set_layout_mode("three")
        assert window._layout_mode == "horizontal"
        assert _visible(window) == {"sagittal", "axial"}
        assert "无原始冠状位" in window.statusBar().currentMessage()
        assert window.measurement_panel.volume.meta["study_uid"] == second["study_uid"]
        assert window._volumes["sagittal"].series_dir == second["sagittal"]["series_dir"]
        assert window._volumes["axial"].series_dir == second["axial"]["series_dir"]
        assert not window.measurement_panel.mask.any()
        assert window.measurement_panel.rater.text() == SESSION_RATER
        window._on_volume_loaded(stale, "sagittal", prior)
        assert window.measurement_panel.volume.meta["study_uid"] == second["study_uid"]
        panel = window.measurement_panel
        layer = np.zeros_like(panel.mask[panel._k])
        layer[10:13, 10:13] = True
        panel.apply_slice(panel._k, layer)
        panel.level.setCurrentIndex(panel.level.findData("L4/5"))
        panel.save_button.click()
        assert not panel._dirty and panel._entry.record["rater"] == SESSION_RATER

        all_series = right.child(right.childCount() - 1)
        capture = next(all_series.child(i) for i in range(all_series.childCount())
                       if all_series.child(i).data(0, ROLE_SERIES_DIR) == str(capture_dir))
        window.tree.setCurrentItem(capture)
        _wait(lambda: "other" in window._volumes)
        assert _visible(window) == {"other"}
        image = window._canvases["other"]._render_qimage()
        assert (image.width(), image.height()) == (5, 4)
        assert image.pixelColor(0, 0).getRgb() == (17, 91, 183, 255)
        assert image.pixelColor(4, 1).getRgb() == (170, 55, 12, 255)
        assert window._measure_context() == (None, "灰度统计仅适用于灰度影像")

        # Opening a different study with a fresh window finds the saved record on disk.
        window.close()
        _wait(lambda: not window._threads and not window.isVisible())
        reopened = MainWindow(data_root=root, autoload_catalog=False, measurement_store=store,
                              measurement_rater="另一位测量者")
        reopened.show()
        reopened._on_catalog_done(catalog)
        reopened.tree.setCurrentItem(reopened.tree.topLevelItem(0).child(0))
        _wait(lambda: len(reopened._volumes) == 3 and reopened.measurement_panel._entry is not None)
        assert _visible(reopened) == {"sagittal", "axial"}
        assert reopened.layout_actions["three"].isEnabled()
        assert reopened.measurement_panel._entry.record["rater"] == SESSION_RATER
        rater_input = reopened.measurement_panel.rater
        assert rater_input.text() == "另一位测量者"
        rater_input.selectAll()
        QTest.keyClicks(rater_input, "Updated session rater")
        assert rater_input.text() == "Updated session rater" and not reopened.measurement_panel._dirty
        k = reopened._canvases["sagittal"].current_slice()
        assert reopened.measurement_panel.volume.slices[k].sop_uid == sop
        np.testing.assert_array_equal(reopened.measurement_panel.mask, mask)
        reopened.close()
        _wait(lambda: not reopened._threads and not reopened.isVisible())
        window.deleteLater()
        reopened.deleteLater()
        QApplication.processEvents()
        _check_measurement_save_path(root, first, mask)
    print("GUI 搜索切换、阅片布局、独立 ROI 与同层 RSI、体积勾画、RGB 显示、测量者和保存路径通过")


if __name__ == "__main__":
    main()
