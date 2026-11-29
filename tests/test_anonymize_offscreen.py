"""Synthetic-only checks for display privacy and the normal screenshot action."""
from __future__ import annotations

import csv
import json
import os
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from PySide6.QtGui import QImage
from PySide6.QtWidgets import QApplication, QCheckBox, QComboBox, QDialog, QLabel, QLineEdit, QMessageBox


class Socket:
    def __init__(self):
        self.chunks = []

    def write(self, data):
        self.chunks.append(bytes(data))

    def flush(self):
        pass


def command(window, **request):
    sock = Socket()
    window._remote_server._handle_request(sock, request)
    return json.loads(b"".join(sock.chunks).decode("utf-8"))


def run(root):
    import numpy as np
    import pydicom
    import test_gui_offscreen as base
    from app.main_window import MainWindow
    from app.privacy import HIDDEN, NOTICE
    from app.roi_dialog import HistogramDialog
    from app.screenshots import capture_screenshot
    from spine_reader.measurements import MeasurementStore

    name, ident, description = "PRIVACY_PATIENT_NAME", "PRIVACY_PATIENT_ID", "Sag T2 PRIVACY_DESCRIPTION"
    exam = base._make_exam(root / "PRIVACY_PATH", "20240121", True, patient_id=ident)
    for path in Path(exam["sagittal"]["series_dir"]).glob("*.dcm"):
        dataset = pydicom.dcmread(path)
        dataset.PatientName, dataset.PatientBirthDate = name, "19550709"
        dataset.SeriesDescription = description
        dataset.save_as(path, enforce_file_format=True)
    patient = {
        "patient_name": name, "patient_id": ident, "display_name": f"{name} {ident}",
        "exam_count": 1, "exams": [exam],
    }
    store = MeasurementStore(root=root / "PRIVACY_RECORD_PATH", legacy_root=root / "legacy")
    window = MainWindow(data_root=root / "PRIVACY_PATH", autoload_catalog=False,
                        measurement_store=store, measurement_rater="PRIVACY_RATER")
    window.show()
    try:
        window._on_catalog_done({"patients": [patient], "patient_count": 1})
        window.tree.setCurrentItem(window._patient_items[0].child(0))
        base._wait(lambda: len(window._volumes) == 3 and not window._load_requests)
        window._set_active("sagittal")
        raw, error = window._measure_context()
        assert not error and raw["patient"] == name
        window._add_result(raw)
        window._show_histogram()
        histogram = window.findChildren(HistogramDialog)[0]
        panel = window.measurement_panel
        panel.note.setText(f"PRIVACY_ERROR {exam['exam_dir']}")
        panel.note.setToolTip(exam["exam_dir"])
        panel.ai_status_label.setText(f"PRIVACY_AI_ERROR {ident}")
        window.search_edit.setText(name)
        window._search_timer.stop()

        window._set_anonymized(True)
        assert window.root_edit.echoMode() == QLineEdit.Password
        assert window.search_edit.echoMode() == QLineEdit.Password
        assert window.search_edit.text() == name and name not in window.search_edit.displayText()
        assert "PRIVACY" not in window.root_edit.toolTip()
        assert panel.rater.text() == "PRIVACY_RATER" and "PRIVACY" not in panel.rater.displayText()
        assert panel.note.text() == HIDDEN and "PRIVACY" not in panel.note.toolTip()
        assert panel.ai_status_label.text() == HIDDEN
        panel.note.setText("PRIVACY_LATE_ERROR")
        panel.save_path_button.setToolTip("PRIVACY_LATE_PATH")
        assert panel.note.text() == HIDDEN and "PRIVACY" not in panel.save_path_button.toolTip()
        assert NOTICE in window.anon_button.toolTip()
        assert window.privacy_notice.isVisible()
        assert "PRIVACY" not in histogram.windowTitle() + histogram.identity_label.text()
        assert histogram.context["patient"] == name
        results = window._results()
        assert results.rows[0]["patient"] == name
        assert name not in results._text() and description not in results._text()
        for row in range(window.meta_table.rowCount()):
            key, value = (window.meta_table.item(row, col).text() for col in (0, 1))
            if key in {"姓名", "PatientID", "序列描述", "协议名", "SeriesInstanceUID", "序列目录"}:
                assert value == HIDDEN
        for item in window._patient_items:
            pending = [item]
            while pending:
                child = pending.pop()
                assert "PRIVACY" not in child.text(0) + child.toolTip(0)
                pending.extend(child.child(index) for index in range(child.childCount()))
        drawn_text = []
        canvas = window.canvas
        original = canvas._draw_overlay

        def inspect_overlay(painter, rows, **kwargs):
            # A plain wrapper never retains the stack-local QPainter between paint events.
            drawn_text.extend(text for text, _ in rows)
            return original(painter, rows, **kwargs)

        with patch.object(canvas, "_draw_overlay", new=inspect_overlay):
            assert not canvas.grab().isNull()
        assert not any("PRIVACY" in text for text in drawn_text)
        assert "患者信息已隐藏" in drawn_text

        status = window._remote_server.collect_status()
        serialized = json.dumps(status)
        for token in (name, ident, description, "PRIVACY_PATH", exam["study_uid"],
                      exam["sagittal"]["series_uid"], window._volumes["sagittal"].meta["frame_uid"]):
            assert token not in serialized
        for request in (
                {"action": "search_patient", "text": name},
                {"action": "open_exam", "query": "PRIVACY_NO_SUCH_PERSON"},
                {"action": "screenshot", "out_path": str(root / "whole.png")}):
            reply = command(window, **request)
            # The chosen output path is intentionally returned so callers can open the artifact.
            reply.pop("screenshot_path", None)
            assert "PRIVACY" not in json.dumps(reply)
        assert QImage(str(root / "whole.png")).width() == window.width()

        # Local research saves keep the identity and exact pixels.
        panel.level.setCurrentIndex(panel.level.findData("L4/5"))
        edited = panel.mask[panel._k].copy()
        edited[10:13, 10:13] = True
        panel.apply_slice(panel._k, edited)
        assert panel._save()
        assert panel._entry.record["source"]["patient_name"] == name
        np.testing.assert_array_equal(panel.mask[panel._k], edited)
        results.save_csv(root / "local_research.csv")
        with (root / "local_research.csv").open(encoding="utf-8-sig", newline="") as stream:
            assert name in list(csv.reader(stream))[1]

        window._set_anonymized(False)
        assert window.root_edit.echoMode() == QLineEdit.Normal
        assert "PRIVACY_LATE_ERROR" == panel.note.text() or not panel.note.text().startswith(HIDDEN)
        assert name in results._text() and description in histogram.windowTitle()
        assert "PRIVACY_PATH" in window.root_edit.displayText()
        # Viewport HUD reads PatientName/PatientID strictly from DICOM header, independent of tree label.
        window._patient_items[0].setText(0, "TREE_OVERRIDE_NAME")
        visible_text = []
        with patch.object(canvas, "_draw_overlay",
                          new=lambda p, rows, **kw: (visible_text.extend(t for t, _ in rows),
                                                     original(p, rows, **kw))[1]):
            assert not canvas.grab().isNull()
        assert f"DICOM: {name} · ID {ident}" in visible_text
        assert not any("TREE_OVERRIDE_NAME" in t for t in visible_text)

        # A capture can temporarily anonymize a normally displayed window, then restore it.
        capture = capture_screenshot(window, root / "active.png", target="active", anonymized=True)
        assert capture["anonymized"] and capture["privacy_notice"] == NOTICE
        assert not window._anonymized and window.root_edit.echoMode() == QLineEdit.Normal
        image = QImage(str(root / "active.png"))
        assert image.width() == window.canvas.width() and not image.isNull()
        (root / "blocked").write_text("file", encoding="utf-8")
        try:
            capture_screenshot(window, root / "blocked" / "fail.png", anonymized=True)
        except OSError:
            pass
        else:
            raise AssertionError("PNG write failure was not reported")
        assert not window._anonymized

        # Exercise the user-visible status-bar button, including the default choices.
        def accept_dialog(dialog):
            assert dialog.findChild(QComboBox, "screenshotTarget").currentData() == "active"
            assert dialog.findChild(QCheckBox, "screenshotAnonymized").isChecked()
            assert any(NOTICE in label.text() for label in dialog.findChildren(QLabel))
            return QDialog.Accepted

        with patch("PySide6.QtWidgets.QDialog.exec", new=accept_dialog), patch(
                "PySide6.QtWidgets.QFileDialog.getSaveFileName", return_value=(str(root / "ui"), "")):
            window.screenshot_button.click()
        assert (root / "ui.png").is_file() and not window._anonymized
        with patch("PySide6.QtWidgets.QDialog.exec", new=accept_dialog), patch(
                "PySide6.QtWidgets.QFileDialog.getSaveFileName", return_value=(str(root / "blocked" / "ui.png"), "")), patch(
                "PySide6.QtWidgets.QMessageBox.warning") as warning:
            window.screenshot_button.click()
        assert warning.called
    finally:
        window.measurement_panel._dirty = False
        window.close()
        base._wait(lambda: not window._threads)


def main():
    app = QApplication.instance() or QApplication(sys.argv)
    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp)
        original_read = Path.read_text

        def read_synthetic_json(path, *args, **kwargs):
            # Test defaults ignore personal configuration and use only this temporary fixture.
            if path.suffix == ".json" and not path.is_relative_to(root):
                return "{}"
            return original_read(path, *args, **kwargs)

        with patch.object(Path, "read_text", read_synthetic_json):
            from app.remote_control import GuiRemoteServer
            with patch.object(GuiRemoteServer, "start"), patch.object(GuiRemoteServer, "stop"):
                run(root)
    print("Anonymous UI, RPC, local record retention and screenshot save/failure checks passed")


if __name__ == "__main__":
    try:
        main()
    except Exception:
        import traceback
        traceback.print_exc()
        raise SystemExit(1)
