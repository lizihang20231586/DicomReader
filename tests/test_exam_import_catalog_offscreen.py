# -*- coding: utf-8 -*-
"""Exercise the import button and the immediate visibility of new catalog records."""
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from unittest.mock import patch

from test_gui_offscreen import _make_exam, _wait

from PySide6.QtCore import Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QDialog, QFileDialog, QMessageBox

from app.exam_import_dialog import ExamImportDialog, ExistingPatientDialog
from app.main_window import MainWindow, ROLE_DATA
from app.workers import CatalogWorker
from spine_reader import patient_groups as groups
from spine_reader.measurements import MeasurementStore


def _click_import(window, source, *, after_click=None, before_accept=None, indexed_patient_id=""):
    imported = []

    def accept(dialog):
        if indexed_patient_id:
            def check_patient_search(picker):
                picker.search_edit.setText(indexed_patient_id)
                assert picker.results.topLevelItemCount() == 1
                assert indexed_patient_id in picker.results.topLevelItem(0).text(2)
                return QDialog.Rejected

            with patch.object(ExistingPatientDialog, "exec", new=check_patient_search):
                dialog.patient_search_button.click()
        if before_accept is not None:
            before_accept()
        dialog._on_accept()
        imported.append(dialog.import_result)
        return dialog.result()

    with (
        patch.object(QFileDialog, "getExistingDirectory", return_value=str(source)),
        patch.object(ExamImportDialog, "exec", new=accept),
        patch.object(QMessageBox, "warning", side_effect=AssertionError("unexpected import warning")),
        patch.object(QMessageBox, "critical", side_effect=AssertionError("unexpected import error")),
    ):
        QTest.mouseClick(window.import_exam_btn, Qt.LeftButton)
        if after_click is not None:
            after_click()
        _wait(lambda: bool(imported))
    assert len(imported) == 1 and imported[0] is not None
    return imported[0]


def _assert_search_hit(window, result, query):
    window.search_edit.setText(query)
    _wait(lambda: not window._search_timer.isActive())
    assert window._search_hits == [window.tree.currentItem()]
    assert window.tree.currentItem().data(0, ROLE_DATA)["exam_folder"] == result["target_folder"]
    assert not window.tree.currentItem().isHidden()


def run(base):
    data_root = base / "dicoms"
    original = _make_exam(data_root, "20250101", False, patient_id="SYNTHETIC001")
    incoming = base / "incoming"
    followup = _make_exam(incoming, "20250506", False, patient_id="SYNTHETIC001")
    unrelated = _make_exam(incoming, "20250708", False, patient_id="SYNTHETIC002")
    different_root_exam = _make_exam(incoming, "20250910", False, patient_id="SYNTHETIC003")
    external_during_import = _make_exam(incoming, "20251007", False, patient_id="SYN-DURING-IMPORT")
    store = MeasurementStore(root=base / "records", legacy_root=base / "legacy")
    window = MainWindow(data_root=data_root, measurement_store=store)
    window.show()
    try:
        _wait(lambda: window._catalog is not None and window._catalog_worker is None)
        patient = window._catalog["patients"][0]
        assert window._save_patient_groups(groups.CUSTOM, {"待阅": groups.patient_anchors(patient)})
        window.search_edit.setText("20250101")
        window._open_first_match()
        _wait(lambda: window._ready and not window._load_requests)
        assert window._exam["study_uid"] == original["study_uid"]

        with patch.object(window, "_start_catalog", side_effect=AssertionError("unexpected full scan")):
            result = _click_import(window, followup["exam_dir"])
        current = window.tree.currentItem()
        assert current.data(0, ROLE_DATA)["study_uid"] == followup["study_uid"]
        assert current.parent().parent() is window._folder_items["待阅"]
        assert window.search_edit.text() == ""
        assert window._catalog["patient_count"] == 1
        assert window._catalog["patients"][0]["exam_count"] == 2
        _assert_search_hit(window, result, result["target_folder"])
        _assert_search_hit(window, result, "SYNTHETIC001 2025-05-06")
        _wait(lambda: window._ready and not window._load_requests)

        def add_exam_during_import():
            Path(external_during_import["exam_dir"]).rename(data_root / "20251007")

        fallback = _click_import(window, unrelated["exam_dir"], before_accept=add_exam_during_import)
        _wait(lambda: window._catalog_worker is None and window._ready and not window._load_requests)
        assert window._exam["study_uid"] == unrelated["study_uid"]
        assert window.tree.currentItem().parent().parent() is window._folder_items[groups.UNGROUPED]
        assert {patient["patient_id"] for patient in window._catalog["patients"]} == {
            "SYNTHETIC001", "SYNTHETIC002", "SYN-DURING-IMPORT",
        }
        _assert_search_hit(window, fallback, "SYNTHETIC002 20250708")

        external_ids = {f"SYN-BATCH-{number}" for number in range(1, 5)}
        for number, patient_id in enumerate(sorted(external_ids), start=1):
            _make_exam(data_root, f"202511{number:02}", False, patient_id=patient_id)
        after_batch = _make_exam(incoming, "20251201", False, patient_id="SYN-IMPORT-LATER")

        def assert_waits_for_batch():
            assert window._catalog_worker is not None
            assert window._pending_import_root == data_root

        batch_result = _click_import(
            window, after_batch["exam_dir"],
            after_click=assert_waits_for_batch, indexed_patient_id="SYN-BATCH-4",
        )
        _wait(lambda: window._ready and not window._load_requests)
        assert external_ids <= {patient["patient_id"] for patient in window._catalog["patients"]}
        _assert_search_hit(window, batch_result, "SYN-IMPORT-LATER 20251201")

        second_root = base / "second-root"
        _make_exam(second_root, "20250310", False, patient_id="SYNTHETIC004")
        groups.PatientGroups(second_root).save(groups.MRI, {})
        release = Event()
        catalog_run = CatalogWorker.run

        def pause_catalog(worker):
            if release.wait(5):
                catalog_run(worker)

        with patch.object(CatalogWorker, "run", new=pause_catalog):
            window._start_catalog(str(data_root))
            original_worker = window._catalog_worker
            window.root_edit.setText(str(second_root))
            window.search_edit.setText("20250910")

            def run_waiting_catalog():
                assert window._catalog_worker is original_worker
                assert not original_worker.isInterruptionRequested()
                assert window._pending_import_root == second_root
                QTest.mouseClick(window.import_exam_btn, Qt.LeftButton)
                assert window._catalog_worker is original_worker
                release.set()

            try:
                switched = _click_import(
                    window, different_root_exam["exam_dir"],
                    after_click=run_waiting_catalog, indexed_patient_id="SYNTHETIC004",
                )
            finally:
                release.set()
        _wait(lambda: window._catalog_worker is None and window._ready and not window._load_requests)
        assert Path(window._catalog["root"]) == second_root
        assert window._catalog["patient_count"] == 2
        assert window._exam["study_uid"] == different_root_exam["study_uid"]
        assert window.tree.currentItem().parent().parent() is window._folder_items[groups.MRI_FOLDERS[0]]
        assert window.search_edit.text() == "20250910"
        _assert_search_hit(window, switched, "SYNTHETIC003 20250910")
    finally:
        window.close()
        _wait(lambda: not window._threads and not window.isVisible())


def main():
    app = QApplication.instance() or QApplication([])
    with TemporaryDirectory() as temp:
        base = Path(temp)
        with patch.dict("os.environ", {"LOCALAPPDATA": str(base / "local"), "DHV_CACHE_DIR": str(base / "cache")}):
            run(base)
    print("Exam import index reuse, external additions, patient search, and full index fallback passed.")


if __name__ == "__main__":
    main()
