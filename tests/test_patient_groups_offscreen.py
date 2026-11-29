# -*- coding: utf-8 -*-
"""Exercise patient folders using a temporary index, images, and settings."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from pydicom import dcmread
from pydicom.uid import generate_uid

from test_gui_offscreen import AX, _make_exam, _series, _wait

from PySide6.QtCore import Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QInputDialog, QMessageBox

from app.main_window import MainWindow, ROLE_DATA
from spine_reader import patient_groups as groups
from spine_reader.measurements import MeasurementStore


def _view(window, mode):
    window.patient_view.setCurrentIndex(window.patient_view.findData(mode))


def _sort(window, order):
    window.patient_sort.setCurrentIndex(window.patient_sort.findData(order))


def _patient_ids(items):
    return [item.data(0, ROLE_DATA)["patient_id"] for item in items]


def _patients(folder):
    return set(_patient_ids(folder.child(index) for index in range(folder.childCount())))


def _misc_study(root, patient_id, date, modality):
    exam = dict(exam_dir=str(root / date), study_uid=generate_uid(), study_date=date,
                patient_id=patient_id)
    series = _series(exam, "misc", "Research sequence", generate_uid(), [(AX, (0, 0, 0))])
    if modality != "MR":
        image = Path(series["series_dir"]) / "1.dcm"
        ds = dcmread(image)
        ds.Modality = modality
        ds.save_as(image, enforce_file_format=True)


def main():
    app = QApplication.instance() or QApplication([])
    with TemporaryDirectory() as temp:
        base = Path(temp)
        root = base / "影像"
        _make_exam(root, "20240101", False, patient_id="MRI-ONE")
        _make_exam(root, "20240102", False, patient_id="MRI-MULTI")
        _make_exam(root, "20240203", False, patient_id="MRI-MULTI")
        _misc_study(root, "CT-ONLY", "20240104", "CT")
        _misc_study(root, "MRI-OTHER", "20240105", "MR")
        _misc_study(root, "MRI-OTHER", "20230106", "CT")
        store = MeasurementStore(root=base / "records", legacy_root=base / "legacy")
        with patch.dict("os.environ", {"LOCALAPPDATA": str(base / "settings")}):
            window = MainWindow(data_root=root, measurement_store=store)
            window.show()
            _wait(lambda: window._catalog is not None)
            _view(window, groups.MRI)
            one, many, none = (window._folder_items[name] for name in groups.MRI_FOLDERS)
            assert _patients(one) == {"MRI-ONE", "MRI-OTHER"}
            assert _patients(many) == {"MRI-MULTI"}
            assert _patients(none) == {"CT-ONLY"}
            assert groups.mri_exam_summary({"exams": [
                {"study_uid": "1.2", "sagittal": {"n_files": 6}, "supplement_study_uid": "1.3",
                 "study_date": "20240102", "supplement_study_date": "20240110"},
                {"study_uid": "1.2", "axial": {"n_files": 6}, "study_date": "20240102"},
                {"study_uid": "1.4", "axial": {"n_files": 6}, "study_date": "20210231"},
            ]}) == (2, "2024-01-02")
            _sort(window, groups.FIRST_MRI_DESC)
            one = window._folder_items[groups.MRI_FOLDERS[0]]
            assert _patient_ids(one.child(index) for index in range(one.childCount())) == ["MRI-OTHER", "MRI-ONE"]
            _view(window, groups.ALL)
            assert _patient_ids(window._patients_in_tree_order()) == ["MRI-OTHER", "MRI-MULTI", "MRI-ONE", "CT-ONLY"]
            _sort(window, groups.FIRST_MRI_ASC)
            assert _patient_ids(window._patients_in_tree_order()) == ["MRI-ONE", "MRI-MULTI", "MRI-OTHER", "CT-ONLY"]
            assert "2024-01-05" in window.tree.topLevelItem(2).toolTip(0)
            window.search_edit.setText("MRI")
            window._apply_patient_filter()
            assert _patient_ids(hit.parent() for hit in window._search_hits)[0] == "MRI-ONE"
            window.search_edit.clear()
            _sort(window, groups.CATALOG_ORDER)

            with patch.object(QInputDialog, "getText", return_value=("待复核", True)):
                QTest.mouseClick(window.new_group_btn, Qt.LeftButton)
            assert window.patient_view.currentData() == groups.CUSTOM
            assert window._folder_items["待复核"].childCount() == 0
            ungrouped = window._folder_items[groups.UNGROUPED]
            selected = [ungrouped.child(index) for index in range(ungrouped.childCount())
                        if ungrouped.child(index).data(0, ROLE_DATA)["patient_id"] in {"MRI-MULTI", "MRI-ONE"}]
            for index, patient in enumerate(selected):
                window.tree.scrollToItem(patient)
                app.processEvents()
                pos = window.tree.visualItemRect(patient).center()
                QTest.mouseClick(window.tree.viewport(), Qt.LeftButton, Qt.ControlModifier if index else Qt.NoModifier, pos)
            assert len(window._selected_patients()) == 2
            with patch.object(QInputDialog, "getItem", return_value=("待复核", True)):
                QTest.mouseClick(window.assign_group_btn, Qt.LeftButton)
            assert _patients(window._folder_items["待复核"]) == {"MRI-MULTI", "MRI-ONE"}

            window.search_edit.setText("MRI-MULTI")
            window._open_first_match()
            _wait(lambda: window._ready and not window._load_requests)
            original = window._exam_item
            assert original.parent().parent() is window._folder_items["待复核"]
            assert window._folder_items[groups.UNGROUPED].isHidden()
            assert len(window._search_hits) == 2
            window._step_search_hit(1)
            _wait(lambda: window._ready and not window._load_requests)
            current = window._exam_item
            assert current is not original
            assert window._remote_server._find_exam_item("MRI-MULTI", "20240102", 0) is original
            volume = window._volumes["sagittal"]
            _sort(window, groups.FIRST_MRI_ASC)
            assert window._exam_item is current and window._volumes["sagittal"] is volume
            window.search_edit.clear()
            _view(window, groups.MRI)
            assert window._exam_item is current and window._volumes["sagittal"] is volume
            assert window.tree.currentItem() is current
            _view(window, groups.CUSTOM)
            folder = window._folder_items["待复核"]
            assert _patient_ids(folder.child(index) for index in range(folder.childCount())) == ["MRI-ONE", "MRI-MULTI"]
            window.close()
            _wait(lambda: not window._threads and not window.isVisible())

            _make_exam(root, "20241006", False, patient_id="MRI-ONE")
            reopened = MainWindow(data_root=root, measurement_store=store)
            reopened.show()
            _wait(lambda: reopened._catalog is not None)
            assert reopened.patient_view.currentData() == groups.CUSTOM
            assert reopened.patient_sort.currentData() == groups.FIRST_MRI_ASC
            assert _patients(reopened._folder_items["待复核"]) == {"MRI-MULTI", "MRI-ONE"}
            _view(reopened, groups.MRI)
            assert _patients(reopened._folder_items[groups.MRI_FOLDERS[1]]) == {"MRI-MULTI", "MRI-ONE"}
            _view(reopened, groups.CUSTOM)
            _sort(reopened, groups.CATALOG_ORDER)
            folder = reopened._folder_items["待复核"]
            reopened._assign_patients([folder.child(0)], groups.UNGROUPED)
            assert _patients(reopened._folder_items["待复核"]) == {"MRI-ONE"}
            with patch.object(QInputDialog, "getText", return_value=("已复核", True)):
                reopened._rename_patient_group("待复核")
            assert _patients(reopened._folder_items["已复核"]) == {"MRI-ONE"}
            with patch.object(QMessageBox, "question", return_value=QMessageBox.Yes):
                reopened._delete_patient_group("已复核")
            assert "已复核" not in reopened._folder_items
            assert _patients(reopened._folder_items[groups.UNGROUPED]) == {"MRI-MULTI", "MRI-ONE", "CT-ONLY", "MRI-OTHER"}
            assert len(list(root.rglob("*.dcm"))) > 2
            reopened.close()
            _wait(lambda: not reopened._threads and not reopened.isVisible())
            assert groups.PatientGroups(base / "另一个影像目录").groups == {}
            files = list((base / "settings").rglob("*.json"))
            assert len(files) == 1
            assert "MRI-ONE" not in files[0].read_text(encoding="utf-8")
    print("Patient groups: MRI counts, first MRI sort, batch assignment, search, persistence and refresh passed.")


if __name__ == "__main__":
    main()
