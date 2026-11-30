# -*- coding: utf-8 -*-
"""单检查文件夹自动识别、规范重命名（新患者自动编号 / 已有患者复用编号 / 原地改名）与增量索引测试。"""
from __future__ import annotations

import csv
import json
import os
import shutil
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import pydicom
from PySide6.QtWidgets import QApplication, QDialog, QMessageBox

import test_gui_offscreen as base
from app.exam_import_dialog import ExamImportDialog, ExistingPatientDialog
from app.main_window import MainWindow
from spine_reader.catalog import get_catalog, load_catalog_module
from spine_reader.exam_import import (
    CatalogRefreshRequired,
    catalog_matches_exam_folders,
    execute_exam_import,
    get_catalog_with_exam_folder_snapshot,
    inspect_exam_folder,
    refresh_catalog_for_single_exam,
    scan_root_conventions,
)
from spine_reader.measurements import MeasurementStore


def _stamp_patient(exam_dir: Path, *, dicom_name: str, patient_id: str, studyinfo_cn: str = ""):
    for dcm in exam_dir.rglob("*.dcm"):
        ds = pydicom.dcmread(dcm)
        ds.PatientName = dicom_name
        ds.PatientID = patient_id
        ds.PatientSex = "M"
        ds.save_as(dcm, enforce_file_format=True)
    if studyinfo_cn:
        (exam_dir / "StudyInfo.dat").write_text(f"{studyinfo_cn} 男 {patient_id}-1\n", encoding="utf-8")


def run(root: Path):
    data_root = root / "dicoms"
    staging = root / "incoming"
    data_root.mkdir()
    staging.mkdir()

    # 1. 在 data_root 准备 1 位已有患者 P0008_测试甲_20250513
    ex_existing = base._make_exam(staging / "seed", "20250513", False, patient_id="10088001")
    seed_dir = Path(ex_existing["exam_dir"])
    _stamp_patient(seed_dir, dicom_name="CE SHI JIA", patient_id="10088001", studyinfo_cn="测试甲")
    seed_target = data_root / "P0008_测试甲_20250513"
    seed_dir.rename(seed_target)

    # 2. 在 data_root 内再放一个尚未重命名的旧日期原始文件夹 202312270001（验证原地重命名 -> R0001_测试乙_20231227）
    ex_raw_inside = base._make_exam(staging / "raw", "20231227", False, patient_id="20099002")
    raw_dir = Path(ex_raw_inside["exam_dir"])
    _stamp_patient(raw_dir, dicom_name="CE SHI YI", patient_id="20099002", studyinfo_cn="测试乙")
    unrenamed_in_root = data_root / "202312270001"
    raw_dir.rename(unrenamed_in_root)

    cat = get_catalog(data_root, force=True)
    store = MeasurementStore(root=root / "records", legacy_root=root / "legacy")
    window = MainWindow(data_root=data_root, autoload_catalog=False, measurement_store=store, measurement_rater="TEST")
    window.show()
    try:
        window._on_catalog_done(cat)
        assert window._catalog["patient_count"] == 2

        # 场景 A：外部新下载的同一患者复查检查（仅含拼音 + 相同 PatientID 主干），应自动匹配 P0008 与中文名「测试甲」并复制重命名
        ex_followup = base._make_exam(staging / "ext_followup", "20250918", False, patient_id="10088001-2")
        followup_src = Path(ex_followup["exam_dir"])
        _stamp_patient(followup_src, dicom_name="CE SHI JIA", patient_id="10088001-2")

        insp_a = inspect_exam_folder(followup_src, data_root=data_root, catalog_data=window._catalog)
        assert not insp_a["inside_data_root"]
        assert insp_a["matched_patient"] is not None
        assert insp_a["suggested_code"] == "P0008"
        assert insp_a["suggested_name"] == "测试甲"
        assert insp_a["suggested_folder"] == "P0008_测试甲_20250918"

        def accept_dialog_a(dlg: ExamImportDialog):
            assert dlg.folder_preview_edit.text() == "P0008_测试甲_20250918"
            assert dlg.selected_mode() == "copy"
            dlg._on_accept()
            return QDialog.Accepted

        with patch.object(ExamImportDialog, "exec", new=accept_dialog_a):
            res_a = window._import_single_exam(str(followup_src))
        assert res_a is not None and res_a["target_folder"] == "P0008_测试甲_20250918"
        assert (data_root / "P0008_测试甲_20250918").is_dir()
        assert followup_src.is_dir()  # 复制模式不改动原目录
        base._wait(lambda: len(window._volumes) >= 2 and not window._load_requests)
        assert window._exam["study_date"] == "20250918"

        # 场景 B：外部全新前瞻患者（20260301 >= 20241201），自动顺延分配 P0009
        ex_new_p = base._make_exam(staging / "ext_new", "20260301", False, patient_id="30077003")
        new_p_src = Path(ex_new_p["exam_dir"])
        _stamp_patient(new_p_src, dicom_name="CE SHI BING", patient_id="30077003")

        def accept_dialog_b(dlg: ExamImportDialog):
            assert dlg.code_edit.text() == "P0009"
            # 用户在弹窗里把拼音改成中文姓名「测试丙」
            dlg.name_edit.setText("测试丙")
            assert dlg.folder_preview_edit.text() == "P0009_测试丙_20260301"
            dlg._on_accept()
            return QDialog.Accepted

        with patch.object(ExamImportDialog, "exec", new=accept_dialog_b):
            res_b = window._import_single_exam(str(new_p_src))
        assert res_b is not None and res_b["target_folder"] == "P0009_测试丙_20260301"
        assert window._catalog["patient_count"] == 3
        base._wait(lambda: len(window._volumes) >= 2 and not window._load_requests)

        # 场景 C：已在 data_root 内的未命名旧检查（20231227 < 20241201），默认原地重命名为 R0001_测试乙_20231227
        def accept_dialog_c(dlg: ExamImportDialog):
            assert dlg.inspection["inside_data_root"]
            assert dlg.selected_mode() == "rename"
            assert dlg.folder_preview_edit.text() == "R0001_测试乙_20231227"
            dlg._on_accept()
            return QDialog.Accepted

        with patch.object(ExamImportDialog, "exec", new=accept_dialog_c):
            res_c = window._import_single_exam(str(unrenamed_in_root))
        assert res_c is not None and res_c["target_folder"] == "R0001_测试乙_20231227"
        assert not unrenamed_in_root.exists()
        assert (data_root / "R0001_测试乙_20231227").is_dir()
        base._wait(lambda: len(window._volumes) >= 2 and not window._load_requests)

        # 校验审计记录表已生成并记录 3 条操作
        audit_csv = data_root / "文件夹导入改名记录.csv"
        assert audit_csv.is_file()
        with audit_csv.open(encoding="utf-8-sig", newline="") as f:
            rows = list(csv.DictReader(f))
        assert [r["新文件夹名"] for r in rows] == [
            "P0008_测试甲_20250918",
            "P0009_测试丙_20260301",
            "R0001_测试乙_20231227",
        ]
    finally:
        window.close()
        base._wait(lambda: not window._threads and not window.isVisible())
        window.deleteLater()
        QApplication.processEvents()


def run_manual_assignment(root: Path):
    data_root = root / "catalog"
    data_root.mkdir(parents=True)
    staging = root / "staging"
    seed_exams = (
        ("P0021", "20250513", "90000001"), ("R0088", "20240225", "90000002"),
        ("", "20240118", "90000002-1"), ("", "20240311", "90000008"), ("", "20240312", "90000009"),
    )
    for code, date, pid in seed_exams:
        exam = base._make_exam(staging / "seeds", date, False, patient_id=pid)
        folder = f"{code + '_' if code else ''}合成同名_{date}"
        Path(exam["exam_dir"]).rename(data_root / folder)

    before = get_catalog(data_root, force=True)
    incoming = base._make_exam(staging / "different", "20260401", False, patient_id="80000003")
    source = Path(incoming["exam_dir"])
    _stamp_patient(source, dicom_name="UNRELATED SYNTHETIC HEADER", patient_id="80000003")
    inspection = inspect_exam_folder(source, data_root=data_root, catalog_data=before)
    assert not inspection["candidates"]

    anonymous_parent = QDialog()
    anonymous_parent._anonymized = True
    anonymous_import = ExamImportDialog(inspection, data_root, anonymous_parent)
    assert not anonymous_import.patient_search_button.isEnabled()
    with patch.object(ExistingPatientDialog, "exec") as open_picker:
        anonymous_import._search_existing_patient()
    open_picker.assert_not_called()

    def choose_patient(picker: ExistingPatientDialog):
        picker.search_edit.setText("合成同名")
        assert picker.results.topLevelItemCount() == 4
        assert not picker.choose_button.isEnabled()
        picker.search_edit.setText("90000008")
        assert picker.results.topLevelItemCount() == 1
        assert picker.results.topLevelItem(0).text(2) == "90000008"
        picker.search_edit.setText("r88")
        assert picker.results.topLevelItemCount() == 1
        assert not picker.choose_button.isEnabled()
        picker.search_edit.setText("90000002")
        assert picker.results.topLevelItemCount() == 1
        item = picker.results.topLevelItem(0)
        assert item.text(0) == "R0088"
        picker.results.setCurrentItem(item)
        picker.choose_button.click()
        return picker.result()

    dialog = ExamImportDialog(inspection, data_root)
    with patch.object(ExistingPatientDialog, "exec", new=choose_patient):
        dialog.patient_search_button.click()
    assert dialog.name_edit.isReadOnly() and dialog.code_edit.isReadOnly()
    assert not dialog.template_combo.isEnabled()
    assert dialog.folder_preview_edit.text() == "R0088_合成同名_20260401"
    with patch("spine_reader.exam_import._replace_patient_assignments", side_effect=OSError("synthetic write failure")):
        with patch.object(QMessageBox, "critical") as warning:
            dialog._on_accept()
    warning.assert_called_once()
    assert dialog.import_result is None and not (data_root / dialog.folder_preview_edit.text()).exists()
    dialog._on_accept()
    result = dialog.import_result
    assert result is not None and source.is_dir()

    incremental = refresh_catalog_for_single_exam(data_root, before, target_dir=result["target_dir"])
    full = get_catalog(data_root, force=True)
    expected_group = {"R0088_合成同名_20240225", "R0088_合成同名_20260401", "合成同名_20240118"}
    for index in (incremental, full):
        exam_groups = [{exam["exam_folder"] for exam in pat["exams"]} for pat in index["patients"]]
        assert expected_group in exam_groups
        assert {"P0021_合成同名_20250513", "合成同名_20240311", "合成同名_20240312"} in exam_groups

    followup = base._make_exam(staging / "same_id", "20260501", False, patient_id="80000003")
    followup_src = Path(followup["exam_dir"])
    _stamp_patient(followup_src, dicom_name="UNRELATED SYNTHETIC HEADER", patient_id="80000003")
    followup_inspection = inspect_exam_folder(followup_src, data_root=data_root, catalog_data=full)
    followup_dialog = ExamImportDialog(followup_inspection, data_root)
    assert followup_dialog.folder_preview_edit.text() == "R0088_合成同名_20260501"
    followup_dialog._on_accept()
    assert followup_dialog.import_result is not None
    final_catalog = get_catalog(data_root, force=True)
    exam_groups = [{exam["exam_folder"] for exam in pat["exams"]} for pat in final_catalog["patients"]]
    assert expected_group | {"R0088_合成同名_20260501"} in exam_groups

    patient = next(pat for pat in followup_inspection["conventions"]["patient_search_options"] if pat["code"] == "R0088")
    mixed = base._make_exam(staging / "mixed", "20260901", False, patient_id="80000003")
    other_uid = pydicom.uid.generate_uid()
    for dcm in Path(mixed["axial"]["series_dir"]).glob("*.dcm"):
        ds = pydicom.dcmread(dcm)
        ds.PatientID = "80000004"
        ds.StudyInstanceUID = other_uid
        ds.save_as(dcm, enforce_file_format=True)
    mixed_inspection = inspect_exam_folder(mixed["exam_dir"], data_root=data_root, catalog_data=final_catalog)
    assert mixed_inspection["mixed_patient_or_study"]
    mixed_folder = "R0088_合成同名_20260901"
    try:
        execute_exam_import(mixed_inspection, data_root=data_root, target_folder_name=mixed_folder, existing_patient=patient)
    except ValueError as exc:
        assert "StudyInstanceUID" in str(exc)
    else:
        raise AssertionError("A folder containing different StudyInstanceUID and PatientID was assigned")
    assert not (data_root / mixed_folder).exists()

    pending = []
    for date in ("20261001", "20261101"):
        exam = base._make_exam(staging / "parallel", date, False, patient_id="80000003")
        pending.append(inspect_exam_folder(exam["exam_dir"], data_root=data_root, catalog_data=final_catalog))
    sources = {Path(inspection["source_dir"]) for inspection in pending}
    copytree = shutil.copytree
    copying = Barrier(2, timeout=10)

    def synchronized_copy(src, dst, *args, **kwargs):
        if Path(src) in sources:
            copying.wait()
        return copytree(src, dst, *args, **kwargs)

    def import_followup(inspection):
        return execute_exam_import(
            inspection, data_root=data_root, target_folder_name=f"R0088_合成同名_{inspection['study_date']}",
            existing_patient=patient,
        )

    with patch("spine_reader.exam_import.shutil.copytree", side_effect=synchronized_copy):
        with ThreadPoolExecutor(max_workers=2) as threads:
            parallel_results = list(threads.map(import_followup, pending))
    assignments = json.loads((data_root / "dhv_patient_groups.json").read_text(encoding="utf-8"))
    assert {assignments[result["study_uid"]]["group"] for result in parallel_results} == {
        assignments[patient["study_uids"][0]]["group"],
    }


def run_catalog_folder_changes(root: Path):
    data_root = root / "catalog"
    data_root.mkdir(parents=True)
    staging = root / "staging"

    def add_exam(code, name, date, patient_id, *, install=True):
        exam = base._make_exam(staging / code, date, False, patient_id=patient_id)
        source = Path(exam["exam_dir"])
        return source.rename(data_root / f"{code}_{name}_{date}") if install else source

    add_exam("P0101", "合成甲", "20250501", "81100001")
    old_folder = add_exam("P0102", "合成乙", "20250503", "81100002")
    old_index = get_catalog(data_root, force=True)
    assert catalog_matches_exam_folders(data_root, old_index)
    old_folder.rename(staging / "removed")
    add_exam("P0103", "合成丙", "20260101", "81100003")
    assert get_catalog(data_root)["patient_count"] == old_index["patient_count"]
    assert not catalog_matches_exam_folders(data_root, old_index)

    incoming = add_exam("P0104", "合成丁", "20260301", "81100004", install=False)
    inspected = inspect_exam_folder(incoming, data_root=data_root, catalog_data=old_index)
    options = inspected["conventions"]["patient_search_options"]
    assert {option["code"] for option in options} == {"P0101", "P0103"}
    refreshed = get_catalog_with_exam_folder_snapshot(data_root)

    add_exam("P0105", "合成戊", "20260401", "81100005")
    add_exam("P0106", "合成己", "20260402", "81100006")
    imported = execute_exam_import(inspected, data_root=data_root, target_folder_name="P0104_合成丁_20260301")
    try:
        refresh_catalog_for_single_exam(data_root, refreshed, target_dir=imported["target_dir"])
    except CatalogRefreshRequired:
        pass
    else:
        raise AssertionError("Incremental refresh ignored newly added exam folders")
    mod = load_catalog_module()
    on_disk = mod.load_catalog(mod.cache_path_for_root(data_root))
    assert on_disk["exam_folder_snapshot"] == refreshed["exam_folder_snapshot"]

    rebuilt = get_catalog_with_exam_folder_snapshot(data_root)
    assert rebuilt["exam_folder_count"] == rebuilt["patient_count"] == 5
    final_inspection = inspect_exam_folder(incoming, data_root=data_root, catalog_data=rebuilt)
    codes = {option["code"] for option in final_inspection["conventions"]["patient_search_options"]}
    assert codes == {"P0101", "P0103", "P0104", "P0105", "P0106"}

    shutil.copytree(data_root / "P0101_合成甲_20250501", data_root / "P0101_合成甲_20250501-2")
    prior_cache = get_catalog(data_root, force=True)
    assert not catalog_matches_exam_folders(data_root, prior_cache)
    with_duplicate = get_catalog_with_exam_folder_snapshot(data_root)
    assert with_duplicate["exam_folder_count"] == 6 and with_duplicate["patient_count"] == 5
    with patch.object(mod, "build_catalog", side_effect=AssertionError("a valid duplicate cache triggered a rebuild")):
        assert get_catalog_with_exam_folder_snapshot(data_root)["exam_folder_snapshot"] == with_duplicate["exam_folder_snapshot"]


def run_pinyin_search():
    patient = {
        "patient_name": "陈鑫",
        "patient_id": "SYNTHETIC-XIN",
        "exams": [{"study_uid": "1.2.3", "exam_folder": "R0999_陈鑫_20240101", "study_date": "20240101"}],
    }
    assert "cx" in MainWindow._patient_search_text(patient).split()
    options = scan_root_conventions(None, {"patients": [patient]})["patient_search_options"]
    picker = ExistingPatientDialog(options)
    try:
        picker.search_edit.setText("CX")
        assert picker.results.topLevelItemCount() == 1
        assert picker.results.topLevelItem(0).text(1) == patient["patient_name"]
    finally:
        picker.close()


def main():
    app = QApplication.instance() or QApplication(sys.argv)
    run_pinyin_search()
    with tempfile.TemporaryDirectory() as tmp:
        from app.remote_control import GuiRemoteServer
        with (
            patch.object(GuiRemoteServer, "start"), patch.object(GuiRemoteServer, "stop"),
            patch.dict(os.environ, {"DHV_CACHE_DIR": str(Path(tmp) / "cache")}),
        ):
            run(Path(tmp))
            run_manual_assignment(Path(tmp) / "manual")
            run_catalog_folder_changes(Path(tmp) / "folder-changes")
    print("Single exam import, manual patient search and assignment, incremental catalog and auto-open passed")


if __name__ == "__main__":
    main()
