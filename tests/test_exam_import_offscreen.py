# -*- coding: utf-8 -*-
"""单检查文件夹自动识别、规范重命名（新患者自动编号 / 已有患者复用编号 / 原地改名）与增量索引测试。"""
from __future__ import annotations

import csv
import os
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import pydicom
from PySide6.QtWidgets import QApplication, QDialog

import test_gui_offscreen as base
from app.exam_import_dialog import ExamImportDialog
from app.main_window import MainWindow
from spine_reader.catalog import get_catalog
from spine_reader.exam_import import inspect_exam_folder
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


def main():
    app = QApplication.instance() or QApplication(sys.argv)
    with tempfile.TemporaryDirectory() as tmp:
        from app.remote_control import GuiRemoteServer
        with patch.object(GuiRemoteServer, "start"), patch.object(GuiRemoteServer, "stop"):
            run(Path(tmp))
    print("Single exam DICOM auto-recognition, smart rename (existing/new P/R/in-place), incremental catalog and auto-open passed")


if __name__ == "__main__":
    main()
