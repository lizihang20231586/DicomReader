# -*- coding: utf-8 -*-
"""End-to-end unit and offscreen GUI tests for training dataset export & auto-sync."""
from __future__ import annotations

import csv
import json
import os
import sys
import tempfile
from pathlib import Path
from time import monotonic, sleep
from unittest.mock import patch

import numpy as np
import SimpleITK as sitk

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from PySide6.QtWidgets import QApplication, QMessageBox

import test_gui_offscreen as base
from app.main_window import MainWindow
from app.privacy import HIDDEN
from app.training_dataset_dialog import TrainingDatasetDialog
from spine_reader.load import load_series, sitk_image
from spine_reader.measurements import MeasurementStore
from spine_reader.segmentation_io import write_segmentation
from spine_reader.spinodyne import SpinodyneCache, read_nii_ascii_safe, write_nii_ascii_safe
from spine_reader.training_dataset import (
    ANON_MANIFEST_FILENAME,
    LOCAL_MANIFEST_FILENAME,
    TrainingDatasetExporter,
    training_dataset_settings,
)


def _wait_until(predicate, timeout: float = 10.0):
    app = QApplication.instance()
    deadline = monotonic() + timeout
    while monotonic() < deadline:
        if app is not None:
            app.processEvents()
        if predicate():
            return
        sleep(0.02)
    raise AssertionError("等待后台训练集同步超时")


def _make_legacy_record(legacy_root: Path, vol, level: str, mask: np.ndarray):
    seg_dir = legacy_root / "勾画"
    seg_dir.mkdir(parents=True, exist_ok=True)
    seg_path = seg_dir / f"{vol.meta['series_uid']}.seg.nrrd"
    write_segmentation(
        seg_path,
        mask,
        vol.grid,
        study_uid=vol.meta["study_uid"],
        series_uid=vol.meta["series_uid"],
        revision_id="20240101T000000000000-00000001",
        segment_name="LegacyLDH",
        kind="positive",
    )
    from spine_reader.measurements import measure_mask

    res = measure_mask(vol, mask)
    csv_path = legacy_root / "measurements.csv"
    with csv_path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "patient_id", "study_date", "study_uid", "series_uid",
                "level", "rater", "volume_mm3", "segment_name",
                "segmentation_path", "export_time", "json_path", "slices_csv_path",
            ],
        )
        writer.writeheader()
        writer.writerow({
            "patient_id": vol.meta["patient_id"],
            "study_date": vol.meta["study_date"],
            "study_uid": vol.meta["study_uid"],
            "series_uid": vol.meta["series_uid"],
            "level": level,
            "rater": "SlicerRater",
            "volume_mm3": f"{res['volume_mm3']:.6f}",
            "segment_name": "LegacyLDH",
            "segmentation_path": str(seg_path),
            "export_time": "2024-01-10T12:00:00",
            "json_path": "",
            "slices_csv_path": "",
        })


def _seed_spinodyne_step2(cache: SpinodyneCache, vol):
    ref_img = sitk_image(vol)
    ldh_arr = np.zeros(vol.array.shape, dtype=np.uint8)
    ldh_arr[2, 10:14, 10:14] = 1
    ldh_img = sitk.GetImageFromArray(ldh_arr)
    ldh_img.CopyInformation(ref_img)

    step2_arr = np.zeros(vol.array.shape, dtype=np.int16)
    step2_arr[1:4, 8:16, 8:16] = 95   # L4/5 disc label
    step2_img = sitk.GetImageFromArray(step2_arr)
    step2_img.CopyInformation(ref_img)

    with tempfile.TemporaryDirectory() as tmp:
        ldh_p = Path(tmp) / "ldh.nii.gz"
        s2_p = Path(tmp) / "step2.nii.gz"
        write_nii_ascii_safe(ldh_img, ldh_p)
        write_nii_ascii_safe(step2_img, s2_p)
        cache.store(
            vol,
            ldh_bytes=ldh_p.read_bytes(),
            step2_bytes=s2_p.read_bytes(),
            stagea={"decisions": [{"disc_label": 95, "prob": 0.92, "positive": True}]},
            report={},
            source="unit_test",
        )


def run_all():
    _app = QApplication.instance() or QApplication([])
    with tempfile.TemporaryDirectory(prefix="dicomreader-ds-test-") as tmp:
        root = Path(tmp)
        data_root = root / "影像数据"
        meas_root = root / "正式测量"
        legacy_root = root / "Slicer历史测量"
        spino_root = root / "AI缓存"
        ds_root = root / "LDH分割训练集_中文路径"
        cfg_file = root / "config.json"

        # 构造两位患者：患者 P1 有 2 次随访（防泄漏验证），患者 P2 有 1 次检查（放在历史 Slicer 目录）
        ex_p1_v1 = base._make_exam(data_root / "P1_v1", "20240110", False, patient_id="PAT_001")
        ex_p1_v2 = base._make_exam(data_root / "P1_v2", "20240615", False, patient_id="PAT_001")
        ex_p2_v1 = base._make_exam(data_root / "P2_v1", "20240320", False, patient_id="PAT_002")

        vol_p1_v1 = load_series(ex_p1_v1["sagittal"]["series_dir"])
        vol_p1_v2 = load_series(ex_p1_v2["sagittal"]["series_dir"])
        vol_p2_v1 = load_series(ex_p2_v1["sagittal"]["series_dir"])

        # 为 P2 写入一条历史 Slicer 阳性勾画
        legacy_mask = np.zeros(vol_p2_v1.array.shape, dtype=bool)
        legacy_mask[2, 5:10, 6:12] = True
        _make_legacy_record(legacy_root, vol_p2_v1, "L5/S1", legacy_mask)

        # 为 P1_v1 预置本地 Spinodyne step2 缓存
        spino_cache = SpinodyneCache(spino_root)
        _seed_spinodyne_step2(spino_cache, vol_p1_v1)

        cfg_file.write_text(
            json.dumps({
                "data_root": str(data_root),
                "measurement_root": str(meas_root),
                "legacy_measurement_root": str(legacy_root),
                "spinodyne": {"cache_root": str(spino_root)},
            }),
            encoding="utf-8",
        )

        with patch("spine_reader.config._CONFIG_FILE", cfg_file):
            store = MeasurementStore(meas_root, legacy_root)

            # 1. 验证设置弹窗：通俗因果说明、目录冲突拦截、弹窗内即时同步反馈与保存生效
            dlg = TrainingDatasetDialog(
                store, data_root=data_root, spinodyne_cache=spino_cache,
            )
            dlg.show()
            assert "自动把这例勾画存进上面的文件夹" in dlg.auto_sync_effect.text()
            dlg.auto_sync_chk.setChecked(False)
            assert "平时保存勾画时不生成训练文件" in dlg.auto_sync_effect.text()
            dlg.auto_sync_chk.setChecked(True)

            assert "统一标为 1" in dlg.label_mode_effect.text()
            dlg.label_mode_combo.setCurrentIndex(1)
            assert "1~6" in dlg.label_mode_effect.text()
            dlg.label_mode_combo.setCurrentIndex(0)

            # 目录保护：禁止将训练集设在正式测量目录内
            dlg.root_edit.setText(str(meas_root / "sub"))
            with patch.object(QMessageBox, "warning") as warn_mock:
                dlg._save_only()
                warn_mock.assert_called_once()

            # 先点「立即重新同步全部勾画」：窗口不关闭，且在窗口内亮起绿色完成提示条
            dlg.root_edit.setText(str(ds_root))
            dlg._sync_in_place()
            _wait_until(lambda: dlg.last_report is not None and dlg._worker is None)
            assert dlg.status_note.isVisible() and "已完成同步" in dlg.status_note.text()
            assert dlg.last_report.total_cases == 1  # 历史 Slicer P2 已自动导入！
            assert (ds_root / "imagesTr" / "LDH_0001_0000.nii.gz").is_file()
            assert (ds_root / "labelsTr" / "LDH_0001.nii.gz").is_file()
            dlg.deleteLater()

            saved_cfg = training_dataset_settings()
            assert saved_cfg["configured"] is True and saved_cfg["auto_sync"] is True

            # 2. 验证日常零交互体验：在主窗口勾画并点击「保存记录」，后台静默增量同步
            patients_catalog = {
                "patient_count": 2,
                "patients": [
                    {
                        "patient_name": "张三",
                        "patient_id": "PAT_001",
                        "display_name": "张三 PAT_001",
                        "exam_count": 2,
                        "exams": [ex_p1_v1, ex_p1_v2],
                    },
                    {
                        "patient_name": "李四",
                        "patient_id": "PAT_002",
                        "display_name": "李四 PAT_002",
                        "exam_count": 1,
                        "exams": [ex_p2_v1],
                    },
                ],
            }
            window = MainWindow(
                data_root=data_root,
                autoload_catalog=False,
                measurement_store=store,
                measurement_rater="DrWang",
            )
            panel = window.measurement_panel
            panel._ai_cache = spino_cache
            window.show()
            try:
                window._on_catalog_done(patients_catalog)
                # 打开 P1 第 1 次检查
                window.tree.setCurrentItem(window._patient_items[0].child(0))
                base._wait(lambda: len(window._volumes) >= 2 and not window._load_requests)

                # 验证右侧面板显眼状态徽章已点亮为「● 自动保存中」并显示已存例数
                assert "自动保存中" in panel.dataset_badge.text()
                assert "1 例" in panel.dataset_status_label.text()

                # 测试匿名模式下训练集按钮、状态栏与弹窗不泄露本地路径
                window._set_anonymized(True)
                assert "LDH分割训练集" not in panel.dataset_settings_button.toolTip()
                assert panel.dataset_status_label.text() == HIDDEN
                anon_dlg = TrainingDatasetDialog(
                    store, data_root=data_root, spinodyne_cache=spino_cache, anonymized=True,
                )
                assert "LDH分割训练集" not in anon_dlg.root_edit.displayText()
                assert anon_dlg.summary_label.text() == HIDDEN
                anon_dlg.deleteLater()
                window._set_anonymized(False)

                # 在 P1_v1 勾画 L4/5 并点击「保存记录」
                panel.level.setCurrentIndex(panel.level.findData("L4/5"))
                slice_mask = np.zeros(vol_p1_v1.array.shape[1:], dtype=bool)
                slice_mask[10:16, 12:18] = True
                panel.apply_slice(2, slice_mask)
                panel.save_button.click()

                # 等待后台自动同步完成（无需任何额外点击！），验证面板计数升至 2 例且左下角浮窗弹出
                _wait_until(lambda: not panel._dataset_workers and (ds_root / "labelsTr" / "LDH_0002.nii.gz").is_file())
                assert "2 例" in panel.dataset_status_label.text()
                assert window._corner_toast.isVisible() and "AI 训练数据" in window._corner_toast.text()
                assert (ds_root / "imagesTr" / "LDH_0002_0000.nii.gz").is_file()
                # 验证附带了本地已缓存的 Spinodyne step2 结构掩膜
                assert (ds_root / "spinePriorTr" / "LDH_0002_step2.nii.gz").is_file()

                # 校验导出的 NIfTI 与原图物理仿射和体素 100% 对齐
                img_nii = read_nii_ascii_safe(ds_root / "imagesTr" / "LDH_0002_0000.nii.gz")
                lbl_nii = read_nii_ascii_safe(ds_root / "labelsTr" / "LDH_0002.nii.gz")
                assert np.allclose(img_nii.GetOrigin(), vol_p1_v1.grid.origin, atol=1e-5)
                assert np.allclose(img_nii.GetSpacing(), vol_p1_v1.grid.spacing, atol=1e-5)
                assert np.allclose(img_nii.GetDirection(), vol_p1_v1.grid.direction, atol=1e-5)
                assert img_nii.GetOrigin() == lbl_nii.GetOrigin()
                lbl_arr = sitk.GetArrayFromImage(lbl_nii)
                assert int(np.count_nonzero(lbl_arr == 1)) == 36

                # 同序列再勾画第二个显著突出节段 L5/S1，验证自动合并且保持同一 CaseID (LDH_0002)
                panel.history.setCurrentIndex(0)  # 新建勾画
                panel.level.setCurrentIndex(panel.level.findData("L5/S1"))
                slice_mask_2 = np.zeros(vol_p1_v1.array.shape[1:], dtype=bool)
                slice_mask_2[20:24, 14:19] = True  # 20 voxels
                panel.apply_slice(3, slice_mask_2)
                panel.save_button.click()
                _wait_until(lambda: not panel._dataset_workers)
                lbl_arr_merged = sitk.GetArrayFromImage(read_nii_ascii_safe(ds_root / "labelsTr" / "LDH_0002.nii.gz"))
                assert int(np.count_nonzero(lbl_arr_merged == 1)) == 36 + 20

                # 在 P1_v2（同一患者的重吸收随访残余突出）保存勾画
                mask_v2 = np.zeros(vol_p1_v2.array.shape, dtype=bool)
                mask_v2[2, 11:14, 13:16] = True
                store.save(vol_p1_v2, mask_v2, "L4/5", "DrWang", patient_name="张三")
                exporter = TrainingDatasetExporter(spinodyne_cache=spino_cache)
                rep = exporter.sync_all(store, data_root=data_root)
                assert rep.total_cases == 3
                assert rep.total_patients == 2  # 3 次检查归属 2 位患者！

                # 校验 splits_final.json：同一患者 P1 的两次检查（LDH_0002 与 LDH_0003）绝不跨折泄漏
                splits = json.loads((ds_root / "splits_final.json").read_text(encoding="utf-8"))
                assert len(splits) == 2
                for fold in splits:
                    in_train = {"LDH_0002", "LDH_0003"} <= set(fold["train"])
                    in_val = {"LDH_0002", "LDH_0003"} <= set(fold["val"])
                    assert in_train ^ in_val, f"同一患者的前后随访发生跨折泄漏：{fold}"

                # 校验切换为 multi_level 编码并取消历史勾画后，自动重写标签并清理 LDH_0001
                exporter_ml = TrainingDatasetExporter(
                    dataset_root=ds_root,
                    label_mode="multi_level",
                    include_legacy=False,
                    include_spine_prior=False,
                    spinodyne_cache=spino_cache,
                )
                rep_ml = exporter_ml.sync_all(store, data_root=data_root)
                assert rep_ml.total_cases == 2 and rep_ml.removed_cases == 1
                assert not (ds_root / "labelsTr" / "LDH_0001.nii.gz").exists()
                assert not (ds_root / "spinePriorTr").exists()
                lbl_ml = sitk.GetArrayFromImage(read_nii_ascii_safe(ds_root / "labelsTr" / "LDH_0002.nii.gz"))
                assert set(np.unique(lbl_ml)) == {0, 5, 6}  # 5=L4/5, 6=L5/S1

                # 校验完全归零记录（confirmed_zero）不会被收录，且若覆盖原有单节段阳性会自动从训练集移除
                zero_evidence = {
                    "is_final": True,
                    "confirmed_resorption": True,
                    "confirmed_same_patient": True,
                    "earlier_study_uid": vol_p1_v1.meta["study_uid"],
                    "earlier_series_uid": vol_p1_v1.meta["series_uid"],
                    "earlier_study_date": vol_p1_v1.meta["study_date"],
                    "earlier_level": "L4/5",
                    "earlier_sop_uid": vol_p1_v1.slices[2].sop_uid,
                    "earlier_revision_id": None,
                    "earlier_volume_mm3": None,
                    "confirmed_earlier_herniation": True,
                }
                store.save(
                    vol_p1_v2,
                    np.zeros(vol_p1_v2.array.shape, dtype=bool),
                    "L4/5",
                    "DrWang",
                    earlier_vol=vol_p1_v1,
                    zero_evidence=zero_evidence,
                    patient_name="张三",
                )
                rep_after_zero = exporter_ml.sync_volume(vol_p1_v2, store, data_root=data_root)
                assert rep_after_zero.removed_cases == 1
                assert rep_after_zero.total_cases == 1
                assert not (ds_root / "labelsTr" / "LDH_0003.nii.gz").exists()

                # 校验脱敏表不含患者真名与原始 ID，本地溯源表含完整对照
                anon_text = (ds_root / ANON_MANIFEST_FILENAME).read_text(encoding="utf-8")
                assert "张三" not in anon_text and "PAT_001" not in anon_text
                local_text = (ds_root / LOCAL_MANIFEST_FILENAME).read_text(encoding="utf-8-sig")
                assert "张三" in local_text and "PAT_001" in local_text
            finally:
                window.close()
                window.deleteLater()

    print("test_training_dataset: ALL PASSED", flush=True)


if __name__ == "__main__":
    run_all()
