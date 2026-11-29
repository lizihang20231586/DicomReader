"""Regression checks for DICOM geometry, local revisions and terminal zero evidence."""
from __future__ import annotations

from dataclasses import replace
from datetime import datetime
import hashlib
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
from openpyxl import load_workbook

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from spine_reader.geometry import SliceGeometry, regular_grid
from spine_reader.load import SeriesVolume
from spine_reader.measurement_summary import SUMMARY_FILENAME
from spine_reader.measurements import MeasurementStore, measure_mask
from spine_reader.segmentation_io import Segmentation, map_segmentation


def source(study_suffix="1", date="20250101", *, series_suffix="1"):
    study = f"1.2.3.{study_suffix}"
    series = f"{study}.{series_suffix}"
    frames = tuple(
        SliceGeometry(
            study_uid=study, series_uid=series, frame_uid=f"{study}.2",
            sop_uid=f"{series}.{k + 1}", instance_number=k + 1,
            origin=(k * 3.2, 5, 8), direction_i=(0, 1, 0), direction_j=(0, 0, -1),
            pixel_i_mm=0.33, pixel_j_mm=0.71, rows=5, cols=7, thickness_mm=3.0,
        )
        for k in range(3)
    )
    return SeriesVolume(
        series_dir="", array=np.zeros((3, 5, 7), dtype=np.uint8), files=[],
        geometry={"spacing_between_slices_mm": 999}, spacing=(0.33, 0.71, 999),
        meta={
            "study_uid": study, "series_uid": series, "study_date": date,
            "patient_id": "local-a", "patient_birth_date": "19750330", "patient_sex": "F",
            "series_description": "T2W_TSE sag", "modality": "MR",
            "original_slice_series": True,
        },
        plane="sagittal", slices=frames, grid=regular_grid(frames),
    )


def lesion(vol):
    mask = np.zeros_like(vol.array, dtype=bool)
    mask[0, 1, 2] = True
    mask[2, 3, 4:6] = True
    return mask


def manual_evidence(prior):
    return {
        "earlier_study_uid": prior.meta["study_uid"],
        "earlier_series_uid": prior.meta["series_uid"],
        "earlier_sop_uid": prior.slices[0].sop_uid,
        "earlier_study_date": prior.meta["study_date"],
        "earlier_level": "L4/5", "earlier_revision_id": None, "earlier_volume_mm3": None,
        "confirmed_earlier_herniation": True, "is_final": True,
        "confirmed_resorption": True, "confirmed_same_patient": True,
    }


class MeasurementsTest(unittest.TestCase):
    def setUp(self):
        temp = self.enterContext(TemporaryDirectory())
        self.store = MeasurementStore(Path(temp) / "测量", legacy_root=None)
        self.vol = source()

    def test_regular_measurement_and_native_sop_reopen(self):
        vol = self.vol
        mask = lesion(vol)
        saved = self.store.save(vol, mask, "L4/5", "测试者", current_k=2)
        self.assertEqual(saved.record["status"], "measured")
        self.assertAlmostEqual(saved.record["t_plus_g_mm"], 3.2)
        self.assertAlmostEqual(saved.record["slices"][2]["area_mm2"], 2 * .33 * .71)
        self.assertAlmostEqual(saved.record["volume_mm3"], 3 * .33 * .71 * 3.2)
        self.assertEqual(saved.reference.segmentation_path.suffixes, [".seg", ".nrrd"])
        frames = vol.slices[::-1]
        reordered = replace(vol, slices=frames, grid=regular_grid(frames), array=vol.array[::-1])
        opened = self.store.open(reordered)
        self.assertTrue(np.array_equal(opened.mask, mask[::-1]))
        self.assertEqual(opened.record["current_sop_uid"], vol.slices[2].sop_uid)
        self.assertEqual(opened.record["slices"][0]["n_pixels"], 2)
        wrong_exam = source("2", "20251101")
        with self.assertRaisesRegex(ValueError, "不属于当前"):
            self.store.open(wrong_exam, saved.reference)

    def test_named_revisions_and_excel_replace_only_the_same_exam_and_level(self):
        vol = replace(self.vol, meta={**self.vol.meta, "study_time": "134527"})
        patient_name = "测试:甲"
        mask = lesion(vol)
        first = self.store.save(vol, mask, "L4/5", "首次测量", patient_name=patient_name)
        self.assertTrue(first.path.is_file())
        other_level = self.store.save(vol, mask, "L5/S1", "另一节段", patient_name=patient_name)
        follow_up = source("2", "20251101")
        other_exam = self.store.save(follow_up, lesion(follow_up), "L4/5", "复查测量",
                                     patient_name=patient_name)
        new_mask = mask.copy()
        new_mask[1, 1, 2] = True
        latest = self.store.save(vol, new_mask, "L4/5", "重新测量", patient_name=patient_name,
                                 parent_revision_id=first.reference.revision_id)
        self.assertFalse(first.path.parent.exists())
        for saved in (other_level, other_exam, latest):
            self.assertEqual(saved.summary_error, "")
            self.assertTrue(saved.path.is_file())
            self.assertEqual(saved.path.parent.parent, self.store.root)
        self.assertIn("测试-甲_L4-5_检查2025-01-01_13-45-27", latest.path.parent.name)
        self.assertTrue(latest.path.parent.name.startswith(
            datetime.fromisoformat(latest.record["saved_at"]).strftime("%Y-%m-%d_%H-%M-%S")))
        self.assertEqual(self.store.open(vol).record["parent_revision_id"], first.reference.revision_id)
        np.testing.assert_array_equal(self.store.open(vol).mask, new_mask)
        self.assertEqual({ref.revision_id for ref in self.store.list_records(vol)},
                         {latest.reference.revision_id, other_level.reference.revision_id})

        workbook = load_workbook(self.store.root / SUMMARY_FILENAME)
        self.addCleanup(workbook.close)
        sheet = workbook["测量记录"]
        columns = {cell.value: cell.column for cell in sheet[1]}
        self.assertEqual(sheet.max_row, 4)
        rows = {sheet.cell(row, columns["测量者"]).value: row for row in range(2, sheet.max_row + 1)}
        self.assertEqual(set(rows), {"重新测量", "另一节段", "复查测量"})
        row = rows["重新测量"]
        self.assertEqual(row, 2)
        self.assertEqual(sheet.cell(row, columns["患者姓名"]).value, patient_name)
        self.assertIsInstance(sheet.cell(row, columns["测量时间"]).value, datetime)
        self.assertEqual(sheet.cell(row, columns["检查时间"]).value, datetime(2025, 1, 1, 13, 45, 27))
        self.assertAlmostEqual(sheet.cell(row, columns["总体积 (mm³)"]).value, latest.record["volume_mm3"])
        self.assertEqual(sheet.cell(row, columns["记录文件夹"]).hyperlink.target,
                         latest.path.parent.resolve().as_uri())
        self.assertEqual(sheet.cell(rows["另一节段"], columns["突出节段"]).value, "L5/S1")

    def test_same_exam_and_level_replaces_record_from_another_series(self):
        original = self.store.save(self.vol, lesion(self.vol), "L4/5", "首次测量")
        identity = f"{self.vol.meta['study_uid']}\n{self.vol.meta['series_uid']}"
        legacy_folder = self.store.root / hashlib.sha256(identity.encode()).hexdigest()[:32]
        legacy_path = legacy_folder / original.reference.revision_id
        root = self.store.root.resolve()
        self.assertEqual(original.path.parent.resolve().parent, root)
        self.assertEqual(legacy_path.resolve().parent.parent, root)
        legacy_folder.mkdir()
        original.path.parent.rename(legacy_path)
        self.assertEqual(self.store.open(self.vol).reference.path, legacy_path / "measurement.json")
        alternative = source(series_suffix="3")
        newer = self.store.save(alternative, lesion(alternative), "L4/5", "另一序列")
        self.assertFalse(legacy_path.exists())
        self.assertEqual(self.store.list_records(self.vol), [])
        self.assertTrue(newer.path.is_file())
        self.assertEqual(self.store.open(alternative).reference.revision_id, newer.reference.revision_id)

    def test_failed_remeasurement_keeps_existing_record_and_workbook(self):
        vol = self.vol
        saved = self.store.save(vol, lesion(vol), "L4/5", "首次测量")
        existing_manifest = saved.path.read_bytes()
        workbook = self.store.root / SUMMARY_FILENAME
        existing_workbook = workbook.read_bytes()
        with patch("spine_reader.measurements.write_segmentation", side_effect=OSError("模拟写入失败")):
            with self.assertRaisesRegex(OSError, "模拟写入失败"):
                self.store.save(vol, lesion(vol), "L4/5", "重测",
                                parent_revision_id=saved.reference.revision_id)
        self.assertEqual(saved.path.read_bytes(), existing_manifest)
        self.assertEqual(workbook.read_bytes(), existing_workbook)
        self.assertEqual([ref.revision_id for ref in self.store.list_records(vol)],
                         [saved.reference.revision_id])
        np.testing.assert_array_equal(self.store.open(vol).mask, lesion(vol))

    def test_unavailable_excel_keeps_latest_revision_for_summary_retry(self):
        vol = self.vol
        previous = self.store.save(vol, lesion(vol), "L4/5", "首次测量")
        with patch.object(self.store, "refresh_summary", side_effect=PermissionError("总表已打开")):
            saved = self.store.save(vol, lesion(vol), "L4/5", "重测",
                                    parent_revision_id=previous.reference.revision_id)
        self.assertEqual(saved.summary_error, "总表已打开")
        self.assertFalse(previous.path.parent.exists())
        self.assertTrue(saved.path.is_file())
        workbook = load_workbook(self.store.refresh_summary())
        self.addCleanup(workbook.close)
        sheet = workbook["测量记录"]
        columns = {cell.value: cell.column for cell in sheet[1]}
        self.assertEqual(sheet.max_row, 2)
        self.assertEqual(sheet.cell(2, columns["测量者"]).value, "重测")
        self.assertEqual([ref.revision_id for ref in self.store.list_records(vol)],
                         [saved.reference.revision_id])

    def test_exact_grid_handles_row_column_swap_and_layer_flip(self):
        vol = self.vol
        mask = lesion(vol)
        grid = vol.grid.affine
        transformed = Segmentation(
            mask[::-1].transpose(0, 2, 1),
            grid[:3, 3] + 2 * grid[:3, 2],
            np.column_stack((grid[:3, 1], grid[:3, 0], -grid[:3, 2])),
            {},
        )
        result = map_segmentation(transformed, vol.slices)
        self.assertTrue(np.array_equal(result.mask, mask))
        self.assertEqual(result.nrrd_k_by_dicom_k, (2, 1, 0))
        # Equal dimensions and volume cannot detect a subpixel coordinate mismatch.
        displaced = replace(transformed, origin=transformed.origin + 0.12 * grid[:3, 0])
        with self.assertRaisesRegex(ValueError, "角点坐标"):
            map_segmentation(displaced, vol.slices)

    def test_unknown_geometry_saves_a_source_bound_draft(self):
        vol = self.vol
        frames = (replace(vol.slices[0], pixel_j_mm=None), *vol.slices[1:])
        damaged_header = replace(vol, slices=frames, grid=None, grid_error="测试：缺像素间距")
        mask = lesion(damaged_header)
        saved = self.store.save(damaged_header, mask, "L5/S1", "测试者")
        self.assertEqual(saved.record["kind"], "draft")
        self.assertEqual(saved.record["status"], "pending")
        self.assertIsNone(saved.record["volume_mm3"])
        self.assertIsNone(saved.record["slices"][0]["area_mm2"])
        self.assertEqual(saved.reference.segmentation_path.name, "draft.nrrd")
        opened = self.store.open(damaged_header)
        self.assertTrue(np.array_equal(opened.mask, mask))
        with self.assertRaisesRegex(ValueError, "物理坐标"):
            self.store.open(vol)

    def test_zero_requires_explicit_confirmation_and_earlier_exam_sop(self):
        vol = replace(self.vol, meta={**self.vol.meta, "patient_id": "local-b"})
        ending = source("3", "20261001")
        empty = np.zeros_like(ending.array, dtype=bool)
        self.assertIsNone(measure_mask(ending, empty)["volume_mm3"])
        with self.assertRaisesRegex(ValueError, "空勾画"):
            self.store.save(ending, empty, "L4/5", "测试者")
        evidence = manual_evidence(vol)
        with self.assertRaisesRegex(ValueError, "人工确认较早"):
            self.store.save(ending, empty, "L4/5", "测试者", earlier_vol=vol,
                            zero_evidence={**evidence, "confirmed_earlier_herniation": False})
        with self.assertRaisesRegex(ValueError, "来源切片"):
            self.store.save(ending, empty, "L4/5", "测试者", earlier_vol=vol,
                            zero_evidence={**evidence, "earlier_sop_uid": "incorrect"})
        self.store.save(ending, empty, "L4/5", "测试者", earlier_vol=vol, zero_evidence=evidence)
        record = self.store.open(ending).record
        self.assertEqual(record["kind"], "zero")
        self.assertEqual(record["status"], "confirmed_zero")
        self.assertEqual(record["volume_mm3"], 0.0)
        self.assertEqual(record["zero_evidence"]["evidence_basis"], "visual_confirmation")
        self.assertEqual(record["zero_evidence"]["earlier_patient_id"], "local-b")

    def test_measured_zero_evidence_checks_level_and_occupied_sop(self):
        previous = self.store.save(self.vol, lesion(self.vol), "L4/5", "测试者")
        ending = source("3", "20261001")
        empty = np.zeros_like(ending.array, dtype=bool)
        evidence = {
            **manual_evidence(self.vol),
            "earlier_revision_id": previous.reference.revision_id,
            "earlier_volume_mm3": previous.record["volume_mm3"],
            "confirmed_earlier_herniation": False,
        }
        with self.assertRaisesRegex(ValueError, "非空勾画"):
            self.store.save(ending, empty, "L4/5", "测试者", earlier_vol=self.vol,
                            zero_evidence={**evidence, "earlier_sop_uid": self.vol.slices[1].sop_uid})
        with self.assertRaisesRegex(ValueError, "节段"):
            self.store.save(ending, empty, "L5/S1", "测试者", earlier_vol=self.vol,
                            zero_evidence=evidence)
        self.store.save(ending, empty, "L4/5", "测试者",
                        earlier_vol=self.vol, zero_evidence=evidence)
        opened = self.store.open(ending)
        self.assertEqual(opened.record["zero_evidence"]["evidence_basis"], "measured")
        self.assertEqual(opened.record["volume_mm3"], 0)

    def test_derived_sagittal_is_ineligible(self):
        vol = replace(self.vol, meta={**self.vol.meta, "original_slice_series": False})
        with self.assertRaisesRegex(ValueError, "原始矢状位"):
            self.store.save(vol, lesion(vol), "L4/5", "测试者")

    def test_corrupted_manifest_does_not_hide_other_measurements(self):
        vol = self.vol
        first = self.store.save(vol, lesion(vol), "L4/5", "测试者")
        second = self.store.save(vol, lesion(vol), "L5/S1", "测试者",
                                 parent_revision_id=first.reference.revision_id)
        second.path.write_text(json.dumps({"source": []}), encoding="utf-8")
        problems = []
        good, = self.store.list_records(vol, errors=problems)
        self.assertEqual(good.revision_id, first.reference.revision_id)
        self.assertEqual(len(problems), 1)
        self.assertTrue(np.array_equal(self.store.open(vol, good).mask, lesion(vol)))
        with self.assertRaises(ValueError):
            self.store.open(vol, second.reference)


if __name__ == "__main__":
    unittest.main()
