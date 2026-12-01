# -*- coding: utf-8 -*-
"""MONAI Label 预标注回流的合成数据测试（零 PHI、零网络、零真实患者影像）。

覆盖三层：核心逻辑（spine_reader/monailabel_import.py）、命令行封装
（scripts/import_monailabel_labels.py）与图形界面对话框
（app/monailabel_import_dialog.py）。
"""
from __future__ import annotations

import csv
import importlib.util
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import SimpleITK as sitk

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from PySide6.QtWidgets import QApplication  # noqa: E402

import test_gui_offscreen as base  # noqa: E402

from spine_reader import monailabel_import as core  # noqa: E402
from spine_reader.geometry import SliceGeometry, regular_grid  # noqa: E402
from spine_reader.load import SeriesVolume, load_series, sitk_image  # noqa: E402
from spine_reader.spinodyne import (  # noqa: E402
    SpinodyneCache, parse_stagea_decisions, series_cache_key,
)


def _load_cli():
    path = ROOT / "scripts" / "import_monailabel_labels.py"
    spec = importlib.util.spec_from_file_location("import_monailabel_labels", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


cli = _load_cli()


def _synthetic_sagittal_volume() -> SeriesVolume:
    study, series = "1.2.826.0.1.777001", "1.2.826.0.1.777001.2"
    frames = tuple(
        SliceGeometry(
            study_uid=study, series_uid=series, frame_uid=f"{study}.3",
            sop_uid=f"{series}.{k + 1}", instance_number=k + 1,
            origin=(k * 4.0, 0.0, 0.0),
            direction_i=(0.0, 1.0, 0.0), direction_j=(0.0, 0.0, -1.0),
            pixel_i_mm=1.0, pixel_j_mm=1.0, rows=32, cols=32, thickness_mm=3.5,
        )
        for k in range(5)
    )
    return SeriesVolume(
        series_dir="", array=np.full((5, 32, 32), 120, dtype=np.uint16), files=[],
        geometry={"slice_thickness_t_mm": 3.5, "t_plus_g_mm": 4.0},
        spacing=(1.0, 1.0, 4.0), slices=frames, grid=regular_grid(frames),
        plane="sagittal",
        meta={
            "study_uid": study, "series_uid": series, "patient_id": "SYN-MLB-001",
            "study_date": "20261201", "modality": "MR",
            "series_description": "Sag T2", "original_slice_series": True,
        },
    )


def _write_label(vol: SeriesVolume, dst: Path, *, value: int = 1, filled: bool = True) -> None:
    arr = np.zeros(vol.array.shape, dtype=np.uint8)
    if filled:
        arr[1:4, 12:20, 12:20] = value
    img = sitk.GetImageFromArray(arr)
    img.CopyInformation(sitk_image(vol))
    sitk.WriteImage(img, str(dst), True)


class KeyAlgorithmTest(unittest.TestCase):
    def test_key_matches_spinodyne_cache_key(self):
        """键算法必须与 Spinodyne 缓存、nnU-Net 训练集状态三方一致。"""
        vol = _synthetic_sagittal_volume()
        self.assertEqual(
            core.series_key_from_uids(vol.meta["study_uid"], vol.meta["series_uid"]),
            series_cache_key(vol),
        )

    def test_missing_uid_rejected(self):
        with self.assertRaises(ValueError):
            core.series_key_from_uids("", "1.2.3")


class MaskPreparationTest(unittest.TestCase):
    def test_binarize_preserves_geometry(self):
        vol = _synthetic_sagittal_volume()
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "label.nii.gz"
            _write_label(vol, src, value=3)
            data, voxels = core.prepare_mask_bytes(src, label_value=0, workdir=Path(tmp))
            self.assertEqual(voxels, 3 * 8 * 8)
            out = Path(tmp) / "roundtrip.nii.gz"
            out.write_bytes(data)
            img, ref = sitk.ReadImage(str(out)), sitk_image(vol)
            self.assertEqual(img.GetSize(), ref.GetSize())
            self.assertEqual(img.GetSpacing(), ref.GetSpacing())
            self.assertEqual(img.GetOrigin(), ref.GetOrigin())
            self.assertEqual(sorted(np.unique(sitk.GetArrayFromImage(img))), [0, 1])

    def test_label_value_selects_single_class(self):
        vol = _synthetic_sagittal_volume()
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "label.nii.gz"
            _write_label(vol, src, value=2)
            self.assertEqual(core.count_foreground(src, label_value=2), 3 * 8 * 8)
            self.assertEqual(core.count_foreground(src, label_value=7), 0)


class ResolveSeriesTest(unittest.TestCase):
    def setUp(self):
        self.key = "a" * 32
        self.index = {self.key: r"X:\exam\series"}

    def test_case_hash_filename(self):
        key, series_dir, how = core.resolve_series(
            Path(f"case_{self.key[:10]}.nii.gz"),
            index=self.index, case_id_map={}, manifest={},
        )
        self.assertEqual((key, series_dir, how), (self.key, r"X:\exam\series", "filename:case_hash"))

    def test_ambiguous_hash_rejected(self):
        index = {"ab0000" + "a" * 26: "d1", "ab0000" + "b" * 26: "d2"}
        with self.assertRaisesRegex(LookupError, "匹配到 2 个序列"):
            core.resolve_series(Path("case_ab0000.nii.gz"), index=index, case_id_map={}, manifest={})

    def test_nnunet_case_id_via_state(self):
        key, _, how = core.resolve_series(
            Path("LDH_0007.nii.gz"),
            index=self.index, case_id_map={"LDH_0007": self.key}, manifest={},
        )
        self.assertEqual((key, how), (self.key, "state:nnunet_case_id"))

    def test_nnunet_case_id_without_state(self):
        with self.assertRaisesRegex(LookupError, "训练集状态文件"):
            core.resolve_series(Path("LDH_0007.nii.gz"), index=self.index, case_id_map={}, manifest={})

    def test_manifest_uid_wins(self):
        vol = _synthetic_sagittal_volume()
        key = series_cache_key(vol)
        manifest = {"whatever.nii.gz": {
            "label_file": "whatever.nii.gz",
            "study_uid": vol.meta["study_uid"], "series_uid": vol.meta["series_uid"],
        }}
        resolved, series_dir, how = core.resolve_series(
            Path("whatever.nii.gz"),
            index={key: r"X:\real\series"}, case_id_map={}, manifest=manifest,
        )
        self.assertEqual((resolved, series_dir, how), (key, r"X:\real\series", "manifest:uid"))

    def test_unresolvable_name(self):
        with self.assertRaisesRegex(LookupError, "对照表未覆盖"):
            core.resolve_series(Path("random.nii.gz"), index=self.index, case_id_map={}, manifest={})


class StageaTest(unittest.TestCase):
    def test_synthesized_stagea_is_parseable(self):
        decisions = parse_stagea_decisions(core.build_stagea("L4/5"))
        self.assertEqual(len(decisions), 1)
        self.assertEqual(decisions[0]["level"], "L4/5")
        self.assertTrue(decisions[0]["positive"])

    def test_blank_level_yields_empty(self):
        self.assertEqual(core.build_stagea(""), {})


class LoaderTest(unittest.TestCase):
    def test_state_and_manifest_round_trip(self):
        with tempfile.TemporaryDirectory() as tmp:
            state = Path(tmp) / "state.json"
            state.write_text(json.dumps({
                "version": 1, "case_id_by_series": {"deadbeef" * 4: "LDH_0001"}, "cases": {},
            }), encoding="utf-8")
            self.assertEqual(core.load_case_id_map(state), {"LDH_0001": "deadbeef" * 4})

            manifest = Path(tmp) / "m.csv"
            with manifest.open("w", encoding="utf-8", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=["label_file", "series_dir", "level"])
                writer.writeheader()
                writer.writerow({"label_file": "a.nii.gz", "series_dir": r"X:\s", "level": "L5/S1"})
            self.assertEqual(core.load_manifest(manifest)["a.nii.gz"]["level"], "L5/S1")

    def test_bad_state_file_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            state = Path(tmp) / "state.json"
            state.write_text(json.dumps({"version": 1}), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "case_id_by_series"):
                core.load_case_id_map(state)


class PlanTest(unittest.TestCase):
    def setUp(self):
        self.vol = _synthetic_sagittal_volume()
        self.key = series_cache_key(self.vol)

    def _plan(self, tmp: Path, *, filled=True, force=False, level="L4/5"):
        labels = tmp / "labels"
        labels.mkdir(exist_ok=True)
        _write_label(self.vol, labels / f"case_{self.key[:10]}.nii.gz", filled=filled)
        return core.plan_import(
            core.list_label_files(labels),
            index={self.key: r"X:\fake\series"},
            cache=SpinodyneCache(str(tmp / "cache")),
            default_level=level, force=force,
        )

    def test_ready_item(self):
        with tempfile.TemporaryDirectory() as tmp:
            items = self._plan(Path(tmp))
            self.assertEqual([i.status for i in items], ["ready"])
            self.assertEqual(items[0].level, "L4/5")
            self.assertEqual(items[0].how, "filename:case_hash")

    def test_empty_label_flagged(self):
        with tempfile.TemporaryDirectory() as tmp:
            items = self._plan(Path(tmp), filled=False)
            self.assertEqual(items[0].status, "empty")

    def test_unresolved_reported_not_raised(self):
        with tempfile.TemporaryDirectory() as tmp:
            labels = Path(tmp) / "labels"
            labels.mkdir()
            _write_label(self.vol, labels / "mystery.nii.gz")
            items = core.plan_import(
                core.list_label_files(labels), index={}, cache=SpinodyneCache(str(Path(tmp) / "c")),
            )
            self.assertEqual(items[0].status, "unresolved")
            self.assertIn("对照表未覆盖", items[0].note)


class RealDicomEndToEndTest(unittest.TestCase):
    """用真正落盘的合成 DICOM 跑通索引 → 解析 → 导入 → 阅片器读回。"""

    def test_full_pipeline_against_synthetic_dicom(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            exam = base._make_exam(root, "20260101", False, patient_id="MLB-E2E")
            catalog_data = base.load_catalog_module().build_catalog(str(root))

            index = core.build_series_index(str(root), catalog_data=catalog_data)
            self.assertTrue(index, "合成 DICOM 应至少索引到一个矢状序列")

            vol = load_series(exam["sagittal"]["series_dir"], with_pixels=True)
            key = series_cache_key(vol)
            self.assertIn(key, index, "索引里应能找到矢状 T2 序列的键")

            labels = root / "labels"
            labels.mkdir()
            arr = np.zeros(vol.array.shape, dtype=np.uint8)
            arr[1:3, 10:16, 10:16] = 1
            img = sitk.GetImageFromArray(arr)
            img.CopyInformation(sitk_image(vol))
            sitk.WriteImage(img, str(labels / f"case_{key[:10]}.nii.gz"), True)

            cache = SpinodyneCache(str(root / "cache"))
            items = core.plan_import(
                core.list_label_files(labels), index=index, cache=cache, default_level="L4/5",
            )
            self.assertEqual([i.status for i in items], ["ready"])

            summary = core.execute_import(items, cache=cache)
            self.assertEqual(summary.imported, 1, items[0].note)

            cached = cache.get(vol)
            self.assertIsNotNone(cached)
            self.assertEqual(cached.primary_level, "L4/5")
            self.assertGreater(cached.meta["ai_total_volume_mm3"], 0)
            self.assertTrue(cached.load_overlay(vol)["ldh_mask"].any())

    def test_source_dicom_untouched(self):
        """安全红线：回流全程不得写入 DICOM 源目录。"""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            exam = base._make_exam(root, "20260202", False, patient_id="MLB-RO")
            series_dir = Path(exam["sagittal"]["series_dir"])
            before = {p.name: p.stat().st_mtime_ns for p in series_dir.rglob("*") if p.is_file()}

            catalog_data = base.load_catalog_module().build_catalog(str(root))
            index = core.build_series_index(str(root), catalog_data=catalog_data)
            vol = load_series(exam["sagittal"]["series_dir"], with_pixels=True)
            key = series_cache_key(vol)
            labels = root / "labels"
            labels.mkdir()
            _write_label(vol, labels / f"case_{key[:10]}.nii.gz")

            cache = SpinodyneCache(str(root / "cache"))
            items = core.plan_import(core.list_label_files(labels), index=index, cache=cache)
            core.execute_import(items, cache=cache)

            after = {p.name: p.stat().st_mtime_ns for p in series_dir.rglob("*") if p.is_file()}
            self.assertEqual(before, after, "源 DICOM 目录的文件不得被新增或改动")


class CliTest(unittest.TestCase):
    def _run(self, tmp: Path, extra, vol):
        labels = tmp / "labels"
        labels.mkdir(exist_ok=True)
        key = series_cache_key(vol)
        _write_label(vol, labels / f"case_{key[:10]}.nii.gz")
        argv = ["--labels-dir", str(labels), "--cache-root", str(tmp / "cache")] + extra
        with patch.object(cli, "build_series_index", return_value={key: r"X:\fake"}), \
             patch.object(core, "load_series", return_value=vol):
            code = cli.main(argv)
        return code, SpinodyneCache(str(tmp / "cache"))

    def test_import_and_idempotency(self):
        vol = _synthetic_sagittal_volume()
        with tempfile.TemporaryDirectory() as tmp:
            code, cache = self._run(Path(tmp), ["--level", "L4/5"], vol)
            self.assertEqual(code, 0)
            self.assertEqual(cache.get(vol).primary_level, "L4/5")
            self._run(Path(tmp), ["--level", "L5/S1"], vol)
            self.assertEqual(cache.get(vol).primary_level, "L4/5", "默认不得覆盖已有缓存")
            self._run(Path(tmp), ["--level", "L5/S1", "--force"], vol)
            self.assertEqual(cache.get(vol).primary_level, "L5/S1")

    def test_dry_run_writes_nothing(self):
        vol = _synthetic_sagittal_volume()
        with tempfile.TemporaryDirectory() as tmp:
            code, cache = self._run(Path(tmp), ["--dry-run"], vol)
            self.assertEqual(code, 0)
            self.assertIsNone(cache.get(vol))

    def test_missing_folder_returns_error_code(self):
        self.assertEqual(cli.main(["--labels-dir", str(ROOT / "不存在的目录")]), 2)


class DialogTest(unittest.TestCase):
    """界面层：医生只需选文件夹、看表格、点导入，不碰命令行。"""

    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def _dialog(self, tmp: Path):
        from app.monailabel_import_dialog import MonaiLabelImportDialog
        return MonaiLabelImportDialog(str(tmp), cache_root=str(tmp / "cache"))

    def test_table_renders_plan_and_enables_import(self):
        vol = _synthetic_sagittal_volume()
        key = series_cache_key(vol)
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            labels = tmp_path / "labels"
            labels.mkdir()
            _write_label(vol, labels / f"case_{key[:10]}.nii.gz")
            _write_label(vol, labels / "mystery.nii.gz")
            items = core.plan_import(
                core.list_label_files(labels),
                index={key: r"X:\fake"}, cache=SpinodyneCache(str(tmp_path / "cache")),
            )
            dialog = self._dialog(tmp_path)
            try:
                dialog._on_scan_done(items, 1)
                self.assertEqual(dialog.table.topLevelItemCount(), 2)
                self.assertEqual(dialog._ready_count(), 1)
                self.assertTrue(dialog.import_btn.isEnabled())
                texts = {dialog.table.topLevelItem(i).text(2) for i in range(2)}
                self.assertEqual(texts, {"可导入", "匹配不到序列"})
            finally:
                dialog.deleteLater()

    def test_import_button_disabled_when_nothing_ready(self):
        with tempfile.TemporaryDirectory() as tmp:
            dialog = self._dialog(Path(tmp))
            try:
                dialog._on_scan_done([], 0)
                self.assertFalse(dialog.import_btn.isEnabled())
            finally:
                dialog.deleteLater()

    def test_level_choice_maps_to_blank_by_default(self):
        with tempfile.TemporaryDirectory() as tmp:
            dialog = self._dialog(Path(tmp))
            try:
                self.assertEqual(dialog._selected_level(), "")
                dialog.level_box.setCurrentText("L5/S1")
                self.assertEqual(dialog._selected_level(), "L5/S1")
            finally:
                dialog.deleteLater()

    def test_summary_reported_after_import(self):
        vol = _synthetic_sagittal_volume()
        key = series_cache_key(vol)
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            labels = tmp_path / "labels"
            labels.mkdir()
            _write_label(vol, labels / f"case_{key[:10]}.nii.gz")
            cache = SpinodyneCache(str(tmp_path / "cache"))
            items = core.plan_import(
                core.list_label_files(labels), index={key: r"X:\fake"},
                cache=cache, default_level="L4/5",
            )
            with patch.object(core, "load_series", return_value=vol):
                summary = core.execute_import(items, cache=cache)
            dialog = self._dialog(tmp_path)
            try:
                dialog._on_import_done(summary)
                self.assertEqual(dialog.imported_count, 1)
                self.assertIn("成功 1", dialog.status_label.text())
                self.assertFalse(dialog.import_btn.isEnabled())
            finally:
                dialog.deleteLater()


class MainWindowButtonTest(unittest.TestCase):
    """工具栏按钮必须存在并能唤起对话框（师弟们的唯一入口）。"""

    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def test_button_present_and_opens_dialog(self):
        from app.main_window import MainWindow

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            base._make_exam(root, "20260303", False, patient_id="MLB-BTN")
            with patch.dict("os.environ", {"LOCALAPPDATA": str(root / "settings")}):
                window = MainWindow(data_root=str(root), autoload_catalog=False)
            try:
                self.assertEqual(window.import_ai_btn.text(), "导入 AI 预标注…")
                self.assertTrue(window.import_ai_btn.isEnabled())
                opened = {}

                class FakeDialog:
                    imported_count = 2

                    def __init__(self, data_root, *, catalog_data=None, parent=None):
                        opened["root"] = data_root

                    def exec(self):
                        return 1

                with patch("app.monailabel_import_dialog.MonaiLabelImportDialog", FakeDialog):
                    window._begin_monailabel_import()
                self.assertEqual(Path(opened["root"]).resolve(), root.resolve())
            finally:
                window.close()
                window.deleteLater()


if __name__ == "__main__":
    unittest.main(verbosity=2)
