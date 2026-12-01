# -*- coding: utf-8 -*-
"""MONAI Label 预标注回流脚本的合成数据测试（零 PHI、零网络、零真实 DICOM 依赖）。"""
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

from spine_reader.geometry import SliceGeometry, regular_grid  # noqa: E402
from spine_reader.load import SeriesVolume, sitk_image  # noqa: E402
from spine_reader.spinodyne import (  # noqa: E402
    SpinodyneCache, parse_stagea_decisions, series_cache_key,
)


def _load_script():
    path = ROOT / "scripts" / "import_monailabel_labels.py"
    spec = importlib.util.spec_from_file_location("import_monailabel_labels", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


mlb = _load_script()


def _synthetic_sagittal_volume() -> SeriesVolume:
    study, series = "1.2.826.0.1.777001", "1.2.826.0.1.777001.2"
    frames = tuple(
        SliceGeometry(
            study_uid=study,
            series_uid=series,
            frame_uid=f"{study}.3",
            sop_uid=f"{series}.{k + 1}",
            instance_number=k + 1,
            origin=(k * 4.0, 0.0, 0.0),
            direction_i=(0.0, 1.0, 0.0),
            direction_j=(0.0, 0.0, -1.0),
            pixel_i_mm=1.0,
            pixel_j_mm=1.0,
            rows=32,
            cols=32,
            thickness_mm=3.5,
        )
        for k in range(5)
    )
    return SeriesVolume(
        series_dir="",
        array=np.full((5, 32, 32), 120, dtype=np.uint16),
        files=[],
        geometry={"slice_thickness_t_mm": 3.5, "t_plus_g_mm": 4.0},
        spacing=(1.0, 1.0, 4.0),
        slices=frames,
        grid=regular_grid(frames),
        plane="sagittal",
        meta={
            "study_uid": study,
            "series_uid": series,
            "patient_id": "SYN-MLB-001",
            "study_date": "20261201",
            "modality": "MR",
            "series_description": "Sag T2",
            "original_slice_series": True,
        },
    )


def _write_label(vol: SeriesVolume, dst: Path, *, value: int = 1, voxels: bool = True) -> None:
    arr = np.zeros(vol.array.shape, dtype=np.uint8)
    if voxels:
        arr[1:4, 12:20, 12:20] = value
    img = sitk.GetImageFromArray(arr)
    img.CopyInformation(sitk_image(vol))
    sitk.WriteImage(img, str(dst), True)


class KeyAlgorithmTest(unittest.TestCase):
    def test_key_matches_spinodyne_cache_key(self):
        """回流脚本的键算法必须与 Spinodyne 缓存、nnU-Net 训练集状态完全一致。"""
        vol = _synthetic_sagittal_volume()
        self.assertEqual(
            mlb.series_key_from_uids(vol.meta["study_uid"], vol.meta["series_uid"]),
            series_cache_key(vol),
        )

    def test_missing_uid_rejected(self):
        with self.assertRaises(ValueError):
            mlb.series_key_from_uids("", "1.2.3")


class MaskPreparationTest(unittest.TestCase):
    def test_binarize_preserves_geometry(self):
        vol = _synthetic_sagittal_volume()
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "label.nii.gz"
            _write_label(vol, src, value=3)
            data, voxels = mlb.prepare_mask_bytes(src, label_value=0, workdir=Path(tmp))
            self.assertEqual(voxels, 3 * 8 * 8)
            out = Path(tmp) / "roundtrip.nii.gz"
            out.write_bytes(data)
            img = sitk.ReadImage(str(out))
            ref = sitk_image(vol)
            self.assertEqual(img.GetSize(), ref.GetSize())
            self.assertEqual(img.GetSpacing(), ref.GetSpacing())
            self.assertEqual(img.GetOrigin(), ref.GetOrigin())
            self.assertEqual(sorted(np.unique(sitk.GetArrayFromImage(img))), [0, 1])

    def test_label_value_selects_single_class(self):
        vol = _synthetic_sagittal_volume()
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "label.nii.gz"
            _write_label(vol, src, value=2)
            _, hit = mlb.prepare_mask_bytes(src, label_value=2, workdir=Path(tmp))
            _, miss = mlb.prepare_mask_bytes(src, label_value=7, workdir=Path(tmp))
            self.assertEqual(hit, 3 * 8 * 8)
            self.assertEqual(miss, 0)


class ResolveSeriesTest(unittest.TestCase):
    def setUp(self):
        self.key = "a" * 32
        self.index = {self.key: r"X:\exam\series"}

    def test_case_hash_filename(self):
        key, series_dir, how = mlb.resolve_series(
            Path(f"case_{self.key[:10]}.nii.gz"),
            index=self.index, case_id_map={}, manifest={},
        )
        self.assertEqual((key, series_dir), (self.key, r"X:\exam\series"))
        self.assertEqual(how, "filename:case_hash")

    def test_ambiguous_hash_rejected(self):
        index = {"ab0000" + "a" * 26: "d1", "ab0000" + "b" * 26: "d2"}
        with self.assertRaisesRegex(LookupError, "匹配到 2 个序列"):
            mlb.resolve_series(Path("case_ab0000.nii.gz"), index=index, case_id_map={}, manifest={})

    def test_nnunet_case_id_via_state(self):
        key, series_dir, how = mlb.resolve_series(
            Path("LDH_0007.nii.gz"),
            index=self.index, case_id_map={"LDH_0007": self.key}, manifest={},
        )
        self.assertEqual((key, series_dir, how), (self.key, r"X:\exam\series", "state:nnunet_case_id"))

    def test_nnunet_case_id_without_state(self):
        with self.assertRaisesRegex(LookupError, "dataset-state"):
            mlb.resolve_series(Path("LDH_0007.nii.gz"), index=self.index, case_id_map={}, manifest={})

    def test_manifest_uid_wins(self):
        vol = _synthetic_sagittal_volume()
        key = series_cache_key(vol)
        manifest = {"whatever.nii.gz": {
            "label_file": "whatever.nii.gz",
            "study_uid": vol.meta["study_uid"],
            "series_uid": vol.meta["series_uid"],
        }}
        resolved, series_dir, how = mlb.resolve_series(
            Path("whatever.nii.gz"),
            index={key: r"X:\real\series"}, case_id_map={}, manifest=manifest,
        )
        self.assertEqual((resolved, series_dir, how), (key, r"X:\real\series", "manifest:uid"))

    def test_unresolvable_name(self):
        with self.assertRaisesRegex(LookupError, "manifest 未覆盖"):
            mlb.resolve_series(Path("random_name.nii.gz"), index=self.index, case_id_map={}, manifest={})


class StageaTest(unittest.TestCase):
    def test_synthesized_stagea_is_parseable(self):
        decisions = parse_stagea_decisions(mlb.build_stagea("L4/5"))
        self.assertEqual(len(decisions), 1)
        self.assertEqual(decisions[0]["level"], "L4/5")
        self.assertTrue(decisions[0]["positive"])

    def test_blank_level_yields_empty(self):
        self.assertEqual(mlb.build_stagea(""), {})


class LoaderTest(unittest.TestCase):
    def test_state_and_manifest_round_trip(self):
        with tempfile.TemporaryDirectory() as tmp:
            state = Path(tmp) / "state.json"
            state.write_text(json.dumps({
                "version": 1,
                "case_id_by_series": {"deadbeef" * 4: "LDH_0001"},
                "cases": {},
            }), encoding="utf-8")
            self.assertEqual(mlb.load_case_id_map(state), {"LDH_0001": "deadbeef" * 4})

            manifest = Path(tmp) / "m.csv"
            with manifest.open("w", encoding="utf-8", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=["label_file", "series_dir", "level"])
                writer.writeheader()
                writer.writerow({"label_file": "a.nii.gz", "series_dir": r"X:\s", "level": "L5/S1"})
            self.assertEqual(mlb.load_manifest(manifest)["a.nii.gz"]["level"], "L5/S1")

    def test_bad_state_file_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            state = Path(tmp) / "state.json"
            state.write_text(json.dumps({"version": 1}), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "case_id_by_series"):
                mlb.load_case_id_map(state)


class EndToEndTest(unittest.TestCase):
    """跑通整条 CLI：解析文件名 → 对齐几何 → 写入独立 AI 缓存 → 阅片器可读回。"""

    def _run(self, tmp: Path, extra: list[str], vol: SeriesVolume):
        labels = tmp / "labels"
        labels.mkdir(exist_ok=True)
        cache_root = tmp / "cache"
        key = series_cache_key(vol)
        _write_label(vol, labels / f"case_{key[:10]}.nii.gz")
        argv = ["--labels-dir", str(labels), "--cache-root", str(cache_root)] + extra
        with patch.object(mlb, "build_series_index", return_value={key: r"X:\fake\series"}), \
             patch.object(mlb, "load_series", return_value=vol):
            code = mlb.main(argv)
        return code, SpinodyneCache(str(cache_root))

    def test_import_then_readable_by_viewer(self):
        vol = _synthetic_sagittal_volume()
        with tempfile.TemporaryDirectory() as tmp:
            code, cache = self._run(Path(tmp), ["--level", "L4/5"], vol)
            self.assertEqual(code, 0)
            cached = cache.get(vol)
            self.assertIsNotNone(cached)
            self.assertEqual(cached.meta["source"].split(":")[0], "monailabel")
            self.assertGreater(cached.meta["ai_total_volume_mm3"], 0)
            self.assertEqual(cached.primary_level, "L4/5")
            overlay = cached.load_overlay(vol)
            self.assertTrue(overlay["ldh_mask"].any())
            self.assertTrue(overlay["grid_exact"])

    def test_dry_run_writes_nothing(self):
        vol = _synthetic_sagittal_volume()
        with tempfile.TemporaryDirectory() as tmp:
            code, cache = self._run(Path(tmp), ["--dry-run"], vol)
            self.assertEqual(code, 0)
            self.assertIsNone(cache.get(vol))

    def test_existing_cache_skipped_without_force(self):
        vol = _synthetic_sagittal_volume()
        with tempfile.TemporaryDirectory() as tmp:
            self._run(Path(tmp), ["--level", "L4/5"], vol)
            _, cache = self._run(Path(tmp), ["--level", "L5/S1"], vol)
            self.assertEqual(cache.get(vol).primary_level, "L4/5")

    def test_force_overwrites(self):
        vol = _synthetic_sagittal_volume()
        with tempfile.TemporaryDirectory() as tmp:
            self._run(Path(tmp), ["--level", "L4/5"], vol)
            _, cache = self._run(Path(tmp), ["--level", "L5/S1", "--force"], vol)
            self.assertEqual(cache.get(vol).primary_level, "L5/S1")

    def test_empty_label_skipped(self):
        vol = _synthetic_sagittal_volume()
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            labels = tmp_path / "labels"
            labels.mkdir()
            cache_root = tmp_path / "cache"
            key = series_cache_key(vol)
            _write_label(vol, labels / f"case_{key[:10]}.nii.gz", voxels=False)
            with patch.object(mlb, "build_series_index", return_value={key: r"X:\fake"}), \
                 patch.object(mlb, "load_series", return_value=vol):
                code = mlb.main(["--labels-dir", str(labels), "--cache-root", str(cache_root)])
            self.assertEqual(code, 0)
            self.assertIsNone(SpinodyneCache(str(cache_root)).get(vol))

    def test_unresolvable_label_reports_failure(self):
        vol = _synthetic_sagittal_volume()
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            labels = tmp_path / "labels"
            labels.mkdir()
            _write_label(vol, labels / "mystery.nii.gz")
            with patch.object(mlb, "build_series_index", return_value={}), \
                 patch.object(mlb, "load_series", return_value=vol):
                code = mlb.main(["--labels-dir", str(labels), "--cache-root", str(tmp_path / "c")])
            self.assertEqual(code, 1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
