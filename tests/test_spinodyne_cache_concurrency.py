# -*- coding: utf-8 -*-
"""Concurrent synthetic AI-cache publication without server or patient data."""
from concurrent.futures import ThreadPoolExecutor
import csv
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from threading import Barrier, Event
from time import sleep
import unittest
from unittest.mock import patch

import numpy as np
import SimpleITK as sitk

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from spine_reader.geometry import SliceGeometry, regular_grid
from spine_reader.load import SeriesVolume, sitk_image
from spine_reader.spinodyne import AI_SUMMARY_FIELDS, SpinodyneCache, series_cache_key


def source(number):
    study, series = f"1.2.3.{number}", f"1.2.3.{number}.1"
    frames = tuple(
        SliceGeometry(
            study_uid=study, series_uid=series, frame_uid=f"{study}.2",
            sop_uid=f"{series}.{k + 1}", instance_number=k + 1,
            origin=(k * 2, 0, 0), direction_i=(0, 1, 0), direction_j=(0, 0, -1),
            pixel_i_mm=0.8, pixel_j_mm=1.3, rows=8, cols=6, thickness_mm=2,
        )
        for k in range(3)
    )
    return SeriesVolume(
        series_dir="", array=np.zeros((3, 8, 6), dtype=np.uint16), files=[],
        geometry={}, spacing=(0.8, 1.3, 2), slices=frames,
        grid=regular_grid(frames), plane="sagittal",
        meta={
            "study_uid": study, "series_uid": series, "patient_id": f"SYN-{number}",
            "study_date": "20250101", "modality": "MR",
            "series_description": "Sag T2", "original_slice_series": True,
        },
    )


class SpinodyneCacheConcurrencyTest(unittest.TestCase):
    def setUp(self):
        temporary = self.enterContext(TemporaryDirectory(prefix="spinodyne-concurrency-"))
        self.root = Path(temporary) / "Synthetic AI Cache"
        self.volumes = [source(number) for number in range(4)]
        mask = sitk.GetImageFromArray(np.ones(self.volumes[0].array.shape, dtype=np.uint8))
        mask.CopyInformation(sitk_image(self.volumes[0]))
        mask_file = Path(temporary) / "mask.nii.gz"
        sitk.WriteImage(mask, str(mask_file), True)
        self.mask_bytes = mask_file.read_bytes()
        self.enterContext(patch("urllib.request.OpenerDirector.open",
                                side_effect=AssertionError("No network permitted in cache tests")))

    def _store(self, number, *, ll=None):
        # Separate instances share one root, as concurrent worker jobs do.
        return SpinodyneCache(self.root).store(
            self.volumes[number], ldh_bytes=self.mask_bytes,
            report={"global_metrics": {"ll_deg": number if ll is None else ll}},
            source="synthetic_test",
        )

    def _summary(self):
        with (self.root / "ai_summary.csv").open(encoding="utf-8-sig", newline="") as stream:
            reader = csv.DictReader(stream)
            self.assertEqual(reader.fieldnames, AI_SUMMARY_FIELDS)
            return {row["series_hash"]: row for row in reader}

    def test_three_jobs_keep_every_complete_record(self):
        gate = Barrier(3)
        original_read = SpinodyneCache._read_ai_summary_csv

        def delayed_read(cache):
            rows = original_read(cache)
            sleep(0.02)  # Expose an unprotected read/modify/write overlap.
            return rows

        def finish(number):
            gate.wait(timeout=5)
            return self._store(number)

        with patch.object(SpinodyneCache, "_read_ai_summary_csv", delayed_read):
            with ThreadPoolExecutor(max_workers=3) as executor:
                futures = [executor.submit(finish, number) for number in range(3)]
                results = [future.result(timeout=10) for future in futures]
        rows = self._summary()
        self.assertEqual(len(rows), 3)
        for number, result in enumerate(results):
            key = series_cache_key(self.volumes[number])
            self.assertEqual(rows[key]["patient_id"], f"SYN-{number}")
            self.assertEqual(rows[key]["ll_deg"], str(number))
            self.assertTrue(result.ldh_path.is_file())
            self.assertIsNotNone(SpinodyneCache(self.root).get(self.volumes[number]))

    def test_delete_and_two_completed_jobs_keep_other_results(self):
        for number in range(3):
            self._store(number)
        gate = Barrier(3)

        def delete():
            gate.wait(timeout=5)
            return SpinodyneCache(self.root).delete(self.volumes[0])

        def finish(number):
            gate.wait(timeout=5)
            return self._store(number, ll=99 if number == 1 else number)

        with ThreadPoolExecutor(max_workers=3) as executor:
            futures = [executor.submit(delete), executor.submit(finish, 1), executor.submit(finish, 3)]
            results = [future.result(timeout=10) for future in futures]
        self.assertIs(results[0], True)
        rows = self._summary()
        self.assertEqual(set(rows), {series_cache_key(self.volumes[n]) for n in (1, 2, 3)})
        self.assertEqual(rows[series_cache_key(self.volumes[1])]["ll_deg"], "99")
        self.assertIsNone(SpinodyneCache(self.root).get(self.volumes[0]))

    def test_delete_waits_for_same_series_publication(self):
        entered, release, deleting = Event(), Event(), Event()
        original_write = SpinodyneCache._write_ai_summary_csv

        def delayed_write(cache, rows):
            if rows:
                entered.set()
                if not release.wait(timeout=5):
                    raise AssertionError("Cache publication did not resume")
            original_write(cache, rows)

        def delete():
            deleting.set()
            return SpinodyneCache(self.root).delete(self.volumes[0])

        with patch.object(SpinodyneCache, "_write_ai_summary_csv", delayed_write):
            with ThreadPoolExecutor(max_workers=2) as executor:
                stored = executor.submit(self._store, 0)
                try:
                    self.assertTrue(entered.wait(timeout=5))
                    removed = executor.submit(delete)
                    self.assertTrue(deleting.wait(timeout=5))
                    sleep(0.05)
                    self.assertFalse(removed.done())
                finally:
                    release.set()
                stored.result(timeout=10)
                self.assertTrue(removed.result(timeout=10))
        self.assertEqual(self._summary(), {})
        self.assertIsNone(SpinodyneCache(self.root).get(self.volumes[0]))

    def test_failed_atomic_replace_preserves_previous_summary_and_cache_on_delete(self):
        cached = self._store(0)
        summary = self.root / "ai_summary.csv"
        before = summary.read_bytes()
        with patch.object(Path, "replace", side_effect=PermissionError("Synthetic busy CSV")):
            with self.assertRaises(PermissionError):
                SpinodyneCache(self.root)._update_ai_summary_csv(
                    {"series_hash": "other", "patient_id": "SYN-other"}, {},
                )
            self.assertEqual(summary.read_bytes(), before)
            with self.assertRaises(PermissionError):
                SpinodyneCache(self.root).delete(self.volumes[0])
        self.assertEqual(summary.read_bytes(), before)
        self.assertTrue(cached.ldh_path.is_file())
        self.assertIsNotNone(SpinodyneCache(self.root).get(self.volumes[0]))
        self.assertFalse(list(self.root.glob(".ai-summary-*")))
        self.assertFalse(list(self.root.glob(".ai-delete-*")))

    def test_invalid_existing_csv_is_preserved(self):
        self.root.mkdir(parents=True)
        summary = self.root / "ai_summary.csv"
        summary.write_text("unexpected_header\nsynthetic_value\n", encoding="utf-8")
        before = summary.read_bytes()
        with self.assertRaisesRegex(ValueError, "缺少序列标识"):
            SpinodyneCache(self.root)._update_ai_summary_csv({"series_hash": "other"}, {})
        self.assertEqual(summary.read_bytes(), before)


if __name__ == "__main__":
    unittest.main(verbosity=2)
