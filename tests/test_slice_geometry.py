# -*- coding: utf-8 -*-
"""像素方向、带符号 K、斜层定位和非规则三维导出的回归测试。"""
import json
import math
from dataclasses import replace
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
from pydicom import dcmread
from pydicom.dataset import FileDataset, FileMetaDataset
from pydicom.uid import ExplicitVRLittleEndian, MRImageStorage, generate_uid
import SimpleITK as sitk

from spine_reader.export import export_series
from spine_reader.geometry import (GeometryError, SliceGeometry, covering_slice,
                                   reference_line, regular_grid)
from spine_reader.load import load_series, read_nrrd_ascii_safe


def make_series(directory, positions, directions):
    directory.mkdir()
    study_uid, series_uid, frame_uid = (generate_uid() for _ in range(3))
    expected = []
    for k, (origin, orientation) in enumerate(zip(positions, directions)):
        path = directory / f"{len(positions) - k:03d}.dcm"
        file_meta = FileMetaDataset()
        file_meta.TransferSyntaxUID = ExplicitVRLittleEndian
        file_meta.MediaStorageSOPClassUID = MRImageStorage
        file_meta.MediaStorageSOPInstanceUID = generate_uid()
        dataset = FileDataset(path, {}, file_meta=file_meta, preamble=b"\x00" * 128)
        dataset.SOPClassUID = file_meta.MediaStorageSOPClassUID
        dataset.SOPInstanceUID = file_meta.MediaStorageSOPInstanceUID
        dataset.Modality = "MR"
        dataset.ImageType = ["ORIGINAL", "PRIMARY"]
        dataset.StudyInstanceUID = study_uid
        dataset.SeriesInstanceUID = series_uid
        dataset.FrameOfReferenceUID = frame_uid
        dataset.InstanceNumber = k + 1
        dataset.PatientID = "phantom"
        dataset.IssuerOfPatientID = "test"
        dataset.Rows, dataset.Columns = 5, 9
        dataset.PixelSpacing = [1.25, 0.7]
        dataset.SliceThickness = 3
        dataset.SpacingBetweenSlices = 5  # 实际 IPP 层中心距为 4 mm
        dataset.ImagePositionPatient = list(origin)
        dataset.ImageOrientationPatient = list(orientation)
        dataset.SamplesPerPixel = 1
        dataset.PhotometricInterpretation = "MONOCHROME2"
        dataset.BitsAllocated, dataset.BitsStored, dataset.HighBit = 16, 16, 15
        dataset.PixelRepresentation = 0
        pixels = (np.arange(45, dtype="<u2").reshape(5, 9) + 100 * k)
        dataset.PixelData = pixels.tobytes()
        dataset.save_as(path, enforce_file_format=True)
        expected.append(pixels)
    return np.stack(expected)


class SliceGeometryTests(unittest.TestCase):
    def test_export_roundtrip_preserves_pixels_and_all_physical_corners(self):
        orientation = (0, 1, 0, 0, 0, 1)
        with tempfile.TemporaryDirectory() as temporary:
            for sign in (-1, 1):
                with self.subTest(sign=sign):
                    root = Path(temporary)
                    positions = [(50 + 4 * k * sign, 30, -12) for k in range(3)]
                    input_dir = root / f"dicom_{sign}"
                    expected = make_series(input_dir, positions, [orientation] * 3)
                    volume = load_series(input_dir)
                    self.assertTrue(volume.meta["original_slice_series"])
                    self.assertEqual(volume.meta["patient_id_issuer"], "test")
                    self.assertEqual(volume.grid.step_mm, 4)
                    with self.assertRaisesRegex(GeometryError, "SOPInstanceUID"):
                        regular_grid((volume.slices[0], replace(volume.slices[1],
                                                                 sop_uid=volume.slices[0].sop_uid)))
                    written = export_series(volume, "sagittal", root / f"导出_{sign}",
                                            formats=("nrrd", "npy", "json"))
                    image = read_nrrd_ascii_safe(written["nrrd"])
                    np.testing.assert_array_equal(sitk.GetArrayFromImage(image), expected)
                    np.testing.assert_array_equal(np.load(written["npy"]), expected)
                    sidecar = json.loads(Path(written["json"]).read_text(encoding="utf-8"))
                    affine = np.asarray(sidecar["affine_IJK_to_LPS"])
                    for k, frame in enumerate(volume.slices):
                        self.assertEqual(sidecar["slices"][k]["sop_uid"], frame.sop_uid)
                        for i, j in ((0, 0), (8, 0), (0, 4), (8, 4), (3, 2)):
                            landmark = (50 + 4 * k * sign, 30 + 0.7 * i, -12 + 1.25 * j)
                            np.testing.assert_allclose(frame.pixel_to_lps(i, j), landmark)
                            np.testing.assert_allclose(affine @ (i, j, k, 1), (*landmark, 1))
                            np.testing.assert_allclose(image.TransformIndexToPhysicalPoint((i, j, k)),
                                                       landmark)

    def test_mixed_oblique_export_keeps_ordered_npy_and_each_slice_header(self):
        orientation = (1, 0, 0, 0, 1, 0)
        oblique = (1, 0, 0, 0, 0.8, 0.6)
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            origins = [(0, 0, 0), (0, 0, 4), (0, 0, 8)]
            expected = make_series(root / "dicom", origins, [orientation, oblique, orientation])
            volume = load_series(root / "dicom")
            self.assertTrue(volume.multi_orientation)
            self.assertIsNone(volume.grid)
            with self.assertRaises(GeometryError):
                export_series(volume, "axial", root / "nrrd_only", formats=("nrrd",))
            self.assertFalse((root / "nrrd_only").exists())
            written = export_series(volume, "axial", root / "fallback", formats=("nrrd", "npy"))
            self.assertIn("nrrd_skipped", written)
            self.assertFalse((root / "fallback" / "axial_volume.nrrd").exists())
            np.testing.assert_array_equal(np.load(written["npy"]), expected)
            sidecar = json.loads(Path(written["json"]).read_text(encoding="utf-8"))
            self.assertIsNone(sidecar["affine_IJK_to_LPS"])
            self.assertEqual(sidecar["physical_coordinate_system"], "DICOM_LPS")
            self.assertEqual(sidecar["slices"][1]["origin"], list(origins[1]))
            self.assertEqual(sidecar["slices"][1]["direction_j"], list(oblique[3:]))

    def test_bad_geometry_does_not_prevent_image_loading(self):
        orientation = (0, 1, 0, 0, 0, 1)
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary) / "dicom"
            expected = make_series(directory, [(0, 0, 0), (-4, 0, 0)], [orientation] * 2)
            path = directory / "002.dcm"
            dataset = dcmread(path)
            dataset.PixelSpacing = 1.25  # 缺少第二个方向的像素间距
            dataset.save_as(path, enforce_file_format=True)
            volume = load_series(directory)
            np.testing.assert_array_equal(volume.array, expected)
            self.assertEqual(volume.plane, "sagittal")
            self.assertFalse(volume.slices[0].valid)
            self.assertTrue(volume.slices[1].valid)
            self.assertIsNone(volume.grid)
            self.assertIsNone(volume.geometry["measured_slice_center_spacing_mm"])

    def test_each_oblique_plane_has_own_line_and_click_coverage(self):
        sag = SliceGeometry(study_uid="study", frame_uid="frame", series_uid="sag",
                            sop_uid="sag1", origin=(0, 0, 0),
                            direction_i=(0, 1, 0), direction_j=(0, 0, 1),
                            pixel_i_mm=0.7, pixel_j_mm=1, rows=60, cols=60)
        straight = replace(sag, series_uid="axial", sop_uid="ax1", origin=(-10, 8, 10),
                           direction_i=(1, 0, 0),
                           direction_j=(0, 1, 0), pixel_i_mm=1, rows=22,
                           cols=22, thickness_mm=4)
        tilted = replace(straight, sop_uid="ax2", origin=(-10, 8, 20),
                         direction_j=(0, math.cos(math.pi / 6), math.sin(math.pi / 6)))
        candidates = [straight, tilted]
        for index, frame in enumerate(candidates):
            line = reference_line(sag, frame)
            self.assertIsNotNone(line)
            self.assertNotEqual(line[0], line[1])
            for i, j in line:
                point = sag.pixel_to_lps(i, j)
                self.assertAlmostEqual(frame.lps_to_pixel(point)[2], 0)
            i, j = np.mean(line, axis=0)
            self.assertEqual(covering_slice(sag, i, j, candidates), index)
        self.assertNotEqual(reference_line(sag, straight), reference_line(sag, tilted))
        self.assertEqual(covering_slice(sag, 15 / 0.7, 12, candidates), 0)
        self.assertIsNone(covering_slice(sag, 15 / 0.7, 12.00001, candidates))
        self.assertEqual(covering_slice(sag, 15 / 0.7, 11, [
            straight, replace(straight, sop_uid="ax3", origin=(-10, 8, 12))
        ]), 0)
        self.assertIsNone(covering_slice(sag, 15 / 0.7, 15, candidates))  # 采集间隙
        self.assertIsNone(covering_slice(sag, 40 / 0.7, 10, candidates))  # 轴位 FOV 外
        self.assertIsNone(reference_line(sag, replace(tilted, origin=(60, 8, 20))))
        self.assertIsNone(reference_line(sag, replace(straight, frame_uid="other")))
        self.assertIsNone(covering_slice(sag, 15 / 0.7, 10, [replace(straight, frame_uid="")]))
        self.assertIsNone(covering_slice(sag, 15 / 0.7, 10, [replace(straight, thickness_mm=None)]))


if __name__ == "__main__":
    unittest.main()
