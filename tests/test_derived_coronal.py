# -*- coding: utf-8 -*-
"""派生冠状位的回归测试：取值、几何、与源序列的定位关系，以及不可编辑性。"""
import math
import sys
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

import numpy as np
from pydicom.dataset import FileDataset, FileMetaDataset
from pydicom.uid import ExplicitVRLittleEndian, MRImageStorage, generate_uid

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from spine_reader import geometry
from spine_reader.derived import MAX_VOXELS, coronal_shape, derive_coronal
from spine_reader.load import load_series

SAG = (0, 1, 0, 0, 0, -1)             # 列沿后方向，行沿下方向
ROWS, COLS, N_SLICES = 12, 10, 6
PIXEL_ROW, PIXEL_COL, PITCH = 1.3, 0.8, 2.0
STUDY, FRAME = generate_uid(), generate_uid()


def _write_series(folder, positions, orientation, *, description="Sag T2"):
    """写一个单帧灰度序列；第 k 层整层像素值为 100 + 10k。返回 SeriesVolume。"""
    folder.mkdir(parents=True)
    series = generate_uid()
    for k, position in enumerate(positions):
        uid = generate_uid()
        meta = FileMetaDataset()
        meta.TransferSyntaxUID = ExplicitVRLittleEndian
        meta.MediaStorageSOPClassUID = MRImageStorage
        meta.MediaStorageSOPInstanceUID = uid
        path = folder / f"{k + 1}.dcm"
        ds = FileDataset(path, {}, file_meta=meta, preamble=b"\0" * 128)
        ds.SOPClassUID, ds.SOPInstanceUID = MRImageStorage, uid
        ds.StudyInstanceUID, ds.SeriesInstanceUID, ds.FrameOfReferenceUID = STUDY, series, FRAME
        ds.PatientName, ds.PatientID, ds.StudyDate, ds.Modality = "DICOM^HEADER^NAME", "DEMO", "20240101", "MR"
        ds.SeriesDescription, ds.ImageType = description, ["ORIGINAL", "PRIMARY"]
        ds.Rows, ds.Columns, ds.InstanceNumber = ROWS, COLS, k + 1
        ds.ImagePositionPatient = [float(value) for value in position]
        ds.ImageOrientationPatient = list(orientation)
        ds.PixelSpacing, ds.SliceThickness = [PIXEL_ROW, PIXEL_COL], 2.0
        ds.PhotometricInterpretation, ds.SamplesPerPixel = "MONOCHROME2", 1
        ds.BitsAllocated = ds.BitsStored = 16
        ds.HighBit = 15
        ds.PixelRepresentation = 0
        ds.PixelData = np.full((ROWS, COLS), 100 + 10 * k, dtype="<u2").tobytes()
        ds.save_as(path, enforce_file_format=True)
    return load_series(str(folder))


def _stack(origin, normal, pitch, count=N_SLICES):
    return [tuple(origin[n] + k * pitch * normal[n] for n in range(3)) for k in range(count)]


class DerivedCoronalTest(unittest.TestCase):
    def setUp(self):
        self.temporary = self.enterContext(tempfile.TemporaryDirectory())
        self.root = Path(self.temporary)
        # 第 k 层中心为 x = 4 - 2k：层叠朝向患者右侧。
        self.source = _write_series(self.root / "sag", _stack((4.0, -8.0, 18.0), (-1.0, 0.0, 0.0), PITCH), SAG)
        self.assertIsNotNone(self.source.grid)
        self.derived = derive_coronal(self.source)
        self.n_lr = self.derived.array.shape[2]
        self.step = self.derived.slices[0].pixel_i_mm

    def test_shape_and_dtype(self):
        n_lr, step = coronal_shape((N_SLICES, ROWS, COLS), self.source.grid.spacing)
        # 间距取源序列最小间距 0.8 mm；首末列落在源首末层中心，间距按取整后的列数回算。
        self.assertEqual((n_lr, step), (13, 10.0 / 12.0))
        self.assertEqual(self.derived.array.shape, (COLS, ROWS, 13))     # 切层数 = 源矢状位列数
        self.assertEqual(self.derived.array.dtype, self.source.array.dtype)
        self.assertEqual(self.derived.plane, "coronal")
        self.assertEqual(self.derived.meta["derived"], "coronal")
        self.assertEqual(self.derived.meta["patient_name"], "DICOM HEADER NAME")
        self.assertEqual(self.derived.meta["patient_id"], "DEMO")
        self.assertEqual(self.derived.meta["source_series_uid"], self.source.meta["series_uid"])
        self.assertEqual((self.derived.series_dir, self.derived.files), ("", []))
        self.assertFalse(self.derived.meta["original_slice_series"])

    def test_values_interpolate_between_source_slices(self):
        # 左右第 n 列对应源层号 k = 5 - n * step / 2；取整后首末层不被外推。
        for n, expected in ((0, 150), (4, 133), (8, 117), (12, 100)):
            k = (self.n_lr - 1 - n) * self.step / PITCH
            self.assertAlmostEqual(100 + 10 * k, expected, delta=0.35)
            for a in (0, COLS // 2, COLS - 1):            # 切层号即源矢状位列号，行号不变
                np.testing.assert_array_equal(self.derived.array[a, :, n], np.full(ROWS, expected))

    def test_geometry_matches_source_grid(self):
        grid = self.source.grid
        axes = np.asarray(grid.direction).reshape(3, 3)
        origin, spacing = np.asarray(grid.origin), np.asarray(grid.spacing)
        self.assertEqual(len(self.derived.slices), COLS)
        for a, frame in enumerate(self.derived.slices):
            self.assertTrue(frame.valid)
            self.assertEqual((frame.sop_uid, frame.series_uid, frame.instance_number), ("", "", a + 1))
            self.assertEqual((frame.rows, frame.cols), (ROWS, self.n_lr))
            self.assertEqual((frame.study_uid, frame.frame_uid), (STUDY, FRAME))
            np.testing.assert_allclose((frame.pixel_j_mm, frame.thickness_mm), (spacing[1], spacing[0]))
            for n in (0, 5, self.n_lr - 1):
                for row in (0, ROWS // 2, ROWS - 1):
                    k = (self.n_lr - 1 - n) * self.step / spacing[2]
                    expected = origin + axes @ (np.array([a, row, k]) * spacing)
                    np.testing.assert_allclose(frame.pixel_to_lps(n, row), expected, atol=1e-9)
        # 常规矢状位得到常规冠状位：列朝向患者左侧，行朝向下，切层沿后方向排列。
        first = self.derived.slices[0]
        np.testing.assert_allclose(first.direction_i, (1, 0, 0), atol=1e-9)
        np.testing.assert_allclose(first.direction_j, (0, 0, -1), atol=1e-9)
        np.testing.assert_allclose(first.normal, (0, 1, 0), atol=1e-9)

    def test_lines_and_locate_need_the_explicit_opt_in(self):
        frame, source_frame = self.derived.slices[3], self.source.slices[2]
        # 默认仍要求同一序列的 SOP 标识，派生切片与源序列之间不成立：原有行为不变。
        self.assertFalse(geometry.same_frame(frame, source_frame))
        self.assertIsNone(geometry.reference_line(frame, source_frame))
        self.assertIsNone(geometry.covering_slice(frame, 4, 4, self.source.slices))
        # 显式跳过检查后：源矢状位层面在冠状位上是一条竖线，并可反查覆盖该点的源层。
        line = geometry.reference_line(frame, source_frame, check_frame=False)
        self.assertIsNotNone(line)
        (x0, y0), (x1, y1) = line
        self.assertAlmostEqual(x0, x1)
        self.assertLess(y0, y1)
        self.assertAlmostEqual(x0, (self.n_lr - 1) - 2 * PITCH / self.step, places=6)
        n = round((self.n_lr - 1) - 3 * PITCH / self.step)      # 最靠近第 3 层中心的列
        self.assertEqual(
            geometry.covering_slice(frame, n, 4, self.source.slices, check_frame=False), 3)
        self.assertIsNone(geometry.covering_slice(frame, n, 4, self.source.slices))
        # 视野外不跳层。
        self.assertIsNone(geometry.covering_slice(frame, n, -0.6, self.source.slices, check_frame=False))
        other_frame = replace(source_frame, frame_uid="1.2.3.99")
        self.assertIsNone(geometry.reference_line(frame, other_frame, check_frame=False))
        mixed = [replace(self.source.slices[3], frame_uid="1.2.3.99"), self.source.slices[3]]
        self.assertEqual(geometry.covering_slice(frame, n, 4, mixed, check_frame=False), 1)
        self.assertIsNone(geometry.covering_slice(frame, n, 4, [replace(mixed[1], origin=None)], check_frame=False))

    def test_oblique_sagittal_source(self):
        angle = math.radians(10)
        direction_i = (math.sin(angle), math.cos(angle), 0.0)
        orientation = (*direction_i, 0.0, 0.0, -1.0)
        normal = tuple(float(value) for value in np.cross(direction_i, (0.0, 0.0, -1.0)))
        source = _write_series(self.root / "oblique", _stack((4.0, -8.0, 18.0), normal, PITCH), orientation)
        self.assertIsNotNone(source.grid)
        derived = derive_coronal(source)
        n_lr, step = derived.array.shape[2], derived.slices[0].pixel_i_mm
        self.assertEqual(derived.array.shape, (COLS, ROWS, n_lr))
        for n in (0, self.n_lr - 1):                       # 首末列正好是源首末层，取值精确
            layer = round((n_lr - 1 - n) * step / PITCH)
            for a in range(COLS):                          # 切层号即源矢状位列号，行号不变
                np.testing.assert_array_equal(derived.array[a, :, n], source.array[layer, :, a])
        self.assertEqual(int(derived.array[0, 0, 6]), 125)   # 源第 2、3 层正中
        self.assertEqual(int(derived.array[0, 0, 4]), 133)   # 源第 3.33 层，四舍五入
        frame = derived.slices[COLS // 2]
        self.assertIsNotNone(geometry.reference_line(frame, source.slices[1], check_frame=False))
        n = round((n_lr - 1) - PITCH / step)
        self.assertEqual(geometry.covering_slice(frame, n, 3, source.slices, check_frame=False), 1)

    def test_requires_a_validated_grid(self):
        with self.assertRaises(geometry.GeometryError):
            derive_coronal(replace(self.source, grid=None))
        offsets = (0.0, 1.0, 2.5, 3.5, 5.0, 6.0)           # 层心距不规则
        positions = [(4.0 - offset, -8.0, 18.0) for offset in offsets]
        irregular = _write_series(self.root / "irregular", positions, SAG)
        self.assertIsNone(irregular.grid)
        with self.assertRaises(geometry.GeometryError):
            derive_coronal(irregular)

    def test_voxel_budget_bounds_memory(self):
        n_lr, step = coronal_shape((400, 512, 512), (0.3, 0.3, 0.9))
        self.assertLessEqual(n_lr * 512 * 512, MAX_VOXELS)
        self.assertGreaterEqual(n_lr, 2)
        self.assertAlmostEqual((n_lr - 1) * step, 399 * 0.9)   # 仍覆盖首末层中心

    def test_per_slice_dicom_patient_name_and_mixed_warning(self):
        import pydicom
        folder = self.root / "mixed_names"
        _write_series(folder, _stack((4.0, -8.0, 18.0), (-1.0, 0.0, 0.0), PITCH, count=3), SAG)
        dcm_files = sorted(folder.glob("*.dcm"))
        ds_last = pydicom.dcmread(dcm_files[-1])
        ds_last.PatientName = "OTHER^PATIENT"
        ds_last.PatientID = "OTHER999"
        ds_last.save_as(dcm_files[-1], enforce_file_format=True)

        mixed_vol = load_series(str(folder))
        self.assertTrue(mixed_vol.meta["mixed_patient_names"])
        self.assertEqual(
            set(mixed_vol.meta["slice_patient_names"]),
            {"DICOM HEADER NAME", "OTHER PATIENT"},
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
