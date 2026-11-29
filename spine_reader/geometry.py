# -*- coding: utf-8 -*-
"""原始单帧 DICOM 的患者 LPS 坐标、切片定位与体积几何。"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import math

import numpy as np


POSITION_TOLERANCE_MM = 0.01
DIRECTION_TOLERANCE = 1e-3
DISTANCE_EPSILON_MM = 1e-7
PIXEL_EPSILON = 1e-9


class GeometryError(ValueError):
    """DICOM 切片不能验证为同一规则的三维网格。"""


def _parse_float(value):
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _numbers(value, size):
    if isinstance(value, (str, bytes)):
        return None
    try:
        if len(value) != size:
            return None
        values = tuple(float(x) for x in value)
    except (TypeError, ValueError):
        return None
    return values if all(math.isfinite(x) for x in values) else None


def _positive(value):
    number = _parse_float(value)
    return number if number is not None and number > 0 else None


def _integer(value, default=None):
    try:
        return int(value)
    except (TypeError, ValueError, OverflowError):
        return default


@dataclass(frozen=True)
class SliceGeometry:
    study_uid: str = ""
    series_uid: str = ""
    frame_uid: str = ""
    sop_uid: str = ""
    instance_number: int | None = None
    origin: tuple | None = None
    direction_i: tuple | None = None
    direction_j: tuple | None = None
    pixel_i_mm: float | None = None
    pixel_j_mm: float | None = None
    rows: int = 0
    cols: int = 0
    thickness_mm: float | None = None

    @classmethod
    def from_dataset(cls, dataset):
        pixel_spacing = _numbers(dataset.get("PixelSpacing"), 2)
        direction = _numbers(dataset.get("ImageOrientationPatient"), 6)
        return cls(
            study_uid=str(dataset.get("StudyInstanceUID") or "").strip(),
            series_uid=str(dataset.get("SeriesInstanceUID") or "").strip(),
            frame_uid=str(dataset.get("FrameOfReferenceUID") or "").strip(),
            sop_uid=str(dataset.get("SOPInstanceUID") or "").strip(),
            instance_number=_integer(dataset.get("InstanceNumber")),
            origin=_numbers(dataset.get("ImagePositionPatient"), 3),
            direction_i=direction[:3] if direction is not None else None,
            direction_j=direction[3:] if direction is not None else None,
            pixel_i_mm=_positive(pixel_spacing[1]) if pixel_spacing is not None else None,
            pixel_j_mm=_positive(pixel_spacing[0]) if pixel_spacing is not None else None,
            rows=_integer(dataset.get("Rows"), 0),
            cols=_integer(dataset.get("Columns"), 0),
            thickness_mm=_positive(dataset.get("SliceThickness")),
        )

    @property
    def valid(self) -> bool:
        if (self.origin is None or self.direction_i is None or self.direction_j is None
                or self.pixel_i_mm is None or self.pixel_j_mm is None
                or self.rows <= 0 or self.cols <= 0):
            return False
        i, j = self.direction_i, self.direction_j
        return bool(abs(np.linalg.norm(i) - 1) <= DIRECTION_TOLERANCE
                    and abs(np.linalg.norm(j) - 1) <= DIRECTION_TOLERANCE
                    and abs(np.dot(i, j)) <= DIRECTION_TOLERANCE)

    @property
    def _pixel_basis(self):
        return np.column_stack((np.asarray(self.direction_i) * self.pixel_i_mm,
                                np.asarray(self.direction_j) * self.pixel_j_mm))

    @property
    def normal(self):
        if not self.valid:
            return None
        normal = np.cross(self.direction_i, self.direction_j)
        return normal / np.linalg.norm(normal)

    def pixel_to_lps(self, i, j):
        """从 (列, 行) 像素中心坐标转换到患者 LPS 毫米。"""
        if not self.valid:
            raise GeometryError("切片的 DICOM 位置、方向或像素间距无效")
        return np.asarray(self.origin) + self._pixel_basis @ (i, j)

    def lps_to_pixel(self, point):
        """返回投影的 (列, 行, 带符号法向距离毫米)。"""
        normal = self.normal
        if normal is None:
            raise GeometryError("切片的 DICOM 位置、方向或像素间距无效")
        delta = np.asarray(point) - self.origin
        i, j = np.linalg.lstsq(self._pixel_basis, delta, rcond=None)[0]
        return float(i), float(j), float(normal @ delta)

    def contains_pixel(self, i, j):
        return (-0.5 - PIXEL_EPSILON <= i <= self.cols - 0.5 + PIXEL_EPSILON
                and -0.5 - PIXEL_EPSILON <= j <= self.rows - 0.5 + PIXEL_EPSILON)

    def to_dict(self):
        return asdict(self)


@dataclass(frozen=True)
class AffineGrid:
    origin: tuple
    spacing: tuple
    direction: tuple

    @property
    def affine(self):
        affine = np.eye(4)
        affine[:3, :3] = (np.asarray(self.direction).reshape(3, 3) *
                          np.asarray(self.spacing))
        affine[:3, 3] = self.origin
        return affine

    @property
    def step_mm(self):
        return self.spacing[2]


def regular_grid(slices):
    """拟合与原 K,J,I 顺序一致的仿射，逐层核对四个角的物理像素中心。"""
    if len(slices) < 2:
        raise GeometryError("至少需要两张 DICOM 切片才能核对实际层中心距")
    first = slices[0]
    if not all(frame.valid for frame in slices):
        raise GeometryError("有切片缺少有效的 DICOM 位置、方向或像素间距")
    study_series_frame = {(frame.study_uid, frame.series_uid, frame.frame_uid)
                          for frame in slices}
    if len(study_series_frame) != 1 or not all(next(iter(study_series_frame))):
        raise GeometryError("切片的检查、来源序列或坐标系标识缺失或不一致")
    sop_uids = {frame.sop_uid for frame in slices}
    if "" in sop_uids or len(sop_uids) != len(slices):
        raise GeometryError("切片来源的 SOPInstanceUID 缺失或重复")
    if any((frame.rows, frame.cols) != (first.rows, first.cols) for frame in slices):
        raise GeometryError("切片的像素矩阵大小不一致")

    i = np.asarray(first.direction_i, dtype=float)
    i /= np.linalg.norm(i)
    j = np.asarray(first.direction_j, dtype=float)
    j -= (i @ j) * i
    j /= np.linalg.norm(j)
    normal = np.cross(i, j)
    positions = np.asarray([frame.origin for frame in slices])
    steps = np.diff(positions, axis=0) @ normal
    signed_pitch = float(np.median(steps))
    pitch = abs(signed_pitch)
    if (pitch <= POSITION_TOLERANCE_MM
            or np.any(steps * signed_pitch <= 0)
            or np.max(np.abs(steps - signed_pitch)) > POSITION_TOLERANCE_MM):
        raise GeometryError("切片的顺序或层中心距不规则，无法表示为单一三维网格")
    direction = np.column_stack((i, j, normal * math.copysign(1, signed_pitch)))
    grid = AffineGrid(first.origin, (first.pixel_i_mm, first.pixel_j_mm, pitch),
                      tuple(float(value) for value in direction.ravel()))
    affine = grid.affine
    for k, frame in enumerate(slices):
        for i, j in ((0, 0), (frame.cols - 1, 0), (0, frame.rows - 1),
                     (frame.cols - 1, frame.rows - 1)):
            physical = (affine @ (i, j, k, 1))[:3]
            if np.linalg.norm(physical - frame.pixel_to_lps(i, j)) > POSITION_TOLERANCE_MM:
                raise GeometryError("切片方向、像素间距或位置不同，无法表示为单一三维网格")
    return grid


def same_frame(a, b):
    return bool(same_spatial_frame(a, b) and a.series_uid and b.series_uid and a.sop_uid and b.sop_uid)


def same_spatial_frame(a, b):
    return bool(a.valid and b.valid and a.study_uid and a.study_uid == b.study_uid
                and a.frame_uid and a.frame_uid == b.frame_uid)


def _line_bounds(start, direction, sizes):
    """裁切参数曲线 start + t * direction 到像素边缘矩形。"""
    lo, hi = -math.inf, math.inf
    for x, dx, size in zip(start, direction, sizes):
        if abs(dx) < 1e-10:
            if not -0.5 - PIXEL_EPSILON <= x <= size - 0.5 + PIXEL_EPSILON:
                return None
            continue
        t1, t2 = sorted(((-0.5 - x) / dx, (size - 0.5 - x) / dx))
        lo, hi = max(lo, t1), min(hi, t2)
    return (lo, hi) if lo < hi else None


def reference_line(target, source, *, check_frame=True):
    """当前两层的交线，裁切到两个图像范围，以目标层 (列, 行) 返回。

    check_frame=False 只供没有来源 SOP 标识的派生切片使用，仍核对检查与坐标系。
    """
    frame_matches = same_frame if check_frame else same_spatial_frame
    if not frame_matches(target, source):
        return None
    source_normal = source.normal
    target_basis = target._pixel_basis
    coefficients = source_normal @ target_basis
    magnitude = np.linalg.norm(coefficients)
    if magnitude < 1e-9 * max(target.pixel_i_mm, target.pixel_j_mm):
        return None
    coefficients = coefficients / magnitude
    origin_difference = np.asarray(target.origin) - source.origin
    start = -((source_normal @ origin_difference) / magnitude) * coefficients
    direction = np.asarray((coefficients[1], -coefficients[0]))
    on_target = _line_bounds(start, direction, (target.cols, target.rows))
    if on_target is None:
        return None
    source_basis = source._pixel_basis
    projected_start = np.linalg.lstsq(source_basis,
                                      origin_difference + target_basis @ start,
                                      rcond=None)[0]
    projected_direction = np.linalg.lstsq(source_basis, target_basis @ direction,
                                          rcond=None)[0]
    on_source = _line_bounds(projected_start, projected_direction, (source.cols, source.rows))
    if on_source is None:
        return None
    lo, hi = max(on_target[0], on_source[0]), min(on_target[1], on_source[1])
    if lo >= hi:
        return None
    return tuple(tuple(float(x) for x in start + t * direction) for t in (lo, hi))


def covering_slice(source, i, j, candidates, *, check_frame=True):
    """命中各目标层实际采集的厚度与视野，返回最近的层中心索引。

    check_frame=False 只供没有来源 SOP 标识的派生切片使用，仍逐层核对检查与坐标系。
    """
    if not source.valid or not source.contains_pixel(i, j):
        return None
    point = source.pixel_to_lps(i, j)
    nearest = None
    frame_matches = same_frame if check_frame else same_spatial_frame
    for k, candidate in enumerate(candidates):
        if not frame_matches(source, candidate) or candidate.thickness_mm is None:
            continue
        targ_i, targ_j, distance = candidate.lps_to_pixel(point)
        distance = abs(distance)
        if (distance > candidate.thickness_mm / 2 + DISTANCE_EPSILON_MM
                or not candidate.contains_pixel(targ_i, targ_j)):
            continue
        if nearest is None or distance + DISTANCE_EPSILON_MM < nearest[0]:
            nearest = (distance, k)
    return nearest[1] if nearest is not None else None


def spacing_from_positions(positions) -> float | None:
    """按 ImagePositionPatient 求相邻层中心距的中位数（同 _spacing_from_series_dir）。"""
    if not positions or len(positions) < 2:
        return None
    arr = np.array(positions, dtype=float)
    axis = int(np.argmax(arr.var(axis=0)))
    ordered = arr[np.argsort(arr[:, axis])]
    diffs = np.linalg.norm(np.diff(ordered, axis=0), axis=1)
    diffs = diffs[diffs > 1e-4]
    return float(np.median(diffs)) if diffs.size else None


def extract_geometry(datasets) -> dict:
    """从已按层排好序的 pydicom dataset 列表提取几何。

    返回 dict：t / sbs / g / t_plus_g / pixel_row / pixel_col / spacing_source。
    t_plus_g 为 None 时调用方应回退体数据 spacing[2]（g=0）。
    """
    first = datasets[0]
    t = _positive(getattr(first, "SliceThickness", None))
    sbs = _positive(getattr(first, "SpacingBetweenSlices", None))
    source = "SpacingBetweenSlices" if sbs else ""

    if not sbs:
        positions = []
        for ds in datasets:
            ipp = _numbers(getattr(ds, "ImagePositionPatient", None), 3)
            if ipp is not None:
                positions.append(ipp)
        sbs = spacing_from_positions(positions)
        if sbs:
            source = "ImagePositionPatient"

    pixel_row = pixel_col = None
    ps = _numbers(getattr(first, "PixelSpacing", None), 2)
    if ps is not None:
        pixel_row = _positive(ps[0])
        pixel_col = _positive(ps[1])

    g = (sbs - t) if (t is not None and sbs is not None) else None
    t_plus_g = (t + g) if g is not None else None

    return {
        "slice_thickness_t_mm": t,
        "spacing_between_slices_mm": sbs,
        "slice_gap_g_mm": g,
        "t_plus_g_mm": t_plus_g,
        "pixel_spacing_row_mm": pixel_row,
        "pixel_spacing_col_mm": pixel_col,
        "spacing_source": source,
    }


def paper_volume(mask: np.ndarray, geo: dict, spacing_k: float,
                 pixel_i: float, pixel_j: float) -> dict:
    """论文口径体积 V = (Σ A_i) * (t+g)，逐层面积列表与 DHV compute_paper_volume 同构。

    mask: (K,J,I) 布尔/0-1 掩膜；spacing_k 仅在 geo 缺 t+g 时回退使用（g=0）。
    """
    t = geo.get("slice_thickness_t_mm")
    t_plus_g = geo.get("t_plus_g_mm")
    if t_plus_g is None:
        t = float(spacing_k)
        t_plus_g = float(spacing_k)
        g = 0.0
        source = geo.get("spacing_source") or "VolumeSpacingK"
    else:
        g = geo.get("slice_gap_g_mm")

    pixel_area = float(pixel_i) * float(pixel_j)
    slices = []
    for k in range(mask.shape[0]):
        n_pixels = int(np.count_nonzero(mask[k]))
        if n_pixels <= 0:
            continue
        slices.append({
            "slice_index": int(k),
            "n_pixels": n_pixels,
            "area_mm2": n_pixels * pixel_area,
        })
    sum_area = float(sum(item["area_mm2"] for item in slices))
    return {
        "slices": slices,
        "n_slices": len(slices),
        "sum_area_mm2": sum_area,
        "slice_thickness_t_mm": float(t) if t is not None else None,
        "slice_gap_g_mm": float(g) if g is not None else None,
        "t_plus_g_mm": float(t_plus_g),
        "volume_mm3": sum_area * float(t_plus_g),
        "voxel_count": int(np.count_nonzero(mask)),
    }
