# -*- coding: utf-8 -*-
"""DICOM 序列加载及原始 K,J,I 像素到患者 LPS 的坐标映射。"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pydicom

from . import catalog, geometry, names, repair


@dataclass
class SeriesVolume:
    series_dir: str
    array: np.ndarray                    # (K, J, I)，原始 dtype（uint8/uint16/int16）
    files: list                          # 按层排序的文件路径
    geometry: dict                       # geometry.extract_geometry 输出
    spacing: tuple                       # (i, j, k) mm；k 缺头信息时为 1.0 占位
    meta: dict = field(default_factory=dict)
    repair: repair.RepairReport = field(default_factory=repair.RepairReport)
    multi_orientation: bool = False      # 序列内混有不同朝向（如 localizer 混排）
    plane: str = "unknown"
    slices: tuple[geometry.SliceGeometry, ...] = ()
    grid: geometry.AffineGrid | None = None
    grid_error: str = ""


def is_original_slice(dataset) -> bool:
    values = dataset.get("ImageType") or ()
    if isinstance(values, str):
        values = values.split("\\")
    types = tuple(str(value).strip().upper() for value in values)
    if not types or types[0] != "ORIGINAL":
        return False
    return not any("REFORMAT" in value or "RESAMP" in value
                   or value in {"DERIVED", "MPR", "MIP", "MINIP"}
                   for value in types)


def _apply_rescale(arr: np.ndarray, ds) -> np.ndarray:
    slope = getattr(ds, "RescaleSlope", None)
    intercept = getattr(ds, "RescaleIntercept", None)
    if (slope in (None, "", 1, 1.0)) and (intercept in (None, "", 0, 0.0)):
        return arr
    try:
        return arr * float(slope or 1) + float(intercept or 0)
    except (TypeError, ValueError):
        return arr


def load_series(series_dir, with_pixels: bool = True) -> SeriesVolume:
    """加载一个序列目录。

    with_pixels=False 时只读头（array 为 None），供快速浏览元数据。
    损坏文件在内存中修复，源文件不动。
    """
    series_dir = str(series_dir)
    files = catalog.list_dcm_files(series_dir)
    if not files:
        raise FileNotFoundError(f"序列目录里没有 DICOM 文件：{series_dir}")
    files = catalog.sort_dicom_files(files)

    datasets = []
    report = repair.RepairReport()
    for path in files:
        try:
            ds = pydicom.dcmread(path, force=True, stop_before_pixels=not with_pixels)
        except Exception as exc:
            raise RuntimeError(f"读取失败 {path}: {exc}") from exc
        state = repair.classify_pixel_mismatch(ds) if with_pixels else "ok16"
        report.note(path, state)
        if state == "broken8":
            repair.repair_dataset(ds)
        datasets.append(ds)

    first = datasets[0]
    geo = geometry.extract_geometry(datasets)
    slice_geometry = tuple(geometry.SliceGeometry.from_dataset(ds) for ds in datasets)
    try:
        grid = geometry.regular_grid(slice_geometry)
    except geometry.GeometryError as exc:
        grid, grid_error = None, str(exc)
    else:
        grid_error = ""
    geo["measured_slice_center_spacing_mm"] = grid.step_mm if grid else None
    geo["grid_validation_error"] = grid_error or None

    first_slice = slice_geometry[0]
    plane = "unknown"
    if first_slice.direction_i is not None and first_slice.direction_j is not None:
        normal = np.cross(first_slice.direction_i, first_slice.direction_j)
        if np.linalg.norm(normal) > 1e-6:
            plane = ("sagittal", "coronal", "axial")[int(np.argmax(abs(normal)))]
    orientation_keys = {
        tuple(round(value, 3) for value in frame.direction_i + frame.direction_j)
        for frame in slice_geometry
        if frame.direction_i is not None and frame.direction_j is not None
    }
    multi_orientation = len(orientation_keys) > 1

    pixel_row = first_slice.pixel_j_mm or 1.0
    pixel_col = first_slice.pixel_i_mm or 1.0
    spacing_k = grid.step_mm if grid else (geo["spacing_between_slices_mm"] or 1.0)

    slice_patient_names = tuple(names.fix_patient_name(getattr(ds, "PatientName", "")) for ds in datasets)
    slice_patient_ids = tuple(names.clean_text(getattr(ds, "PatientID", "")) for ds in datasets)
    distinct_names = {n for n in slice_patient_names if n}

    meta = {
        "patient_name": slice_patient_names[0] if slice_patient_names else "",
        "patient_id": slice_patient_ids[0] if slice_patient_ids else "",
        "slice_patient_names": slice_patient_names,
        "slice_patient_ids": slice_patient_ids,
        "mixed_patient_names": len(distinct_names) > 1 or (
            len(distinct_names) == 1 and "" in slice_patient_names
        ),
        "patient_id_issuer": names.clean_text(getattr(first, "IssuerOfPatientID", "")),
        "patient_sex": names.clean_text(getattr(first, "PatientSex", "")),
        "patient_birth_date": names.clean_text(getattr(first, "PatientBirthDate", "")),
        "study_date": names.clean_text(getattr(first, "StudyDate", "")),
        "study_time": names.clean_text(getattr(first, "StudyTime", "")),
        "study_uid": names.clean_text(getattr(first, "StudyInstanceUID", "")),
        "series_uid": names.clean_text(getattr(first, "SeriesInstanceUID", "")),
        "frame_uid": first_slice.frame_uid,
        "series_description": names.clean_text(getattr(first, "SeriesDescription", "")),
        "protocol_name": names.clean_text(getattr(first, "ProtocolName", "")),
        "modality": names.clean_text(getattr(first, "Modality", "")),
        "original_slice_series": all(is_original_slice(ds) for ds in datasets),
        "manufacturer": names.clean_text(getattr(first, "Manufacturer", "")),
        "manufacturer_model": names.clean_text(getattr(first, "ManufacturerModelName", "")),
        "magnetic_field_strength": names.clean_text(getattr(first, "MagneticFieldStrength", "")),
        "n_files": len(files),
    }

    array = None
    if with_pixels:
        slices = []
        shape_ref = None
        for ds in datasets:
            arr = ds.pixel_array
            arr = _apply_rescale(arr, ds)
            if shape_ref is None:
                shape_ref = arr.shape
            elif arr.shape != shape_ref:
                raise RuntimeError(
                    f"序列内层尺寸不一致：{shape_ref} vs {arr.shape}（混合序列？）"
                )
            slices.append(arr)
        array = np.stack(slices, axis=0)

    return SeriesVolume(
        series_dir=series_dir,
        array=array,
        files=files,
        geometry=geo,
        spacing=(float(pixel_col), float(pixel_row), float(spacing_k)),
        meta=meta,
        repair=report,
        multi_orientation=multi_orientation,
        plane=plane,
        slices=slice_geometry,
        grid=grid,
        grid_error=grid_error,
    )


def percentile_norm(img: np.ndarray, lo: float = 1, hi: float = 99) -> np.ndarray:
    """1-99 百分位归一化到 [0,1]，与 SpineScan percentile_norm 同法。"""
    img = np.clip(img, np.percentile(img, lo), np.percentile(img, hi))
    max_v = np.max(img)
    denominator = max_v - np.min(img)
    if denominator > 0:
        return (img - img.min()) / denominator
    if max_v > 0:
        return img / max_v
    return img


def read_nrrd_ascii_safe(path):
    """SimpleITK 2.5.7 的 teem 读取器对非 ASCII 路径会路径错乱；
    复制到 ASCII 临时路径读取（Slicer 自己读 nrrd 不受影响，走宽字符 IO）。"""
    import shutil
    import tempfile

    import SimpleITK as sitk

    src = Path(path)
    try:
        return sitk.ReadImage(str(src))
    except RuntimeError:
        with tempfile.TemporaryDirectory(prefix="spine_reader_rd_") as directory:
            tmp = Path(directory) / "image.nrrd"
            shutil.copyfile(src, tmp)
            return sitk.ReadImage(str(tmp))


def sitk_image(vol: SeriesVolume):
    """从经过逐层核对的规则网格导出 SimpleITK 图像，数组顺序不变。"""
    import SimpleITK as sitk

    if vol.grid is None:
        raise geometry.GeometryError(vol.grid_error or "无可核对的三维网格")
    if vol.array is None:
        raise ValueError("未加载像素，无法导出")
    img = sitk.GetImageFromArray(vol.array)
    img.SetOrigin(vol.grid.origin)
    img.SetSpacing(vol.grid.spacing)
    img.SetDirection(vol.grid.direction)
    return img
