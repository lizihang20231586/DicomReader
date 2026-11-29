# -*- coding: utf-8 -*-
"""规则网格导出 NRRD，其余序列保留 K,J,I 像素和逐层患者 LPS 几何。
"""
from __future__ import annotations

import csv
import json
from datetime import datetime
from pathlib import Path

import numpy as np

from . import load as loading
from .config import EXPORT_ROOT
from .geometry import GeometryError

META_CSV_FIELDS = [
    "exported_at", "patient_id", "patient_name", "study_date", "series_uid",
    "series_description", "plane", "n_slices", "shape_KJI",
    "pixel_row_mm", "pixel_col_mm", "slice_thickness_t_mm",
    "spacing_between_slices_mm", "slice_gap_g_mm", "t_plus_g_mm",
    "spacing_source", "repaired_files", "prefix", "out_dir",
]


def sanitize(text: str) -> str:
    for ch in r'<>:"/\|?*':
        text = text.replace(ch, "_")
    return text.strip().rstrip(".") or "unknown"


def default_export_dir(patient_id: str, study_date: str, export_root=None) -> Path:
    root = Path(export_root or EXPORT_ROOT)
    return root / sanitize(f"{patient_id or 'UNKNOWN'}_{study_date or 'nodate'}")


def export_series(
    vol: loading.SeriesVolume,
    prefix: str,
    out_dir=None,
    export_root=None,
    formats=("nrrd", "npy", "json", "meta", "png"),
    png_count: int = 1,
) -> dict:
    """导出一个序列，规则序列保持原来的数据桥文件名。

    不规则序列要求同时选择 NPY，自动附带逐层几何，并返回 nrrd_skipped 原因。
    只要求 NRRD 或未选择 NPY 时抛出 GeometryError，不写入文件。
    """
    if vol.array is None:
        raise ValueError("SeriesVolume 未加载像素（with_pixels=False），无法导出")
    formats = set(formats)
    skip_nrrd = "nrrd" in formats and vol.grid is None
    if skip_nrrd and "npy" not in formats:
        raise GeometryError(f"无法导出单一 NRRD：{vol.grid_error or '无可核对的三维网格'}。"
                            "请选择 NPY 与逐层几何导出。")
    if "npy" in formats and vol.grid is None:
        formats.add("json")
    meta = vol.meta
    if out_dir is None:
        out_dir = default_export_dir(
            meta.get("patient_id", ""), meta.get("study_date", ""), export_root)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    written = {}
    stem = "sagittal_volume" if prefix == "sagittal" else (
        "axial_volume" if prefix == "axial" else sanitize(prefix))

    if skip_nrrd:
        reason = f"未生成 NRRD：{vol.grid_error or '无可核对的三维网格'}。"
        if (out_dir / f"{stem}.nrrd").is_file():
            reason += f"目录中同名的旧 {stem}.nrrd 不属于本次导出。"
        written["nrrd_skipped"] = reason
    elif "nrrd" in formats:
        import shutil
        import tempfile
        import SimpleITK as sitk
        path = out_dir / f"{stem}.nrrd"
        # SimpleITK(teem) 对非 ASCII 路径写 nrrd 会失败（fopen ANSI 语义）：
        # 先写 ASCII 临时文件再 shutil.move（Unicode 安全）。
        image = loading.sitk_image(vol)
        try:
            sitk.WriteImage(image, str(path), True)
        except RuntimeError:
            with tempfile.TemporaryDirectory(prefix="spine_reader_wr_") as directory:
                tmp = Path(directory) / "image.nrrd"
                sitk.WriteImage(image, str(tmp), True)
                shutil.move(str(tmp), str(path))
        written["nrrd"] = str(path)

    if "npy" in formats:
        path = out_dir / f"{stem}.npy"
        np.save(path, vol.array)
        written["npy"] = str(path)

    if "json" in formats:
        first = vol.slices[0] if vol.slices else None
        grid = vol.grid
        geometry_json = {
            "prefix": prefix,
            "series_dir": vol.series_dir,
            "series_uid": meta.get("series_uid", ""),
            "study_uid": meta.get("study_uid", ""),
            "frame_uid": meta.get("frame_uid", ""),
            "patient_id": meta.get("patient_id", ""),
            "patient_name": meta.get("patient_name", ""),
            "study_date": meta.get("study_date", ""),
            "series_description": meta.get("series_description", ""),
            "plane": vol.plane,
            "multi_orientation": vol.multi_orientation,
            "shape_KJI": list(vol.array.shape),
            "spacing_IJK_mm": list(grid.spacing) if grid else [
                first.pixel_i_mm if first else None, first.pixel_j_mm if first else None, None
            ],
            "physical_coordinate_system": "DICOM_LPS",
            "affine_IJK_to_LPS": grid.affine.tolist() if grid else None,
            "slices": [
                {"slice_index": k, "file": str(vol.files[k]), "valid": frame.valid, **frame.to_dict()}
                for k, frame in enumerate(vol.slices)
            ],
            "files": vol.files,
            "repair": {
                "n_total": vol.repair.n_total,
                "n_broken": vol.repair.n_broken,
                "broken_files": [str(p) for p in vol.repair.broken_files],
            },
        }
        geometry_json.update(vol.geometry)
        path = out_dir / f"{stem}_geometry.json"
        path.write_text(
            json.dumps(geometry_json, ensure_ascii=False, indent=2), encoding="utf-8")
        written["json"] = str(path)

    if "png" in formats:
        n = vol.array.shape[0]
        mid = n // 2
        offsets = sorted({0} | {
            o for o in range(-png_count // 2 + 1, png_count // 2 + 1) if o})
        from PIL import Image
        pngs = []
        for off in offsets:
            k = min(max(mid + off, 0), n - 1)
            norm = loading.percentile_norm(vol.array[k].astype(np.float64))
            img = Image.fromarray((norm * 255).astype(np.uint8))
            path = out_dir / f"{stem}_preview_{k:03d}.png"
            img.save(path)
            pngs.append(str(path))
        written["png"] = pngs

    if "meta" in formats:
        path = _append_meta_csv(out_dir, vol, prefix)
        written["meta"] = str(path)

    return written


def _append_meta_csv(out_dir: Path, vol: loading.SeriesVolume, prefix: str) -> Path:
    path = out_dir / "meta.csv"
    geo = vol.geometry
    row = {
        "exported_at": datetime.now().isoformat(timespec="seconds"),
        "patient_id": vol.meta.get("patient_id", ""),
        "patient_name": vol.meta.get("patient_name", ""),
        "study_date": vol.meta.get("study_date", ""),
        "series_uid": vol.meta.get("series_uid", ""),
        "series_description": vol.meta.get("series_description", ""),
        "plane": vol.plane,
        "n_slices": vol.array.shape[0],
        "shape_KJI": "x".join(str(x) for x in vol.array.shape),
        "pixel_row_mm": geo.get("pixel_spacing_row_mm"),
        "pixel_col_mm": geo.get("pixel_spacing_col_mm"),
        "slice_thickness_t_mm": geo.get("slice_thickness_t_mm"),
        "spacing_between_slices_mm": geo.get("spacing_between_slices_mm"),
        "slice_gap_g_mm": geo.get("slice_gap_g_mm"),
        "t_plus_g_mm": geo.get("t_plus_g_mm"),
        "spacing_source": geo.get("spacing_source", ""),
        "repaired_files": vol.repair.n_broken,
        "prefix": prefix,
        "out_dir": str(out_dir),
    }
    is_new = not path.is_file()
    with path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=META_CSV_FIELDS)
        if is_new:
            writer.writeheader()
        writer.writerow(row)
    return path
