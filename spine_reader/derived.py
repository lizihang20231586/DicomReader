# -*- coding: utf-8 -*-
"""派生冠状位：把通过三维网格校验的矢状位序列重采样为冠状位切层，仅供查看。

派生切片没有 SOP 标识：不可勾画，不进入体积、ROI、导出或 AI 流程。
几何沿用源序列的方向余弦：切层沿源矢状位的列方向（前后），行方向不变，
列方向为源矢状位的层叠方向（左右），并按源序列的最小间距重采样。
"""
from __future__ import annotations

import numpy as np

from . import geometry
from .load import SeriesVolume, sitk_image
from .repair import RepairReport

# 重采样体积的体素上限，避免高分辨率或厚层数据占满内存。
MAX_VOXELS = 48_000_000


def coronal_axes(grid) -> dict:
    """派生序列的三个单位方向（列、行、法向），以源网格的方向余弦为准。

    列方向取源层叠方向，并统一朝向患者左侧，使冠状位图像与常规冠状位同为左图右患者。
    """
    axes = np.asarray(grid.direction, dtype=float).reshape(3, 3)
    i_axis, j_axis, k_axis = (axes[:, n] / np.linalg.norm(axes[:, n]) for n in range(3))
    col_axis = k_axis if k_axis[0] >= 0.0 else -k_axis
    normal = np.cross(col_axis, j_axis)
    normal /= np.linalg.norm(normal)
    return {"source_i": i_axis, "source_j": j_axis, "source_k": k_axis,
            "col": col_axis, "row": j_axis, "normal": normal}


def coronal_shape(shape, spacing) -> tuple[int, float]:
    """返回派生序列的 (列数, 左右方向层间距 mm)。"""
    n_k = shape[0]
    step = float(min(spacing))
    n_lr = max(2, int(round((n_k - 1) * spacing[2] / step)) + 1)
    budget = MAX_VOXELS // max(1, shape[1] * shape[2])
    if n_lr > budget:
        n_lr = max(2, int(budget))
    # 取整后按实际列数回算间距，使首末列正好落在源序列首末层的层中心。
    step = (n_k - 1) * spacing[2] / (n_lr - 1)
    return n_lr, step


def derive_coronal(vol: SeriesVolume) -> SeriesVolume:
    """由规则网格的矢状位序列生成冠状位序列；网格未通过校验时抛出 GeometryError。"""
    if vol.grid is None:
        raise geometry.GeometryError(vol.grid_error or "无可核对的三维网格")
    if vol.array is None or vol.array.ndim != 3 or vol.array.shape[0] < 2:
        raise geometry.GeometryError("派生冠状位需要至少两层的单帧灰度序列")
    import SimpleITK as sitk

    grid = vol.grid
    axes = coronal_axes(grid)
    n_k, rows, cols = vol.array.shape
    s_i, s_j, s_k = grid.spacing
    n_lr, step = coronal_shape(vol.array.shape, grid.spacing)
    # 体素 (0, 0, 0) 的中心：三个方向各自从与派生轴同向的那一端起算。
    lr_start = (np.zeros(3) if float(axes["col"] @ axes["source_k"]) >= 0.0
                else (n_k - 1) * s_k * axes["source_k"])
    ap_start = (np.zeros(3) if float(axes["normal"] @ axes["source_i"]) >= 0.0
                else (cols - 1) * s_i * axes["source_i"])
    start = np.asarray(grid.origin, dtype=float) + ap_start + lr_start

    reference = sitk.Image(int(n_lr), int(rows), int(cols), sitk.sitkFloat32)
    reference.SetOrigin(tuple(float(value) for value in start))
    reference.SetSpacing((float(step), float(s_j), float(s_i)))
    direction = np.column_stack((axes["col"], axes["row"], axes["normal"]))
    reference.SetDirection(tuple(float(value) for value in direction.ravel()))

    resampler = sitk.ResampleImageFilter()
    resampler.SetReferenceImage(reference)
    resampler.SetInterpolator(sitk.sitkLinear)
    resampler.SetDefaultPixelValue(0)
    # 先转浮点再重采样：整数图像上的线性插值结果会被截断，而不是四舍五入。
    array = sitk.GetArrayFromImage(resampler.Execute(sitk.Cast(sitk_image(vol), sitk.sitkFloat32)))
    source_dtype = vol.array.dtype
    if np.issubdtype(source_dtype, np.integer):
        info = np.iinfo(source_dtype)
        array = np.clip(np.rint(array), info.min, info.max).astype(source_dtype)
    else:
        array = array.astype(source_dtype)

    source_meta = vol.meta or {}
    slices = []
    for index in range(cols):
        origin = start + index * s_i * axes["normal"]
        slices.append(geometry.SliceGeometry(
            study_uid=str(source_meta.get("study_uid") or ""),
            series_uid="",
            frame_uid=str(source_meta.get("frame_uid") or ""),
            sop_uid="",
            instance_number=index + 1,
            origin=tuple(float(value) for value in origin),
            direction_i=tuple(float(value) for value in axes["col"]),
            direction_j=tuple(float(value) for value in axes["row"]),
            pixel_i_mm=float(step),
            pixel_j_mm=float(s_j),
            rows=int(rows),
            cols=int(n_lr),
            thickness_mm=float(s_i),
        ))
    return SeriesVolume(
        series_dir="",
        array=array,
        files=[],
        geometry={},
        spacing=(float(step), float(s_j), float(s_i)),
        meta={
            "patient_name": str(source_meta.get("patient_name") or ""),
            "patient_id": str(source_meta.get("patient_id") or ""),
            "study_date": str(source_meta.get("study_date") or ""),
            "series_description": str(source_meta.get("series_description") or ""),
            "modality": str(source_meta.get("modality") or ""),
            "study_uid": str(source_meta.get("study_uid") or ""),
            "series_uid": "",
            "frame_uid": str(source_meta.get("frame_uid") or ""),
            "source_series_uid": str(source_meta.get("series_uid") or ""),
            "original_slice_series": False,
            "derived": "coronal",
        },
        repair=RepairReport(),
        multi_orientation=False,
        plane="coronal",
        slices=tuple(slices),
        grid=geometry.AffineGrid(
            tuple(float(value) for value in start),
            (float(step), float(s_j), float(s_i)),
            tuple(float(value) for value in direction.ravel()),
        ),
        grid_error="",
    )
