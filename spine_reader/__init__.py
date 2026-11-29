# -*- coding: utf-8 -*-
"""spine_reader — 腰椎重吸收研究用 DICOM 阅读核心库。

与既有生态的对接点：
  - 目录索引/选序：复用 DHV 插件 dicom_catalog.py（评分规则单一来源）
  - 几何口径：与 statistics_export.compute_paper_volume 逐字一致
  - 损坏 DCM 修复：合并 repair_truncated_dcm.py 与 SpineScan maybe_repair
  - 导出契约：DHV Runner（*.nrrd）+ SpineScan（npy+json）
"""
from .config import DATA_ROOT, EXPORT_ROOT, DICOM_CATALOG_PATH, DHV_LOGIC
from .load import SeriesVolume, load_series, percentile_norm, sitk_image
from .repair import RepairReport, classify_pixel_mismatch, repair_dataset
from .geometry import extract_geometry, paper_volume
from .names import fix_patient_name, clean_text

__all__ = [
    "DATA_ROOT", "EXPORT_ROOT", "DICOM_CATALOG_PATH", "DHV_LOGIC",
    "SeriesVolume", "load_series", "percentile_norm", "sitk_image",
    "RepairReport", "classify_pixel_mismatch", "repair_dataset",
    "extract_geometry", "paper_volume", "fix_patient_name", "clean_text",
]
