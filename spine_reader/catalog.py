# -*- coding: utf-8 -*-
"""目录索引适配层：按路径导入 DHV 插件的 dicom_catalog.py。

选序评分规则（score_sagittal_t2/score_axial_t2 等）历经多轮调优（见其内注释），
是研究口径的一部分——此处**只导入不复制**，保证阅读器与 DHV 插件永远选出同一个
最佳矢状/轴位 T2 序列。dicom_catalog.py 模块级不依赖 slicer，可在 Slicer 外使用。
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

from .config import DICOM_CATALOG_PATH

_module_name = "dhv_dicom_catalog"
_catalog_module = None


def load_catalog_module():
    """导入（或返回已导入的）dicom_catalog 模块。路径来自 config。"""
    global _catalog_module
    if _catalog_module is not None:
        return _catalog_module
    path = Path(DICOM_CATALOG_PATH)
    if not path.is_file():
        raise FileNotFoundError(
            f"找不到 dicom_catalog.py：{path}\n"
            "请在 config.json 里用 dhv_logic 键指向 DHV 插件的 Logic 目录。"
        )
    spec = importlib.util.spec_from_file_location(_module_name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[_module_name] = module
    spec.loader.exec_module(module)
    _catalog_module = module
    return module


def get_catalog(root=None, force: bool = False, progress_callback=None) -> dict:
    """构建（或取缓存）目录索引，与 DHV 插件共用 ~/DiscHerniationVolume/cache。"""
    from .config import DATA_ROOT
    module = load_catalog_module()
    return module.get_or_build_catalog(
        str(root or DATA_ROOT), progress_callback=progress_callback, force=force
    )


# 常用函数直通，调用方不必感知模块边界
def read_series_header(series_dir):
    return load_catalog_module().read_series_header(str(series_dir))


def sort_dicom_files(files):
    return load_catalog_module().sort_dicom_files(files)


def list_dcm_files(series_dir):
    return load_catalog_module().list_dcm_files(str(series_dir))


def plane_from_iop(iop):
    return load_catalog_module().plane_from_iop(iop)
