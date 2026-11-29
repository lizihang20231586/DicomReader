# -*- coding: utf-8 -*-
"""将同级 Slicer DHV 的 dicom_catalog.py 同步到仓库内置 dhv_logic/，
同时对注释中的本院示例路径与示例人名做去标识化清理，确保上传 GitHub 零隐私泄漏、运行逻辑 100% 一致。"""
from __future__ import annotations

import ast
import re
import sys
from pathlib import Path


def sanitize_catalog_source(src_text: str) -> str:
    # 1) 将本机特定归档盘符路径替换为通用空常量（_default_cache_dir 会自动回退到 ~/DiscHerniationVolume/cache）
    out = re.sub(
        r'LEGACY_CACHE_DIR\s*=\s*r"[^"]*"',
        'LEGACY_CACHE_DIR = ""',
        src_text,
    )
    # 2) 将注释中形如 R0161_姓名 / P0001_姓名 的示例脱敏为仅保留编号 R0161 / P0001
    out = re.sub(r"\b([RP]\d{4})_[\u4e00-\u9fff]{2,4}", r"\1", out)
    # 3) 用正则清理特定注释行中的示例人名，脚本自身也不保留真实姓名字符串
    out = re.sub(r"（如\s*[\u4e00-\u9fff]{2,4}）", "", out)
    out = re.sub(r"（R0001-R0005：[^）]+）", "（早期批次共 18 个检查）", out)
    out = re.sub(r"[\u4e00-\u9fff]{2,4}/(20\d{6}\.\.\.)", r"PatientA/\1", out)
    # 校验语法树完好无损
    ast.parse(out)
    return out


def main() -> None:
    if len(sys.argv) != 3:
        raise SystemExit("Usage: sync_bundled_catalog.py <src_dicom_catalog.py> <dst_dicom_catalog.py>")
    src = Path(sys.argv[1])
    dst = Path(sys.argv[2])
    cleaned = sanitize_catalog_source(src.read_text(encoding="utf-8"))
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(cleaned, encoding="utf-8")


if __name__ == "__main__":
    main()
