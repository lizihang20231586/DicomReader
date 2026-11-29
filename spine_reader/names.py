# -*- coding: utf-8 -*-
"""患者姓名修复（QWEN.md 开发约定 §7）。

旧设备把 GBK 中文姓名按 latin-1 字节写进 DICOM，直接读是乱码；
需 `.encode('latin-1').decode('gb18030')` 还原。
"""
from __future__ import annotations

import re


def clean_text(value) -> str:
    """DICOM 文本通用清理：去 ^ 分隔、去首尾空白。"""
    if value is None:
        return ""
    return str(value).replace("^", " ").strip()


def fix_patient_name(raw) -> str:
    """尝试把 latin-1 乱码姓名还原为中文；失败则原样清理返回。"""
    text = clean_text(raw)
    if not text:
        return ""
    if re.search(r"[\u4e00-\u9fff]", text):
        return text  # 已经是中文
    try:
        fixed = text.encode("latin-1").decode("gb18030")
    except (UnicodeEncodeError, UnicodeDecodeError):
        return text
    # 还原结果含中文才采信；纯 ASCII（拼音名）保持原样
    if re.search(r"[\u4e00-\u9fff]", fixed):
        return fixed
    return text
