# -*- coding: utf-8 -*-
"""患者姓名修复和拼音检索。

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


def pinyin_initials(text: str) -> str:
    """提取搜索用拼音首字母，补充 GB2312 排序范围外的常见姓名用字。"""
    overrides = {
        "婧": "j", "鑫": "x", "佴": "n", "潾": "l", "鎏": "l", "镪": "q", "冼": "x",
        "曾": "z", "查": "z", "仇": "q", "解": "x", "单": "s", "朴": "p",
        "区": "o", "繁": "p", "翟": "z", "员": "y", "能": "n", "沈": "s",
        "叶": "y", "贾": "j", "闫": "y", "阎": "y", "俞": "y", "於": "y",
        "芮": "r", "奚": "x", "靳": "j", "储": "c", "费": "f", "纪": "j",
        "符": "f", "滕": "t", "缪": "m", "闵": "m", "卞": "b", "晁": "c",
        "鲍": "b", "邹": "z", "窦": "d", "戚": "q", "柏": "b", "盛": "s",
    }
    bounds = (
        (0xB0A1, "a"), (0xB0C5, "b"), (0xB2C1, "c"), (0xB4EE, "d"),
        (0xB6EA, "e"), (0xB7A2, "f"), (0xB8C1, "g"), (0xB9FE, "h"),
        (0xBBF7, "j"), (0xBFA6, "k"), (0xC0AC, "l"), (0xC2E8, "m"),
        (0xC4C3, "n"), (0xC5B6, "o"), (0xC5BE, "p"), (0xC6DA, "q"),
        (0xC8BB, "r"), (0xC8F6, "s"), (0xCBFA, "t"), (0xCDDA, "w"),
        (0xCEF4, "x"), (0xD1B9, "y"), (0xD4D1, "z"),
    )
    out = []
    for ch in str(text or ""):
        if ch in overrides:
            out.append(overrides[ch])
            continue
        if "\u4e00" <= ch <= "\u9fff":
            try:
                raw = ch.encode("gb2312")
                code = (raw[0] << 8) | raw[1]
                if 0xB0A1 <= code <= 0xD7F9:
                    letter = "a"
                    for threshold, init in bounds:
                        if code >= threshold:
                            letter = init
                        else:
                            break
                    out.append(letter)
            except UnicodeEncodeError:
                pass
    return "".join(out)
