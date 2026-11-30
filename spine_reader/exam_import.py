# -*- coding: utf-8 -*-
"""单个 DICOM 检查文件夹的自动识别、患者归属匹配、规范化重命名与增量入库。

支持两类常见场景：
1) 外部新下载文件夹（桌面 / U 盘 / PACS 临时导出目录） -> 复制或移动到当前数据根目录，
   并自动按「编号_姓名_检查日期」（如 P0037_张三_20261128）重命名；
2) 已放进数据根目录但尚未改名的原始导出文件夹（如 20231227000870） -> 自动读取 DICOM 头与
   StudyInfo.dat 识别信息并在原地规范重命名。
"""
from __future__ import annotations

import csv
import datetime as dt
import json
import os
import re
import shutil
import tempfile
import uuid
from pathlib import Path

from . import catalog, names
from .file_lock import exclusive_file_lock

FOLDER_CODE_RE = re.compile(r"^([A-Za-z]+)(\d+)_([^_]+)_(\d{8})(?:-\d+)?$")
ILLEGAL_FILENAME_CHARS = re.compile(r'[<>:"/\\|?*\x00-\x1f]+')
WINDOWS_RESERVED_NAMES = frozenset({
    "CON", "PRN", "AUX", "NUL",
    *(f"COM{i}" for i in range(1, 10)),
    *(f"LPT{i}" for i in range(1, 10)),
})
# 避免把临时文件夹名里的泛词误识别为中文人名
NON_NAME_WORDS = frozenset({
    "图像", "影像", "导出", "新建", "新建文件夹", "文件夹", "检查", "复查", "基线",
    "腰椎", "颈椎", "胸椎", "脊柱", "磁共振", "核磁", "平扫", "增强", "序列",
    "备份", "桌面", "下载", "数据", "测试", "未命名", "待定", "重吸收", "患者",
})

PROSPECTIVE_CUTOFF = "20241201"  # QWEN.md 口径：检查日期 >= 2024-12-01 默认归 P，此前归 R

NAMING_TEMPLATES = (
    ("code_name_date", "编号_姓名_检查日期（标准：P0001_姓名_20261128）"),
    ("name_date", "姓名_检查日期（姓名_20261128）"),
    ("pid_name_date", "PatientID_姓名_检查日期"),
    ("custom", "自定义文件夹名称"),
)


class CatalogRefreshRequired(RuntimeError):
    """The existing directory entries changed beyond what one import explains."""


def _exam_folder_names(root: Path, mod) -> set[str]:
    return {folder.name for folder in mod._exam_folders(root)}


def _indexed_exam_folder_names(root: Path, index: dict) -> set[str]:
    snapshot = index.get("exam_folder_snapshot")
    if isinstance(snapshot, list):
        return set(snapshot)

    # Older indexes have paths for visible and skipped exams but can omit duplicates.
    paths = [exam.get("exam_dir") for exam in index.get("skipped", ())]
    for patient in index.get("patients", ()):
        for exam in patient.get("exams", ()):
            paths.extend((exam.get("exam_dir"), exam.get("supplement_exam_dir")))

    folders = set()
    for raw_path in filter(None, paths):
        path = Path(raw_path)
        if not path.is_relative_to(root):
            path = path.resolve()
        if path != root and path.is_relative_to(root):
            folders.add(path.relative_to(root).parts[0])
    return folders


def _catalog_belongs_to_root(root: Path, index: dict | None, mod) -> bool:
    return bool(
        index and index.get("root") and Path(index["root"]).resolve() == root
        and index.get("catalog_version") == mod.CATALOG_VERSION and isinstance(index.get("patients"), list)
    )


def catalog_matches_exam_folders(data_root: str | Path, catalog_data: dict | None) -> bool:
    """Check the root's folder identities, including equal-size add/remove changes."""
    root = Path(data_root).resolve()
    mod = catalog.load_catalog_module()
    return (
        _catalog_belongs_to_root(root, catalog_data, mod)
        and _indexed_exam_folder_names(root, catalog_data) == _exam_folder_names(root, mod)
    )


def get_catalog_with_exam_folder_snapshot(data_root: str | Path, *, force: bool = False, progress_callback=None) -> dict:
    """Read a current reader index or rebuild it with an exact root folder snapshot."""
    root = Path(data_root).resolve()
    mod = catalog.load_catalog_module()
    cache_file = mod.cache_path_for_root(root)
    cached = mod.load_catalog(cache_file) if not force else None
    folders = _exam_folder_names(root, mod)
    if _catalog_belongs_to_root(root, cached, mod) and _indexed_exam_folder_names(root, cached) == folders:
        return cached

    for _ in range(2):
        rebuilt = mod.build_catalog(root, progress_callback=progress_callback)
        after_scan = _exam_folder_names(root, mod)
        if folders == after_scan:
            rebuilt["exam_folder_snapshot"] = sorted(after_scan)
            rebuilt["cache_path"] = mod.save_catalog(rebuilt, cache_file)
            return rebuilt
        folders = after_scan
    raise CatalogRefreshRequired("建立索引时检查目录仍在变化，请等当前文件操作结束后再刷新。")


def pinyin_initials(text: str) -> str:
    """提取中文姓名的拼音首字母（与 MainWindow 搜索口径一致），供 DICOM 拼音反查已有患者。"""
    overrides = {
        "婧": "j", "佴": "n", "潾": "l", "鎏": "l", "镪": "q", "冼": "x",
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


def sanitize_token(value: str) -> str:
    """清理用于文件夹名的单个字段，去掉非法字符并将空白折叠。"""
    cleaned = ILLEGAL_FILENAME_CHARS.sub("", str(value or "")).strip()
    cleaned = re.sub(r"\s+", " ", cleaned)
    cleaned = cleaned.strip(". ")
    return cleaned


def normalize_date8(value: str) -> str:
    digits = re.sub(r"\D", "", str(value or ""))
    if len(digits) >= 8:
        return digits[:8]
    return sanitize_token(value) or "未知日期"


def _id_root(pid: str) -> str:
    """提取就诊号主干（本院常见 `12345678-1` 与 `12345678` 同属一人）。"""
    text = str(pid or "").strip()
    if "-" in text:
        head = text.split("-", 1)[0].strip()
        if len(head) >= 6:
            return head
    return text


def _ascii_initials_from_dicom_name(dicom_name: str) -> str:
    """从空格分隔的拼音（如 'SU JUN WEN'）提取首字母 'sjw'。"""
    tokens = [t for t in re.split(r"[\s^._\-]+", str(dicom_name or "").strip()) if t and t.isascii() and t[0].isalpha()]
    if len(tokens) >= 2:
        return "".join(t[0].lower() for t in tokens)
    return ""


def _patient_search_options(patient: dict, indexed_exams: list[dict], patient_ids: list[str], confirmed_groups: dict) -> list[dict]:
    """Distinguish unconfirmed homonyms by numbered folder or PatientID root."""
    codes_by_id: dict[str, set[str]] = {}
    for exam in indexed_exams:
        id_root = _id_root(exam["patient_id"]).casefold()
        if id_root and exam["code"]:
            codes_by_id.setdefault(id_root, set()).add(exam["code"])

    exams_by_identity: dict[tuple[str, str], list[dict]] = {}
    for exam in indexed_exams:
        id_root = _id_root(exam["patient_id"]).casefold()
        confirmed = confirmed_groups.get(exam["study_uid"]) or {}
        matching_codes = codes_by_id.get(id_root) or set()
        code = exam["code"] or (next(iter(matching_codes)) if len(matching_codes) == 1 else "")
        if confirmed.get("group"):
            identity = ("confirmed", confirmed["group"])
        elif code:
            identity = ("code", code)
        elif id_root:
            identity = ("patient_id", id_root)
        else:
            identity = ("study_uid", exam["study_uid"])
        exams_by_identity.setdefault(identity, []).append(exam)

    options = []
    for (kind, key), exams in exams_by_identity.items():
        code = key if kind == "code" else next((exam["code"] for exam in exams if exam["code"]), "")
        ids = patient_ids
        if len(exams_by_identity) > 1:
            ids = list(dict.fromkeys(exam["patient_id"] for exam in exams if exam["patient_id"]))
        name = str(patient.get("patient_name") or (ids[0] if ids else "未知患者")).strip()
        options.append({
            "code": code,
            "name": name,
            "patient_ids": ids,
            "exam_count": len(exams),
            "exam_folders": [exam["folder"] for exam in exams],
            "exam_dirs": [exam["exam_dir"] for exam in exams],
            "study_uids": list(dict.fromkeys(exam["study_uid"] for exam in exams)),
            "latest_date": max(exam["study_date"] for exam in exams),
            "pinyin_initials": pinyin_initials(name),
        })
    return options


def scan_root_conventions(data_root: str | Path | None, catalog_data: dict | None = None) -> dict:
    """扫描当前数据根目录的既有文件夹编号体系、重名集合与已知患者索引。"""
    max_numbers: dict[str, int] = {"P": 0, "R": 0}
    code_width: dict[str, int] = {"P": 4, "R": 4}
    existing_folders: dict[str, str] = {}
    by_study_uid: dict[str, dict] = {}
    patients_map: dict[str, dict] = {}
    patient_search_options: list[dict] = []

    root_path = Path(data_root) if data_root else None
    confirmed_groups = {}
    if root_path and root_path.is_dir():
        groups_path = root_path / "dhv_patient_groups.json"
        if groups_path.is_file():
            confirmed_groups = json.loads(groups_path.read_text(encoding="utf-8"))
        for entry in root_path.iterdir():
            if not entry.is_dir():
                continue
            existing_folders[entry.name.lower()] = entry.name
            m = FOLDER_CODE_RE.match(entry.name)
            if m:
                prefix, digits, p_name, _date8 = m.group(1).upper(), m.group(2), m.group(3), m.group(4)
                num = int(digits)
                if num > max_numbers.get(prefix, 0):
                    max_numbers[prefix] = num
                if len(digits) > code_width.get(prefix, 4):
                    code_width[prefix] = len(digits)
                code = f"{prefix}{digits}"
                rec = patients_map.setdefault(
                    f"code:{code}",
                    {
                        "key": f"code:{code}",
                        "code": code,
                        "name": p_name,
                        "patient_ids": [],
                        "exam_count": 0,
                        "pinyin_initials": pinyin_initials(p_name),
                    },
                )
                rec["exam_count"] += 1
                if re.search(r"[\u4e00-\u9fff]", p_name) and not re.search(r"[\u4e00-\u9fff]", rec["name"]):
                    rec["name"] = p_name
                    rec["pinyin_initials"] = pinyin_initials(p_name)

    if catalog_data:
        for pat in catalog_data.get("patients") or []:
            p_name = str(pat.get("patient_name") or "").strip()
            pids = [str(x).strip() for x in (pat.get("patient_ids") or []) if str(x).strip()]
            if pat.get("patient_id") and str(pat["patient_id"]).strip() not in pids:
                pids.insert(0, str(pat["patient_id"]).strip())
            found_code = ""
            indexed_exams = []
            for ex in pat.get("exams") or []:
                for prefix in ("", "supplement_"):
                    folder = str(ex.get(f"{prefix}exam_folder") or ex.get("exam_folder") or "")
                    folder_top = folder.split("/")[0]
                    m = FOLDER_CODE_RE.match(folder_top)
                    code_here = f"{m.group(1).upper()}{m.group(2)}" if m else ""
                    suid = str(ex.get(f"{prefix}study_uid") or "").strip()
                    if code_here and not found_code and not prefix:
                        found_code = code_here
                    if suid:
                        record = {
                            "study_uid": suid,
                            "folder": folder if prefix else folder_top,
                            "exam_dir": str(ex.get(f"{prefix}exam_dir") or ""),
                            "code": code_here,
                            "name": p_name,
                            "study_date": str(ex.get(f"{prefix}study_date") or ""),
                            "patient_id": str(ex.get("patient_id") or ""),
                        }
                        by_study_uid[suid] = record
                        indexed_exams.append(record)
            patient_search_options.extend(_patient_search_options(pat, indexed_exams, pids, confirmed_groups))
            map_key = f"code:{found_code}" if found_code else f"pat:{p_name}:{pids[0] if pids else ''}"
            rec = patients_map.setdefault(
                map_key,
                {
                    "key": map_key,
                    "code": found_code,
                    "name": p_name,
                    "patient_ids": [],
                    "exam_count": int(pat.get("exam_count") or len(pat.get("exams") or ())),
                    "pinyin_initials": pinyin_initials(p_name),
                },
            )
            if p_name and (re.search(r"[\u4e00-\u9fff]", p_name) or not rec["name"]):
                rec["name"] = p_name
                rec["pinyin_initials"] = pinyin_initials(p_name)
            if found_code and not rec["code"]:
                rec["code"] = found_code
            rec["exam_count"] = max(rec["exam_count"], int(pat.get("exam_count") or len(pat.get("exams") or ())))
            for pid in pids:
                if pid not in rec["patient_ids"]:
                    rec["patient_ids"].append(pid)

    patients_list = sorted(
        patients_map.values(),
        key=lambda r: (not bool(r["code"]), r["code"], r["name"]),
    )
    return {
        "max_numbers": max_numbers,
        "code_width": code_width,
        "existing_folders": existing_folders,
        "by_study_uid": by_study_uid,
        "patients": patients_list,
        "patient_search_options": sorted(patient_search_options, key=lambda p: (p["name"], not p["code"], p["code"])),
    }


def next_patient_code(conventions: dict, study_date: str = "", prefix: str = "") -> str:
    """按项目规则生成下一个新患者编号（>=2024-12-01 默认 Pxxxx，此前默认 Rxxxx）。"""
    chosen = (prefix or "").strip().upper()
    if not chosen:
        date8 = normalize_date8(study_date)
        chosen = "P" if (len(date8) == 8 and date8.isdigit() and date8 >= PROSPECTIVE_CUTOFF) else "R"
    nxt = int(conventions.get("max_numbers", {}).get(chosen, 0)) + 1
    width = max(4, int(conventions.get("code_width", {}).get(chosen, 4)))
    return f"{chosen}{nxt:0{width}d}"


def build_target_folder_name(
    template: str,
    *,
    code: str = "",
    name: str = "",
    patient_id: str = "",
    study_date: str = "",
    custom_name: str = "",
    existing_folders: dict[str, str] | None = None,
    current_folder_name: str = "",
) -> str:
    """根据所选命名模板生成安全的目标检查文件夹名，并在重名时自动追加 -2、-3。"""
    if template == "custom":
        base = sanitize_token(custom_name)
    else:
        c = sanitize_token(code).replace("_", "-")
        n = sanitize_token(name).replace("_", " ")
        pid = sanitize_token(patient_id).replace("_", "-")
        d8 = normalize_date8(study_date)
        if template == "name_date":
            parts = [p for p in (n or pid or "未知患者", d8) if p]
        elif template == "pid_name_date":
            parts = [p for p in (pid, n or "未知患者", d8) if p]
        else:  # "code_name_date"
            parts = [p for p in (c, n or pid or "未知患者", d8) if p]
        base = "_".join(parts)

    if not base or base.upper() in WINDOWS_RESERVED_NAMES:
        base = f"DICOM_{normalize_date8(study_date)}"

    existing = existing_folders or {}
    cur_lower = (current_folder_name or "").strip().lower()
    candidate = base
    suffix = 2
    while candidate.lower() in existing and candidate.lower() != cur_lower:
        candidate = f"{base}-{suffix}"
        suffix += 1
    return candidate


def _clean_guessed_cn_name(candidate: str) -> str:
    text = str(candidate or "").strip()
    if not text or text in NON_NAME_WORDS:
        return ""
    if any(w in text for w in ("腰椎", "颈椎", "胸椎", "磁共振", "核磁", "文件夹", "检查", "序列")):
        return ""
    return text


def _summarize_roles(roles: dict, total_series: int, total_files: int) -> tuple[str, bool]:
    parts = []
    sag = roles.get("sagittal")
    ax = roles.get("axial")
    if sag:
        tag = "增强矢状位" if sag.get("is_contrast") else ("矢状T1" if sag.get("is_t1") else "矢状T2")
        parts.append(f"★{tag}: {sag.get('series_description') or '未命名'} ({sag.get('n_files', 0)}层)")
    if ax:
        tag = "增强轴位" if ax.get("is_contrast") else "轴位T2"
        parts.append(f"★{tag}: {ax.get('series_description') or '未命名'} ({ax.get('n_files', 0)}层)")
    extras = []
    if roles.get("sagittal_t2_fs"):
        extras.append("T2压脂")
    if roles.get("sagittal_t1"):
        extras.append("T1相")
    if roles.get("has_contrast"):
        extras.append("增强+C")
    head = f"共 {total_series} 个序列 / {total_files} 张切片"
    has_spine_mri = bool(sag or ax)
    if parts:
        detail = " · ".join(parts)
        if extras:
            detail += f" · 另含 {'/'.join(extras)}"
        return f"{head} — {detail}", True
    return f"{head} — 未识别到标准腰椎 MRI 原始序列（仍可导入并在「全部序列」中查看）", has_spine_mri


def inspect_exam_folder(
    src_dir: str | Path,
    *,
    data_root: str | Path | None = None,
    catalog_data: dict | None = None,
) -> dict:
    """扫描待导入文件夹，返回自动识别结果、已有患者匹配建议与默认重命名方案。"""
    src_path = Path(src_dir).resolve()
    if not src_path.is_dir():
        raise FileNotFoundError(f"文件夹不存在：{src_path}")

    mod = catalog.load_catalog_module()
    series_rows = []
    for sdir in mod.iter_series_dirs(src_path):
        header = mod.read_series_header(sdir)
        if header:
            series_rows.append(header)

    if not series_rows:
        raise ValueError("所选文件夹（含子目录）内未检测到可读取的 DICOM 影像文件（.dcm）。")

    root_resolved = Path(data_root).resolve() if data_root and Path(data_root).exists() else (
        Path(data_root) if data_root else None
    )
    if root_resolved and root_resolved.is_dir() and not catalog_matches_exam_folders(root_resolved, catalog_data):
        catalog_data = get_catalog_with_exam_folder_snapshot(root_resolved)
    conventions = scan_root_conventions(root_resolved, catalog_data)
    inside_data_root = bool(root_resolved and src_path.parent == root_resolved)

    # StudyInfo.dat 中文名提取（区分真 StudyInfo.dat 与普通文件夹名猜测）
    studyinfo_file = src_path / "StudyInfo.dat"
    studyinfo = mod.parse_studyinfo_dat(src_path)
    folder_code_match = FOLDER_CODE_RE.match(src_path.name)
    existing_folder_code = (
        f"{folder_code_match.group(1).upper()}{folder_code_match.group(2)}"
        if folder_code_match else ""
    )
    if studyinfo_file.is_file():
        name_cn = _clean_guessed_cn_name(studyinfo.get("patient_name_cn") or "")
    else:
        name_cn = _clean_guessed_cn_name(mod.name_from_folder(src_path))

    roles = mod.select_exam_roles(series_rows, compute_coronal=False)
    winning_study_uid = roles.get("study_uid") or ""
    first = max(
        series_rows,
        key=lambda row: (
            bool(winning_study_uid and row.get("study_uid") == winning_study_uid),
            bool(row.get("patient_id") and row.get("patient_name")),
            row.get("modality") == "MR",
            sum(bool(row.get(k)) for k in ("patient_id", "patient_name", "study_date", "study_uid", "patient_sex")),
        ),
    )

    dicom_name = names.fix_patient_name(first.get("patient_name") or "")
    dicom_pid = names.clean_text(first.get("patient_id") or "")
    patient_id = studyinfo.get("patient_id") or dicom_pid
    sex = studyinfo.get("sex") or names.clean_text(first.get("patient_sex") or "")
    study_date = normalize_date8(first.get("study_date") or "")
    study_uid = winning_study_uid or names.clean_text(first.get("study_uid") or "")

    distinct_dicom_names = sorted({
        names.fix_patient_name(r.get("patient_name") or "")
        for r in series_rows
        if names.fix_patient_name(r.get("patient_name") or "")
    })
    distinct_dates = sorted({
        normalize_date8(r.get("study_date") or "")
        for r in series_rows
        if r.get("study_date")
    })
    patient_id_roots = {_id_root(r.get("patient_id") or "").casefold() for r in series_rows} - {""}
    distinct_study_uids = {str(r["study_uid"]).strip() for r in series_rows if r.get("study_uid")}
    mixed_patient_or_study = any(len(values) > 1 for values in (
        distinct_dicom_names, distinct_dates, patient_id_roots, distinct_study_uids,
    ))
    total_files = sum(int(r.get("n_files") or 0) for r in series_rows)
    roles_text, has_spine_mri = _summarize_roles(roles, len(series_rows), total_files)

    # 检查同 StudyInstanceUID 是否已在数据根目录中
    duplicate_info = None
    if study_uid and study_uid in conventions["by_study_uid"]:
        hit = conventions["by_study_uid"][study_uid]
        hit_dir = Path(hit["exam_dir"]).resolve() if hit.get("exam_dir") and Path(hit["exam_dir"]).exists() else None
        if hit_dir != src_path:
            duplicate_info = hit

    # 在已有患者中智能匹配（优先级：PatientID -> 中文姓名 -> 拼音首字母候选）
    matched_patient = None
    match_reason = ""
    candidates = []
    target_roots = {_id_root(pid) for pid in (dicom_pid, patient_id) if _id_root(pid)}
    cn_query = name_cn or (dicom_name if re.search(r"[\u4e00-\u9fff]", dicom_name) else "")
    ascii_init = _ascii_initials_from_dicom_name(dicom_name)

    for pat in conventions["patients"]:
        pat_roots = {_id_root(p) for p in pat.get("patient_ids", []) if _id_root(p)}
        if target_roots and (target_roots & pat_roots):
            matched_patient = pat
            match_reason = f"PatientID ({dicom_pid or patient_id}) 匹配库内已有患者"
            candidates.insert(0, pat)
            break

    if matched_patient is None and cn_query:
        for pat in conventions["patients"]:
            if pat["name"] == cn_query:
                matched_patient = pat
                match_reason = f"中文姓名「{cn_query}」匹配库内已有患者"
                candidates.insert(0, pat)
                break

    for pat in conventions["patients"]:
        if pat in candidates:
            continue
        if cn_query and pat["name"] == cn_query:
            candidates.append(pat)
        elif ascii_init and pat.get("pinyin_initials") == ascii_init:
            candidates.append(pat)

    if matched_patient is not None:
        suggested_code = existing_folder_code or matched_patient.get("code") or next_patient_code(conventions, study_date)
        suggested_name = matched_patient.get("name") or cn_query or dicom_name
    else:
        suggested_code = existing_folder_code or next_patient_code(conventions, study_date)
        suggested_name = cn_query or dicom_name or patient_id or src_path.name

    default_mode = "rename" if inside_data_root else "copy"
    current_folder_name = src_path.name if inside_data_root else ""
    suggested_folder = build_target_folder_name(
        "code_name_date",
        code=suggested_code,
        name=suggested_name,
        patient_id=dicom_pid or patient_id,
        study_date=study_date,
        existing_folders=conventions["existing_folders"],
        current_folder_name=current_folder_name,
    )

    return {
        "source_dir": str(src_path),
        "source_name": src_path.name,
        "inside_data_root": inside_data_root,
        "dicom_name": dicom_name,
        "studyinfo_name_cn": name_cn,
        "has_studyinfo_file": studyinfo_file.is_file(),
        "patient_id": patient_id,
        "dicom_patient_id": dicom_pid,
        "sex": sex,
        "study_date": study_date,
        "study_date_display": mod.format_study_date(study_date),
        "study_uid": study_uid,
        "series_count": len(series_rows),
        "file_count": total_files,
        "roles_summary": roles_text,
        "has_spine_mri": has_spine_mri,
        "distinct_dicom_names": distinct_dicom_names,
        "distinct_dates": distinct_dates,
        "mixed_patient_or_study": mixed_patient_or_study,
        "duplicate_info": duplicate_info,
        "matched_patient": matched_patient,
        "match_reason": match_reason,
        "candidates": candidates[:20],
        "conventions": conventions,
        "suggested_code": suggested_code,
        "suggested_name": suggested_name,
        "suggested_folder": suggested_folder,
        "default_mode": default_mode,
    }


def _record_confirmed_name_if_needed(root_path: Path, study_uid: str, target_name: str, patient_name: str) -> None:
    """若目标文件夹名中无法直接由 name_from_folder 提取出该患者姓名（例如无中文或超长姓名），
    写入 dhv_patient_names.json 以确保目录树显示与用户确认的姓名一致。"""
    if not study_uid or not patient_name:
        return
    mod = catalog.load_catalog_module()
    extracted = mod.name_from_folder(root_path / target_name)
    if extracted == patient_name:
        return
    names_path = root_path / "dhv_patient_names.json"
    try:
        data = json.loads(names_path.read_text(encoding="utf-8")) if names_path.is_file() else {}
        if not isinstance(data, dict):
            data = {}
    except Exception:
        data = {}
    if data.get(study_uid) != patient_name:
        data[study_uid] = patient_name
        names_path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _append_audit_csv(root_path: Path, row: dict) -> None:
    csv_path = root_path / "文件夹导入改名记录.csv"
    write_header = not csv_path.is_file()
    fields = [
        "时间", "操作方式", "原路径", "新文件夹名", "患者编号", "患者姓名",
        "DICOM姓名", "PatientID", "检查日期", "StudyInstanceUID", "序列数", "切片数",
    ]
    with csv_path.open("a", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        if write_header:
            writer.writeheader()
        writer.writerow(row)


def _prepare_patient_assignment(groups_path: Path, inspection: dict, patient: dict) -> dict | None:
    study_uids = set(patient["study_uids"])
    groups = json.loads(groups_path.read_text(encoding="utf-8")) if groups_path.is_file() else {}
    if not isinstance(groups, dict):
        raise ValueError("已有患者归属文件格式无效，无法保存这次归属。")
    entries = [groups[uid] for uid in study_uids if uid in groups]
    if any(not isinstance(entry, dict) or not isinstance(entry.get("group"), str) or not entry["group"] for entry in entries):
        raise ValueError("所选患者的归属记录格式无效，无法保存这次归属。")
    assigned_groups = {entry["group"] for entry in entries}
    if patient.get("retain_confirmed_group") and not assigned_groups:
        return None

    study_uid = str(inspection.get("study_uid") or "").strip()
    if not study_uid:
        raise ValueError("该检查缺少 StudyInstanceUID，无法确认患者归属。")
    if inspection.get("mixed_patient_or_study"):
        raise ValueError("该文件夹内的 DICOM 姓名、PatientID、检查日期或 StudyInstanceUID 存在冲突。请拆分为单次检查后再指定患者。")
    if inspection.get("duplicate_info") and study_uid not in study_uids:
        raise ValueError("这次检查的 StudyInstanceUID 已归入其他患者。请先核对已有检查。")
    if len(assigned_groups) > 1:
        raise ValueError("所选患者的检查归属已更新，请关闭此窗口后重新选择。")
    source_entry = groups.get(study_uid) or {}
    if not isinstance(source_entry, dict):
        raise ValueError("待导入检查的归属记录格式无效，无法保存这次归属。")
    current_group = source_entry.get("group")
    if current_group and current_group not in assigned_groups and not inspection.get("inside_data_root"):
        raise ValueError("这次检查已归入其他患者。请重新打开导入窗口并核对。")
    group_id = next(iter(assigned_groups)) if assigned_groups else f"import-{uuid.uuid4().hex}"
    assignment = {"group": group_id, "display_name": patient["name"]}
    groups.update(dict.fromkeys(study_uids | {study_uid}, assignment))
    return groups


def _replace_patient_assignments(groups_path: Path, groups: dict) -> None:
    handle = tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=groups_path.parent, delete=False)
    staged = Path(handle.name)
    try:
        with handle:
            json.dump(groups, handle, ensure_ascii=False, indent=2, sort_keys=True)
            handle.write("\n")
        os.replace(staged, groups_path)
    finally:
        staged.unlink(missing_ok=True)


def execute_exam_import(
    inspection: dict,
    *,
    data_root: str | Path,
    target_folder_name: str,
    mode: str = "copy",
    patient_code: str = "",
    patient_name: str = "",
    study_date: str = "",
    existing_patient: dict | None = None,
) -> dict:
    """安全执行检查文件夹的复制、移动或原地重命名，并写入可追溯的改名记录。"""
    if mode not in ("copy", "move", "rename"):
        raise ValueError(f"不支持的导入方式：{mode}")

    src_path = Path(inspection["source_dir"]).resolve()
    if not src_path.is_dir():
        raise FileNotFoundError(f"源文件夹不存在：{src_path}")

    root_path = Path(data_root)
    root_path.mkdir(parents=True, exist_ok=True)
    root_resolved = root_path.resolve()

    if src_path == root_resolved or root_resolved in src_path.parents and mode != "rename" and src_path.parent == root_resolved:
        mode = "rename"
    if src_path in root_resolved.parents:
        raise ValueError("不能把包含当前数据根目录的上级目录导入进自身。")

    clean_folder = sanitize_token(target_folder_name)
    if not clean_folder or clean_folder in {".", ".."} or clean_folder.upper() in WINDOWS_RESERVED_NAMES:
        raise ValueError(f"目标文件夹名称无效：{target_folder_name!r}")

    dest_path = root_resolved / clean_folder
    same_path = src_path == dest_path
    if dest_path.exists() and not (same_path and mode == "rename"):
        raise FileExistsError(f"目标文件夹已存在，未覆盖任何文件：{dest_path}")

    groups_path = root_resolved / "dhv_patient_groups.json"
    if existing_patient:
        _prepare_patient_assignment(groups_path, inspection, existing_patient)

    if same_path and mode == "rename":
        action_label = "原地保持"
    elif mode == "rename":
        if src_path.parent != root_resolved:
            raise ValueError("原地重命名仅适用于已位于数据根目录下的检查文件夹。")
        os.rename(src_path, dest_path)
        action_label = "原地重命名"
    elif mode == "move":
        shutil.move(str(src_path), str(dest_path))
        action_label = "移动并重命名"
    else:
        staging = root_resolved / f".importing_{clean_folder}_{os.getpid()}"
        if staging.exists():
            shutil.rmtree(staging, ignore_errors=True)
        try:
            shutil.copytree(src_path, staging)
            os.rename(staging, dest_path)
        except Exception:
            if staging.exists():
                shutil.rmtree(staging, ignore_errors=True)
            raise
        action_label = "复制并重命名"

    final_name = sanitize_token(patient_name)
    study_uid = str(inspection.get("study_uid") or "")
    grouped = False
    if existing_patient:
        try:
            with exclusive_file_lock(root_resolved / ".dhv-patient-groups.lock"):
                updated_groups = _prepare_patient_assignment(groups_path, inspection, existing_patient)
                if updated_groups is not None:
                    _replace_patient_assignments(groups_path, updated_groups)
                    grouped = True
        except (OSError, ValueError):
            if not grouped and not same_path:
                if mode == "copy":
                    shutil.rmtree(dest_path)
                else:
                    shutil.move(str(dest_path), str(src_path))
            raise
    if not grouped:
        _record_confirmed_name_if_needed(root_resolved, study_uid, clean_folder, final_name)
    try:
        _append_audit_csv(
            root_resolved,
            {
                "时间": dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "操作方式": action_label,
                "原路径": str(src_path),
                "新文件夹名": clean_folder,
                "患者编号": sanitize_token(patient_code),
                "患者姓名": final_name,
                "DICOM姓名": inspection.get("dicom_name", ""),
                "PatientID": inspection.get("dicom_patient_id") or inspection.get("patient_id", ""),
                "检查日期": normalize_date8(study_date or inspection.get("study_date", "")),
                "StudyInstanceUID": study_uid,
                "序列数": inspection.get("series_count", 0),
                "切片数": inspection.get("file_count", 0),
            },
        )
    except OSError:
        # 审计表若正在被 Excel 打开锁定，不阻断已经完成的影像导入
        pass

    return {
        "target_dir": str(dest_path),
        "target_folder": clean_folder,
        "old_dir": str(src_path) if mode in ("rename", "move") else "",
        "mode": mode,
        "action_label": action_label,
        "study_uid": study_uid,
        "patient_name": final_name,
        "patient_code": sanitize_token(patient_code),
    }


def refresh_catalog_for_single_exam(
    data_root: str | Path,
    current_catalog: dict | None,
    *,
    target_dir: str | Path,
    old_dir: str | Path = "",
) -> dict:
    """增量更新内存与磁盘缓存中的患者目录索引（仅重扫受影响的单个患者的检查文件夹，耗时 <0.2s）。"""
    root_path = Path(data_root).resolve()
    mod = catalog.load_catalog_module()
    if not _catalog_belongs_to_root(root_path, current_catalog, mod):
        return get_catalog_with_exam_folder_snapshot(root_path, force=True)

    target_path = Path(target_dir).resolve()
    old_path = Path(old_dir).resolve() if old_dir else None
    target_resolved = str(target_path)
    old_resolved = str(old_path) if old_path is not None else ""
    expected_folders = _indexed_exam_folder_names(root_path, current_catalog)
    if old_path is not None and old_path.parent == root_path:
        expected_folders.discard(old_path.name)
    if target_path != root_path and target_path.is_relative_to(root_path):
        expected_folders.add(target_path.relative_to(root_path).parts[0])
    if _exam_folder_names(root_path, mod) != expected_folders:
        raise CatalogRefreshRequired("已有检查目录发生其他增删，需要重新建立索引。")

    # 先用临时单目录扫描拿到本次导入检查的分组身份，再把受影响的同一患者全部检查目录一并重算
    with_dirs = {Path(target_resolved)}
    kept_patients = []

    names_path = root_path / "dhv_patient_names.json"
    confirmed_names = json.loads(names_path.read_text(encoding="utf-8")) if names_path.is_file() else {}
    groups_path = root_path / "dhv_patient_groups.json"
    confirmed_groups = json.loads(groups_path.read_text(encoding="utf-8")) if groups_path.is_file() else {}

    def _scan_dirs_to_patients(exam_dirs: list[Path]) -> list[dict]:
        """复用 dicom_catalog.build_catalog 完全一致的单组聚合口径，只针对给定的少量检查文件夹。"""
        # 用临时目录软链不可跨盘，因此直接调用 mod 的公开函数拼装，保持 100% 同构
        patients_local: dict = {}
        for ex_dir in sorted(exam_dirs, key=lambda p: p.name):
            if not ex_dir.is_dir():
                continue
            s_rows = []
            for sdir in mod.iter_series_dirs(ex_dir):
                hdr = mod.read_series_header(sdir)
                if hdr:
                    s_rows.append(hdr)
            if not s_rows:
                continue
            sinfo = mod.parse_studyinfo_dat(ex_dir)
            rows_by_study: dict[str, list[dict]] = {}
            for r in s_rows:
                rows_by_study.setdefault(r.get("study_uid") or "__single__", []).append(r)
            distinct_dates = {(r.get("study_date") or "") for r in s_rows if r.get("study_date")}
            study_groups = list(rows_by_study.values()) if (len(rows_by_study) > 1 and len(distinct_dates) > 1) else [s_rows]

            for g_rows in study_groups:
                roles = mod.select_exam_roles(g_rows, compute_coronal=False)
                sagittal, axial = roles["sagittal"], roles["axial"]
                w_uid = roles["study_uid"]
                first = max(g_rows, key=lambda row: (
                    bool(w_uid and row.get("study_uid") == w_uid),
                    bool(row.get("patient_id") and row.get("patient_name")),
                    row.get("modality") == "MR",
                    sum(bool(row.get(k)) for k in ("patient_id", "patient_name", "study_date", "study_uid", "patient_sex")),
                ))
                pid = sinfo.get("patient_id") or first.get("patient_id") or ex_dir.name
                name_cn = sinfo.get("patient_name_cn") or ""
                d_name = first.get("patient_name") or ""
                p_name = name_cn or d_name or pid
                sex = sinfo.get("sex") or first.get("patient_sex") or ""
                s_date = first.get("study_date") or ""
                s_uid = w_uid or first.get("study_uid") or f"{pid}-{s_date}-{ex_dir.name}"
                c_name = confirmed_names.get(s_uid) or next(
                    (confirmed_names[r["study_uid"]] for r in g_rows if r.get("study_uid") in confirmed_names), None
                )
                if c_name:
                    p_name = str(c_name)
                g_key = mod.patient_group_key(name_cn, d_name, pid)
                c_group = confirmed_groups.get(s_uid) or next(
                    (confirmed_groups[r["study_uid"]] for r in g_rows if r.get("study_uid") in confirmed_groups), None
                )
                if c_group:
                    g_key = ("confirmed", c_group["group"])
                    p_name = c_group.get("display_name") or p_name

                phys_dirs = {mod.split_series_ref(r["series_dir"])[0] for r in g_rows}
                actual_dir = next(iter(phys_dirs)) if len(study_groups) > 1 and len(phys_dirs) == 1 else ex_dir
                folder_label = f"{ex_dir.name}/{actual_dir.name}" if actual_dir != ex_dir else ex_dir.name
                exam = {
                    "exam_dir": str(actual_dir),
                    "exam_folder": folder_label,
                    "patient_id": pid,
                    "study_date": s_date,
                    "study_date_display": mod.format_study_date(s_date),
                    "study_uid": s_uid,
                    "sagittal": mod._thin_series(sagittal) if sagittal else None,
                    "axial": mod._thin_series(axial) if axial else None,
                    "sagittal_t2_fs": mod._thin_series(roles.get("sagittal_t2_fs")),
                    "sagittal_t1": mod._thin_series(roles.get("sagittal_t1")),
                    "sagittal_t1_fs": mod._thin_series(roles.get("sagittal_t1_fs")),
                    "ce_sagittal": mod._thin_series(roles.get("ce_sagittal")),
                    "ce_axial": mod._thin_series(roles.get("ce_axial")),
                    "ce_coronal": mod._thin_series(roles.get("ce_coronal")),
                    "has_plain_t2": bool(roles.get("has_plain_t2")),
                    "has_contrast": bool(roles.get("has_contrast")),
                    "series_count": len(g_rows),
                }
                bucket = patients_local.setdefault(
                    g_key,
                    {"patient_id": pid, "patient_ids": [], "patient_name": p_name, "sex": sex, "exams": []},
                )
                if pid and pid not in bucket["patient_ids"]:
                    bucket["patient_ids"].append(pid)
                if c_group:
                    bucket["patient_name"] = p_name
                elif c_name:
                    bucket["patient_name"] = str(c_name)
                elif name_cn and re.search(r"[\u4e00-\u9fff]", name_cn):
                    bucket["patient_name"] = name_cn
                elif p_name and not re.search(r"[\u4e00-\u9fff]", bucket.get("patient_name") or ""):
                    bucket["patient_name"] = p_name
                if sex and not bucket["sex"]:
                    bucket["sex"] = sex
                if not any(
                    ex.get("study_uid") == s_uid or (ex.get("study_date") == s_date and ex.get("exam_folder") == folder_label)
                    for ex in bucket["exams"]
                ):
                    bucket["exams"].append(exam)

        result_patients = list(patients_local.values())
        for patient in result_patients:
            patient["exams"].sort(key=lambda ex: (not bool(ex.get("study_date")), ex.get("study_date") or "", ex.get("exam_dir") or ""))
            raw_exams = patient["exams"]
            merged_exams = []
            supp_count = 0
            idx = 0
            while idx < len(raw_exams):
                cur = raw_exams[idx]
                if idx + 1 < len(raw_exams) and cur.get("has_plain_t2") and not cur.get("has_contrast"):
                    nxt = raw_exams[idx + 1]
                    if nxt.get("has_contrast") and not nxt.get("has_plain_t2"):
                        d1 = mod._parse_study_date(cur.get("study_date") or "")
                        d2 = mod._parse_study_date(nxt.get("study_date") or "")
                        if d1 is not None and d2 is not None and 0 <= (d2 - d1).days <= mod.SUPPLEMENT_CE_MAX_DAYS:
                            delta_days = (d2 - d1).days
                            ce_fmt = mod.format_study_date(nxt.get("study_date") or "")
                            ce_short = ce_fmt[5:] if len(ce_fmt) == 10 else ce_fmt
                            cur["study_date_display"] = f"{cur['study_date_display']} (+{ce_short}补充增强)"
                            cur["supplement_exam_dir"] = nxt["exam_dir"]
                            cur["supplement_exam_folder"] = nxt["exam_folder"]
                            cur["supplement_study_date"] = nxt["study_date"]
                            cur["supplement_study_uid"] = nxt["study_uid"]
                            cur["supplement_days"] = delta_days
                            cur["has_contrast"] = True
                            for ce_key, fb_key in (("ce_sagittal", "sagittal"), ("ce_axial", "axial"), ("ce_coronal", "coronal")):
                                chosen = nxt.get(ce_key) or nxt.get(fb_key)
                                if chosen and not cur.get(ce_key):
                                    cp = dict(chosen)
                                    cp["is_supplement"] = True
                                    cp["supplement_study_date"] = nxt["study_date"]
                                    cur[ce_key] = cp
                            if not cur.get("sagittal_t1") and nxt.get("sagittal_t1"):
                                cp = dict(nxt["sagittal_t1"])
                                cp["is_supplement"] = True
                                cp["supplement_study_date"] = nxt["study_date"]
                                cur["sagittal_t1"] = cp
                            elif nxt.get("sagittal_t1") and not cur.get("sagittal_t1_fs"):
                                cp = dict(nxt["sagittal_t1"])
                                cp["is_supplement"] = True
                                cp["supplement_study_date"] = nxt["study_date"]
                                cur["sagittal_t1_fs"] = cp
                            cur["series_count"] = int(cur.get("series_count") or 0) + int(nxt.get("series_count") or 0)
                            merged_exams.append(cur)
                            supp_count += 1
                            idx += 2
                            continue
                if cur.get("has_contrast") and not cur.get("has_plain_t2"):
                    cur["study_date_display"] = f"{cur['study_date_display']} (单独增强)"
                merged_exams.append(cur)
                idx += 1
            patient["exams"] = merged_exams
            patient["exam_count"] = len(merged_exams)
            patient["raw_exam_count"] = len(raw_exams)
            patient["supplement_ce_count"] = supp_count
            ids = patient.get("patient_ids") or ([patient.get("patient_id")] if patient.get("patient_id") else [])
            patient["patient_id"] = ids[0] if ids else patient.get("patient_id") or ""
            id_hint = ids[0] if len(ids) == 1 else f"{len(ids)}个ID"
            if supp_count > 0:
                count_label = "1次复查/含补充增强" if len(merged_exams) == 1 else f"{len(merged_exams)}次/含补充增强"
            else:
                count_label = f"{patient['exam_count']}次"
            patient["display_name"] = f"{patient['patient_name']}  ({count_label}, {id_hint})"
        return result_patients

    probe_patients = _scan_dirs_to_patients([Path(target_resolved)])
    probe_names = {p["patient_name"] for p in probe_patients if p.get("patient_name")}
    probe_ids = {pid for p in probe_patients for pid in (p.get("patient_ids") or []) if pid}

    def _confirmed_group_ids(patient):
        return {
            confirmed_groups[uid]["group"]
            for exam in patient.get("exams", ())
            for uid in (exam.get("study_uid"), exam.get("supplement_study_uid"))
            if uid in confirmed_groups
        }

    probe_group_ids = set().union(*(_confirmed_group_ids(pat) for pat in probe_patients))
    for pat in current_catalog.get("patients") or []:
        pat_dirs = set()
        touches_old_or_new = False
        for ex in pat.get("exams") or []:
            for k in ("exam_dir", "supplement_exam_dir"):
                raw_d = ex.get(k)
                if not raw_d:
                    continue
                resolved_d = str(Path(raw_d).resolve()) if Path(raw_d).exists() else str(Path(raw_d))
                if resolved_d in {target_resolved, old_resolved}:
                    touches_old_or_new = True
                elif Path(raw_d).is_dir():
                    # 若原本是嵌套子目录，顶层检查目录是 root_path 的直接子目录
                    p = Path(raw_d).resolve()
                    top = p if p.parent == root_path else (
                        next((anc for anc in p.parents if anc.parent == root_path), p)
                    )
                    pat_dirs.add(top)

        same_identity = (
            bool(pat.get("patient_name") and pat["patient_name"] in probe_names)
            or bool(set(pat.get("patient_ids") or []) & probe_ids)
            or bool(probe_group_ids and (_confirmed_group_ids(pat) & probe_group_ids))
        )
        if touches_old_or_new or same_identity:
            with_dirs.update(pat_dirs)
        else:
            kept_patients.append(pat)

    rebuilt_patients = _scan_dirs_to_patients(list(with_dirs))
    all_patients = kept_patients + rebuilt_patients
    all_patients.sort(key=lambda p: (p.get("patient_name") or "", p.get("patient_id") or ""))

    if _exam_folder_names(root_path, mod) != expected_folders:
        raise CatalogRefreshRequired("患者索引更新期间检查目录发生变化，需要重新建立索引。")
    updated = {
        "root": str(root_path),
        "catalog_version": mod.CATALOG_VERSION,
        "generated_at": dt.datetime.now().isoformat(timespec="seconds"),
        "exam_folder_count": len(expected_folders),
        "exam_folder_snapshot": sorted(expected_folders),
        "patient_count": len(all_patients),
        "skipped": [
            s for s in (current_catalog.get("skipped") or [])
            if str(s.get("exam_dir") or "") not in {target_resolved, old_resolved}
        ],
        "patients": all_patients,
    }
    cache_file = mod.cache_path_for_root(root_path)
    updated["cache_path"] = mod.save_catalog(updated, cache_file)
    return updated
