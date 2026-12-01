# -*- coding: utf-8 -*-
"""MONAI Label 预标注回流核心逻辑（图形界面与命令行共用同一份实现）。

用途：把 MONAI Label（或任何外部分割服务）产出的标签 nii.gz 回流到 Spinodyne
独立 AI 缓存库，使其像 Spinodyne 推理结果一样出现在阅片器的 AI 标注叠加层中，
供医生修订后再「记入结果表」定稿。

设计原则（与 AGENT_配置指南.md 的安全红线一致）：
1. 原始 DICOM 源目录全程只读：只读取序列头与像素，绝不向 data_root 写入。
2. 回流结果一律落在独立 AI 缓存库（`_spinodyne_cache`），与医生正式测量目录及
   Excel 总表物理隔离。训练集准入仍以医生定稿（status=measured）为唯一真相源，
   本模块不写、也无法写测量记录。
3. 掩码按物理坐标对齐回原始切片网格；几何是否精确匹配由 `SpinodyneCache.store()`
   如实记录在 `ai_meta.json` 的 `grid_exact_match` 字段，不做隐藏的重采样掩盖。

两阶段 API：
- `plan_import()` 只读标签文件与序列头，**不载入 DICOM 像素**，用于秒级预览；
- `execute_import()` 才真正载入体数据、校验序列资格并写入缓存。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
import csv
import hashlib
import json
from pathlib import Path
import re
import tempfile

import numpy as np
import SimpleITK as sitk

from . import catalog
from .exam_series import is_original_sagittal_t2
from .load import load_series
from .spinodyne import (
    SpinodyneCache,
    normalize_level,
    read_nii_ascii_safe,
    write_nii_ascii_safe,
)

CASE_HASH_RE = re.compile(r"case_([0-9a-fA-F]{6,32})")
NNUNET_CASE_RE = re.compile(r"(LDH_\d{4})", re.IGNORECASE)

STATUS_LABELS = {
    "ready": "可导入",
    "cached": "已有缓存",
    "empty": "标签为空",
    "unresolved": "匹配不到序列",
    "error": "标签读取失败",
    "ineligible": "非原始矢状 T2",
    "imported": "已导入",
    "failed": "导入失败",
}


@dataclass
class PlanItem:
    """一个待回流标签的解析结果（预览阶段，不含 DICOM 像素）。"""

    label_path: Path
    status: str
    note: str = ""
    series_key: str = ""
    series_dir: str = ""
    how: str = ""
    level: str = ""
    voxels: int = 0
    volume_mm3: float | None = None

    @property
    def status_label(self) -> str:
        return STATUS_LABELS.get(self.status, self.status)

    @property
    def series_folder(self) -> str:
        return Path(self.series_dir).name if self.series_dir else ""


@dataclass
class ImportSummary:
    items: list[PlanItem] = field(default_factory=list)

    def count(self, status: str) -> int:
        return sum(1 for item in self.items if item.status == status)

    @property
    def imported(self) -> int:
        return self.count("imported")

    @property
    def failed(self) -> int:
        return self.count("failed") + self.count("error") + self.count("unresolved")


def series_key_from_uids(study_uid: str, series_uid: str) -> str:
    """与 spinodyne.series_cache_key / training_dataset._series_key 完全一致的键算法。"""
    if not study_uid or not series_uid:
        raise ValueError("缺少 study_uid 或 series_uid")
    return hashlib.sha256(f"{study_uid}\n{series_uid}".encode("utf-8")).hexdigest()[:32]


def list_label_files(labels_dir, *, recursive: bool = False) -> list[Path]:
    pattern = "**/*.nii.gz" if recursive else "*.nii.gz"
    return sorted(p for p in Path(labels_dir).glob(pattern) if p.is_file())


def build_series_index(data_root, *, sagittal_only: bool = True, catalog_data=None,
                       progress=None) -> dict[str, str]:
    """扫描目录索引，返回 series_key -> series_dir（只读序列首张切片头，不读像素）。"""
    report = progress or (lambda _done, _total, _name: None)
    data = catalog_data if catalog_data is not None else catalog.get_catalog(data_root)
    module = catalog.load_catalog_module()
    exams: list[str] = []
    for patient in data.get("patients") or []:
        for exam in patient.get("exams") or []:
            if exam.get("exam_dir"):
                exams.append(exam["exam_dir"])
    index: dict[str, str] = {}
    total = len(exams)
    for done, exam_dir in enumerate(exams, start=1):
        report(done, total, Path(exam_dir).name)
        for series_dir in module.iter_series_dirs(Path(exam_dir)):
            header = catalog.read_series_header(series_dir)
            if not header:
                continue
            if sagittal_only and header.get("plane") != "sagittal":
                continue
            try:
                key = series_key_from_uids(
                    header.get("study_uid", ""), header.get("series_uid", ""),
                )
            except ValueError:
                continue
            index.setdefault(key, header["series_dir"])
    return index


def load_case_id_map(state_path) -> dict[str, str]:
    """读 .dataset_sync_state.json，返回 nnU-Net case_id -> series_key。"""
    raw = json.loads(Path(state_path).read_text(encoding="utf-8"))
    mapping = raw.get("case_id_by_series")
    if not isinstance(mapping, dict):
        raise ValueError(f"状态文件缺少 case_id_by_series：{state_path}")
    return {str(case_id).upper(): str(s_key) for s_key, case_id in mapping.items()}


def load_manifest(path) -> dict[str, dict]:
    """读显式映射 CSV。列：label_file[,series_dir][,study_uid,series_uid][,level]。"""
    rows: dict[str, dict] = {}
    with Path(path).open("r", encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            name = (row.get("label_file") or "").strip()
            if not name:
                continue
            rows[Path(name).name] = {k: (v or "").strip() for k, v in row.items()}
    return rows


def resolve_series(label_path: Path, *, index: dict[str, str],
                   case_id_map: dict[str, str],
                   manifest: dict[str, dict]) -> tuple[str, str, str]:
    """解析标签文件对应的 (series_key, series_dir, 匹配方式)，失败抛 LookupError。"""
    entry = manifest.get(label_path.name) or {}
    if entry:
        series_dir = entry.get("series_dir") or ""
        if series_dir:
            if not Path(series_dir).is_dir():
                raise LookupError(f"manifest 指定的 series_dir 不存在：{series_dir}")
            header = catalog.read_series_header(series_dir)
            if not header:
                raise LookupError(f"manifest 指定的目录读不到 DICOM 头：{series_dir}")
            key = series_key_from_uids(header.get("study_uid", ""), header.get("series_uid", ""))
            return key, header["series_dir"], "manifest:series_dir"
        study_uid, series_uid = entry.get("study_uid", ""), entry.get("series_uid", "")
        if study_uid and series_uid:
            key = series_key_from_uids(study_uid, series_uid)
            if key not in index:
                raise LookupError(f"manifest 的 UID 不在当前影像库索引中：{study_uid} / {series_uid}")
            return key, index[key], "manifest:uid"

    stem = label_path.name
    hit = CASE_HASH_RE.search(stem)
    if hit:
        prefix = hit.group(1).lower()
        matched = [k for k in index if k.startswith(prefix)]
        if len(matched) == 1:
            return matched[0], index[matched[0]], "filename:case_hash"
        if len(matched) > 1:
            raise LookupError(f"哈希前缀 {prefix} 在影像库中匹配到 {len(matched)} 个序列，请用对照表指定")
        raise LookupError(f"哈希前缀 {prefix} 在当前影像库中找不到对应序列")

    hit = NNUNET_CASE_RE.search(stem)
    if hit:
        case_id = hit.group(1).upper()
        if not case_id_map:
            raise LookupError(f"{case_id} 需要训练集状态文件才能反查序列")
        key = case_id_map.get(case_id)
        if not key:
            raise LookupError(f"状态文件中没有 {case_id} 的记录")
        if key not in index:
            raise LookupError(f"{case_id} 对应的序列不在当前影像库索引中（可能影像不在本机）")
        return key, index[key], "state:nnunet_case_id"

    raise LookupError("文件名既不含 case_<哈希> 也不含 LDH_xxxx，且对照表未覆盖")


def count_foreground(label_path: Path, *, label_value: int = 0) -> int:
    """只读标签体素数，用于预览时判断是否为空标签。"""
    img = read_nii_ascii_safe(Path(label_path))
    arr = sitk.GetArrayFromImage(img)
    mask = (arr == label_value) if label_value > 0 else (arr > 0)
    return int(np.count_nonzero(mask))


def prepare_mask_bytes(label_path: Path, *, label_value: int,
                       workdir: Path) -> tuple[bytes, int]:
    """读取标签并二值化为 uint8，原样保留 LPS 几何；返回 (nii.gz 字节, 前景体素数)。"""
    img = read_nii_ascii_safe(Path(label_path))
    arr = sitk.GetArrayFromImage(img)
    mask = (arr == label_value) if label_value > 0 else (arr > 0)
    voxels = int(np.count_nonzero(mask))
    out = sitk.GetImageFromArray(mask.astype(np.uint8))
    out.CopyInformation(img)
    dst = Path(workdir) / "ldh_output.nii.gz"
    write_nii_ascii_safe(out, dst)
    return dst.read_bytes(), voxels


def build_stagea(level: str) -> dict:
    """合成最小 stagea，让阅片器知道这是哪个节段的预标注；留空则由医生在界面上指定。"""
    lvl = normalize_level(level)
    if not lvl:
        return {}
    return {"decisions": [{"level": lvl, "positive": True, "prob": None}]}


def build_report(label_path: Path, *, model: str, label_value: int, level: str) -> dict:
    return {
        "source": "monailabel",
        "monailabel": {
            "label_file": label_path.name,
            "model": model,
            "label_value": label_value or "非零即前景",
            "assumed_level": normalize_level(level),
            "imported_at": datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds"),
        },
        "note": "AI 预标注，未经医生确认；不得直接用于统计或训练集定稿。",
    }


def cache_has(cache: SpinodyneCache, series_key: str) -> bool:
    sdir = cache.root / series_key
    return (sdir / "ai_meta.json").is_file() and (sdir / "ldh_output.nii.gz").is_file()


def plan_import(label_files, *, index: dict[str, str], cache: SpinodyneCache,
                case_id_map: dict[str, str] | None = None,
                manifest: dict[str, dict] | None = None,
                default_level: str = "", label_value: int = 0,
                allow_empty: bool = False, force: bool = False,
                progress=None) -> list[PlanItem]:
    """解析每个标签文件的去向（秒级，不载入 DICOM 像素）。"""
    report = progress or (lambda _done, _total, _name: None)
    case_id_map = case_id_map or {}
    manifest = manifest or {}
    files = [Path(p) for p in label_files]
    items: list[PlanItem] = []
    for done, label_path in enumerate(files, start=1):
        report(done, len(files), label_path.name)
        try:
            key, series_dir, how = resolve_series(
                label_path, index=index, case_id_map=case_id_map, manifest=manifest,
            )
        except LookupError as exc:
            items.append(PlanItem(label_path, "unresolved", note=str(exc)))
            continue

        entry = manifest.get(label_path.name) or {}
        level = normalize_level(entry.get("level") or default_level)

        try:
            voxels = count_foreground(label_path, label_value=label_value)
        except Exception as exc:  # noqa: BLE001 - 单个标签读失败不应中断整批
            items.append(PlanItem(label_path, "error", note=f"{type(exc).__name__}: {exc}",
                                  series_key=key, series_dir=series_dir, how=how))
            continue

        item = PlanItem(label_path, "ready", series_key=key, series_dir=series_dir,
                        how=how, level=level, voxels=voxels)
        if voxels == 0 and not allow_empty:
            item.status = "empty"
            item.note = "标签全零，默认跳过"
        elif cache_has(cache, key) and not force:
            item.status = "cached"
            item.note = "该序列已有 AI 缓存，勾选覆盖才会重新导入"
        items.append(item)
    return items


def execute_import(items, *, cache: SpinodyneCache, label_value: int = 0,
                   model: str = "deepedit", load_series_fn=None,
                   progress=None, should_cancel=None) -> ImportSummary:
    """对 status == 'ready' 的条目载入体数据并写入独立 AI 缓存库。"""
    report = progress or (lambda _done, _total, _name: None)
    is_cancelled = should_cancel or (lambda: False)
    loader = load_series_fn or load_series
    todo = [item for item in items if item.status == "ready"]
    for done, item in enumerate(todo, start=1):
        if is_cancelled():
            break
        report(done, len(todo), item.label_path.name)
        try:
            vol = loader(item.series_dir, with_pixels=True)
        except Exception as exc:  # noqa: BLE001
            item.status = "failed"
            item.note = f"序列读取失败：{type(exc).__name__}"
            continue

        if not is_original_sagittal_t2(vol, require_pixels=True):
            item.status = "ineligible"
            item.note = "该序列不是原始矢状位 T2，阅片器不接受其勾画"
            continue

        with tempfile.TemporaryDirectory(prefix="monailabel_import_") as tmp:
            try:
                ldh_bytes, voxels = prepare_mask_bytes(
                    item.label_path, label_value=label_value, workdir=Path(tmp),
                )
                item.voxels = voxels
                result = cache.store(
                    vol,
                    ldh_bytes=ldh_bytes,
                    stagea=build_stagea(item.level),
                    report=build_report(item.label_path, model=model,
                                        label_value=label_value, level=item.level),
                    source=f"monailabel:{item.label_path.name}",
                )
            except Exception as exc:  # noqa: BLE001
                item.status = "failed"
                item.note = f"写入缓存失败：{type(exc).__name__}: {exc}"
                continue

        item.status = "imported"
        item.volume_mm3 = result.meta.get("ai_total_volume_mm3")
        item.note = ("几何精确匹配" if result.meta.get("grid_exact_match")
                     else "几何经最近邻重采样")
    return ImportSummary(items=list(items))


__all__ = [
    "ImportSummary", "PlanItem", "STATUS_LABELS",
    "build_report", "build_series_index", "build_stagea", "cache_has",
    "count_foreground", "execute_import", "list_label_files",
    "load_case_id_map", "load_manifest", "plan_import", "prepare_mask_bytes",
    "resolve_series", "series_key_from_uids",
]
