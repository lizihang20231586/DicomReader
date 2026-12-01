# -*- coding: utf-8 -*-
"""MONAI Label 预标注回流：把标签 nii.gz 导入 Spinodyne 独立 AI 缓存库。

用途：MONAI Label（或任何外部分割服务）产出的标签，经本脚本回流后，会像 Spinodyne
推理结果一样出现在阅片器的 AI 标注叠加层中，供医生修订后再「记入结果表」定稿。

设计原则（与 AGENT_配置指南.md 的安全红线一致）：
1. 原始 DICOM 源目录全程只读：本脚本只读取序列头与像素，绝不向 data_root 写入。
2. 回流结果一律落在独立 AI 缓存库（`_spinodyne_cache`），与医生正式测量目录及
   Excel 总表物理隔离。训练集准入仍以医生定稿（status=measured）为唯一真相源，
   本脚本不写、也无法写测量记录。
3. 掩码按物理坐标对齐回原始切片网格；几何是否精确匹配由 `store()` 如实记录在
   `ai_meta.json` 的 `grid_exact_match` 字段，不做隐藏的重采样掩盖。

序列匹配（按优先级）：
1. `--manifest` CSV 显式指定；
2. 文件名含 `case_<哈希前缀>`（Spinodyne 上传时的命名约定）；
3. 文件名含 `LDH_0001`（nnU-Net 训练集导出的命名约定），需配 `--dataset-state`。

用法示例：
    python scripts/import_monailabel_labels.py --labels-dir X:\\ldh_study\\labels\\final --dry-run
    python scripts/import_monailabel_labels.py --labels-dir X:\\ldh_study\\labels\\final \\
        --dataset-state .\\Dataset501_LumbarLDH\\.dataset_sync_state.json --level L4/5
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import sys
import tempfile

import numpy as np
import SimpleITK as sitk

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from spine_reader import catalog  # noqa: E402
from spine_reader.config import DATA_ROOT  # noqa: E402
from spine_reader.exam_series import is_original_sagittal_t2  # noqa: E402
from spine_reader.load import load_series  # noqa: E402
from spine_reader.spinodyne import (  # noqa: E402
    SpinodyneCache,
    normalize_level,
    read_nii_ascii_safe,
    write_nii_ascii_safe,
)

CASE_HASH_RE = re.compile(r"case_([0-9a-fA-F]{6,32})")
NNUNET_CASE_RE = re.compile(r"(LDH_\d{4})", re.IGNORECASE)


def series_key_from_uids(study_uid: str, series_uid: str) -> str:
    """与 spinodyne.series_cache_key / training_dataset._series_key 完全一致的键算法。"""
    if not study_uid or not series_uid:
        raise ValueError("缺少 study_uid 或 series_uid")
    return hashlib.sha256(f"{study_uid}\n{series_uid}".encode("utf-8")).hexdigest()[:32]


def build_series_index(data_root, *, sagittal_only: bool = True,
                       progress=None) -> dict[str, str]:
    """扫描目录索引，返回 series_key -> series_dir（只读一次序列首张切片头，不读像素）。"""
    report = progress or (lambda _m: None)
    data = catalog.get_catalog(data_root)
    module = catalog.load_catalog_module()
    index: dict[str, str] = {}
    for patient in data.get("patients") or []:
        for exam in patient.get("exams") or []:
            exam_dir = exam.get("exam_dir")
            if not exam_dir:
                continue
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
    report(f"已索引 {len(index)} 个候选序列")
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
            raise LookupError(f"哈希前缀 {prefix} 在影像库中匹配到 {len(matched)} 个序列，请用 --manifest 指定")
        raise LookupError(f"哈希前缀 {prefix} 在当前影像库中找不到对应序列")

    hit = NNUNET_CASE_RE.search(stem)
    if hit:
        case_id = hit.group(1).upper()
        if not case_id_map:
            raise LookupError(f"{case_id} 需要 --dataset-state 才能反查序列")
        key = case_id_map.get(case_id)
        if not key:
            raise LookupError(f"状态文件中没有 {case_id} 的记录")
        if key not in index:
            raise LookupError(f"{case_id} 对应的序列不在当前影像库索引中（可能影像不在本机）")
        return key, index[key], "state:nnunet_case_id"

    raise LookupError("文件名既不含 case_<哈希> 也不含 LDH_xxxx，且 manifest 未覆盖")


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


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="把 MONAI Label 标签回流到阅片器的独立 AI 缓存库（医生审阅后方可定稿）",
    )
    parser.add_argument("--labels-dir", required=True, help="MONAI Label 标签目录，如 <study>/labels/final")
    parser.add_argument("--data-root", default="", help="DICOM 影像根目录，默认取 config.json 的 data_root")
    parser.add_argument("--dataset-state", default="", help="nnU-Net 训练集的 .dataset_sync_state.json，用于 LDH_xxxx 反查")
    parser.add_argument("--manifest", default="", help="显式映射 CSV：label_file[,series_dir][,study_uid,series_uid][,level]")
    parser.add_argument("--cache-root", default="", help="AI 缓存库根目录，默认取 config.json 的设置")
    parser.add_argument("--level", default="", help="统一标注节段（如 L4/5）；manifest 的 level 列优先")
    parser.add_argument("--model", default="deepedit", help="产出该标签的 MONAI Label 模型名，仅作溯源记录")
    parser.add_argument("--label-value", type=int, default=0, help="取哪个标签值作为前景；0 表示非零即前景")
    parser.add_argument("--recursive", action="store_true", help="递归扫描标签目录（注意 final/original 可能重名）")
    parser.add_argument("--force", action="store_true", help="覆盖已存在的 AI 缓存")
    parser.add_argument("--allow-empty", action="store_true", help="允许导入全零标签")
    parser.add_argument("--dry-run", action="store_true", help="只解析并报告，不写入任何缓存")
    return parser.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    labels_dir = Path(args.labels_dir)
    if not labels_dir.is_dir():
        print(f"标签目录不存在：{labels_dir}", file=sys.stderr)
        return 2

    pattern = "**/*.nii.gz" if args.recursive else "*.nii.gz"
    label_files = sorted(p for p in labels_dir.glob(pattern) if p.is_file())
    if not label_files:
        print(f"标签目录中没有 .nii.gz：{labels_dir}", file=sys.stderr)
        return 2

    data_root = args.data_root or str(DATA_ROOT)
    manifest = load_manifest(args.manifest) if args.manifest else {}
    case_id_map = load_case_id_map(args.dataset_state) if args.dataset_state else {}

    print(f"影像根目录：{data_root}")
    print(f"待回流标签：{len(label_files)} 个{'（dry-run，不写入）' if args.dry_run else ''}")
    index = build_series_index(data_root, progress=lambda m: print(f"  {m}"))

    cache = SpinodyneCache(args.cache_root or None)
    ok = skipped = failed = 0
    for label_path in label_files:
        try:
            key, series_dir, how = resolve_series(
                label_path, index=index, case_id_map=case_id_map, manifest=manifest,
            )
        except LookupError as exc:
            print(f"  [跳过] {label_path.name}：{exc}")
            failed += 1
            continue

        entry = manifest.get(label_path.name) or {}
        level = entry.get("level") or args.level

        try:
            vol = load_series(series_dir, with_pixels=True)
        except Exception as exc:  # noqa: BLE001 - 单个序列读失败不应中断整批
            print(f"  [跳过] {label_path.name}：序列读取失败 {exc}")
            failed += 1
            continue

        if not is_original_sagittal_t2(vol, require_pixels=True):
            print(f"  [跳过] {label_path.name}：{Path(series_dir).name} 不是原始矢状位 T2")
            skipped += 1
            continue

        if cache.get(vol) is not None and not args.force:
            print(f"  [跳过] {label_path.name}：该序列已有 AI 缓存（--force 可覆盖）")
            skipped += 1
            continue

        with tempfile.TemporaryDirectory(prefix="monailabel_import_") as tmp:
            try:
                ldh_bytes, voxels = prepare_mask_bytes(
                    label_path, label_value=args.label_value, workdir=Path(tmp),
                )
            except Exception as exc:  # noqa: BLE001
                print(f"  [跳过] {label_path.name}：标签读取失败 {exc}")
                failed += 1
                continue

            if voxels == 0 and not args.allow_empty:
                print(f"  [跳过] {label_path.name}：标签为全零（--allow-empty 可强制导入）")
                skipped += 1
                continue

            if args.dry_run:
                print(f"  [预演] {label_path.name} → {Path(series_dir).name}"
                      f"（{how}，前景 {voxels} 体素，节段 {normalize_level(level) or '未指定'}）")
                ok += 1
                continue

            try:
                result = cache.store(
                    vol,
                    ldh_bytes=ldh_bytes,
                    stagea=build_stagea(level),
                    report=build_report(
                        label_path, model=args.model,
                        label_value=args.label_value, level=level,
                    ),
                    source=f"monailabel:{label_path.name}",
                )
            except Exception as exc:  # noqa: BLE001
                print(f"  [失败] {label_path.name}：写入缓存失败 {exc}")
                failed += 1
                continue

        grid_note = "几何精确匹配" if result.meta.get("grid_exact_match") else "几何经最近邻重采样"
        print(f"  [导入] {label_path.name} → {Path(series_dir).name}"
              f"（{how}，AI 体积 {result.meta.get('ai_total_volume_mm3')} mm³，{grid_note}）")
        ok += 1

    print()
    print(f"完成：成功 {ok}，跳过 {skipped}，失败 {failed}")
    if ok and not args.dry_run:
        print("下一步：在阅片器中打开对应检查，AI 预标注会作为叠加层显示；")
        print("      医生修订后点「记入结果表」定稿，训练集才会收录该病例。")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
