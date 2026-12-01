# -*- coding: utf-8 -*-
"""MONAI Label 预标注回流（命令行版）。

日常使用请直接在阅片器界面点「导入 AI 预标注…」按钮，无需命令行。
本脚本保留给批量/自动化场景，核心逻辑与界面共用 spine_reader/monailabel_import.py。

用法示例：
    python scripts/import_monailabel_labels.py --labels-dir X:\\ldh_study\\labels\\final --dry-run
    python scripts/import_monailabel_labels.py --labels-dir X:\\ldh_study\\labels\\final \\
        --dataset-state .\\Dataset501_LumbarLDH\\.dataset_sync_state.json --level L4/5
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from spine_reader.config import DATA_ROOT  # noqa: E402
from spine_reader.monailabel_import import (  # noqa: E402
    build_series_index,
    execute_import,
    list_label_files,
    load_case_id_map,
    load_manifest,
    plan_import,
)
from spine_reader.spinodyne import SpinodyneCache  # noqa: E402


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="把 MONAI Label 标签回流到阅片器的独立 AI 缓存库（医生审阅后方可定稿）",
    )
    parser.add_argument("--labels-dir", required=True, help="MONAI Label 标签目录，如 <study>/labels/final")
    parser.add_argument("--data-root", default="", help="DICOM 影像根目录，默认取 config.json 的 data_root")
    parser.add_argument("--dataset-state", default="", help="nnU-Net 训练集的 .dataset_sync_state.json，用于 LDH_xxxx 反查")
    parser.add_argument("--manifest", default="", help="显式映射 CSV：label_file[,series_dir][,study_uid,series_uid][,level]")
    parser.add_argument("--cache-root", default="", help="AI 缓存库根目录，默认取 config.json 的设置")
    parser.add_argument("--level", default="", help="统一标注节段（如 L4/5）；对照表的 level 列优先")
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

    label_files = list_label_files(labels_dir, recursive=args.recursive)
    if not label_files:
        print(f"标签目录中没有 .nii.gz：{labels_dir}", file=sys.stderr)
        return 2

    data_root = args.data_root or str(DATA_ROOT)
    print(f"影像根目录：{data_root}")
    print(f"待回流标签：{len(label_files)} 个{'（dry-run，不写入）' if args.dry_run else ''}")

    index = build_series_index(data_root)
    print(f"  已索引 {len(index)} 个候选序列")

    cache = SpinodyneCache(args.cache_root or None)
    items = plan_import(
        label_files,
        index=index,
        cache=cache,
        case_id_map=load_case_id_map(args.dataset_state) if args.dataset_state else {},
        manifest=load_manifest(args.manifest) if args.manifest else {},
        default_level=args.level,
        label_value=args.label_value,
        allow_empty=args.allow_empty,
        force=args.force,
    )

    for item in items:
        if item.status != "ready":
            print(f"  [{item.status_label}] {item.label_path.name}：{item.note}")
        elif args.dry_run:
            print(f"  [预演] {item.label_path.name} → {item.series_folder}"
                  f"（{item.how}，前景 {item.voxels} 体素，节段 {item.level or '未指定'}）")

    if args.dry_run:
        ready = sum(1 for item in items if item.status == "ready")
        print(f"\n预演完成：可导入 {ready}，其余 {len(items) - ready} 项见上方说明")
        return 0

    summary = execute_import(items, cache=cache, label_value=args.label_value, model=args.model)
    for item in items:
        if item.status == "imported":
            print(f"  [已导入] {item.label_path.name} → {item.series_folder}"
                  f"（AI 体积 {item.volume_mm3} mm³，{item.note}）")
        elif item.status in ("failed", "ineligible"):
            print(f"  [{item.status_label}] {item.label_path.name}：{item.note}")

    print()
    print(f"完成：导入 {summary.imported}，未导入 {len(items) - summary.imported}")
    if summary.imported:
        print("下一步：在阅片器中打开对应检查，AI 预标注会作为叠加层显示；")
        print("      医生修订后点「记入结果表」定稿，训练集才会收录该病例。")
    return 1 if summary.failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
