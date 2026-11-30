# -*- coding: utf-8 -*-
"""DicomReader 命令行：供既有脚本链无 GUI 调用同一套库。

用法（务必用本项目 venv 的 python）:
  python cli.py index  <root> [--force]
  python cli.py list   <root> [--limit N]
  python cli.py info   <series_dir>
  python cli.py export <series_dir> [--prefix sagittal|axial|自定义] [--out 目录]
                      [--no-nrrd] [--no-npy] [--no-png]
  python cli.py sync-dataset [--data-root 目录] [--out 目录] [--label-mode binary|multi_level]
                             [--no-legacy] [--no-spine-prior]
  python cli.py repair-check <root> [--limit N]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))


def cmd_index(args):
    from spine_reader import catalog
    data = catalog.get_catalog(args.root, force=args.force,
                               progress_callback=lambda i, n, name: print(f"[{i}/{n}] {name}", flush=True))
    print(f"患者 {data['patient_count']} / 检查 {sum(p['exam_count'] for p in data['patients'])}"
          f" / 跳过 {len(data.get('skipped') or [])}，缓存 {data.get('cache_path')}")


def cmd_list(args):
    from spine_reader import catalog
    data = catalog.get_catalog(args.root)
    for patient in data["patients"][: args.limit or 10**9]:
        print(f"{patient['display_name']}")
        for exam in patient["exams"]:
            sag = (exam.get("sagittal") or {}).get("series_description", "-")
            ax = (exam.get("axial") or {}).get("series_description", "-")
            print(f"  {exam['study_date_display']}  矢={sag}  轴={ax}")


def cmd_info(args):
    from spine_reader import load_series
    vol = load_series(args.series_dir)
    out = {"meta": vol.meta, "geometry": vol.geometry, "plane": vol.plane,
           "multi_orientation": vol.multi_orientation,
           "shape": list(vol.array.shape), "dtype": str(vol.array.dtype),
           "spacing": list(vol.spacing),
           "repair": {"total": vol.repair.n_total, "broken": vol.repair.n_broken}}
    print(json.dumps(out, ensure_ascii=False, indent=2))


def cmd_export(args):
    from spine_reader import load_series
    from spine_reader.export import export_series
    from spine_reader.geometry import GeometryError
    formats = ["nrrd", "npy", "json", "png", "meta"]
    for flag, name in (("--no-nrrd", "nrrd"), ("--no-npy", "npy"), ("--no-png", "png")):
        if getattr(args, flag.strip("--").replace("-", "_")):
            formats.remove(name)
            if name == "npy":
                formats.remove("json")
    vol = load_series(args.series_dir)
    try:
        written = export_series(vol, args.prefix, out_dir=args.out, formats=tuple(formats))
    except GeometryError as exc:
        raise SystemExit(str(exc)) from exc
    for key, path in written.items():
        print(f"{key}: {path}")


def cmd_repair_check(args):
    """扫描根目录下损坏（8-bit像素+16-bit头）文件，只报告不修改。"""
    from spine_reader import catalog
    from spine_reader.repair import classify_pixel_mismatch
    import pydicom

    module = catalog.load_catalog_module()
    exam_dirs = sorted(p for p in Path(args.root).iterdir() if p.is_dir())
    n_broken = n_files = n_exams = 0
    limit = args.limit or 10**9
    for exam_dir in exam_dirs[:limit]:
        found = False
        for series_dir in module.iter_series_dirs(exam_dir):
            for f in module.list_dcm_files(series_dir):
                try:
                    ds = pydicom.dcmread(f, force=True)
                except Exception:
                    continue
                n_files += 1
                if classify_pixel_mismatch(ds) == "broken8":
                    n_broken += 1
                    print(f"  损坏: {f}")
                found = True
        if found:
            n_exams += 1
    print(f"检查 {n_exams} 个检查 / {n_files} 个文件，损坏 {n_broken} 个（源文件未做任何修改）")


def cmd_gui(args):
    """实时控制已打开的桌面 GUI 窗口。"""
    from app.remote_control import send_gui_command

    payload = {"action": args.action}
    for key in (
        "query", "study_date", "exam_index", "role", "series",
        "mode", "slice_number", "slice_index", "delta", "position",
        "i", "j", "ww", "wc", "out_path", "target",
    ):
        val = getattr(args, key, None)
        if val is not None:
            payload[key] = val
    if args.sync is not None:
        payload["enabled"] = (args.sync == "on")
    if args.reset_view:
        payload["reset_view"] = True
    res = send_gui_command(payload)
    print(json.dumps(res, ensure_ascii=False, indent=2))


def cmd_sync_dataset(args):
    """全量增量对账并导出腰椎突出物分割训练集（nnU-Net v2 格式）。"""
    from spine_reader.measurements import MeasurementStore
    from spine_reader.training_dataset import TrainingDatasetExporter, training_dataset_settings

    cfg = training_dataset_settings()
    store_kwargs = {"root": args.measurement_root or None}
    if args.legacy_root:
        store_kwargs["legacy_root"] = args.legacy_root
    store = MeasurementStore(**store_kwargs)
    exporter = TrainingDatasetExporter(
        dataset_root=args.out or cfg["dataset_root"],
        label_mode=args.label_mode or cfg["label_mode"],
        include_legacy=False if args.no_legacy else cfg["include_legacy"],
        include_spine_prior=False if args.no_spine_prior else cfg["include_spine_prior"],
    )
    report = exporter.sync_all(
        store,
        data_root=args.data_root,
        progress_callback=lambda cur, tot, msg: print(f"[{cur}/{tot}] {msg}", flush=True),
    )
    summary = {
        "dataset_root": str(report.dataset_root),
        "total_cases": report.total_cases,
        "total_patients": report.total_patients,
        "written_cases": report.written_cases,
        "skipped_unchanged": report.skipped_unchanged,
        "removed_cases": report.removed_cases,
        "skipped_invalid": report.skipped_invalid,
        "warnings": list(report.warnings),
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("index", help="构建/刷新目录索引缓存")
    p.add_argument("root")
    p.add_argument("--force", action="store_true")
    p.set_defaults(func=cmd_index)

    p = sub.add_parser("list", help="列出患者/检查与最佳序列")
    p.add_argument("root")
    p.add_argument("--limit", type=int)
    p.set_defaults(func=cmd_list)

    p = sub.add_parser("info", help="打印序列元数据/几何 JSON")
    p.add_argument("series_dir")
    p.set_defaults(func=cmd_info)

    p = sub.add_parser("export", help="导出数据桥（nrrd/npy+json/png）")
    p.add_argument("series_dir")
    p.add_argument("--prefix", default="sagittal")
    p.add_argument("--out")
    p.add_argument("--no-nrrd", action="store_true")
    p.add_argument("--no-npy", action="store_true")
    p.add_argument("--no-png", action="store_true")
    p.set_defaults(func=cmd_export)

    p = sub.add_parser("repair-check", help="扫描损坏 DCM（只读报告）")
    p.add_argument("root")
    p.add_argument("--limit", type=int)
    p.set_defaults(func=cmd_repair_check)

    p = sub.add_parser("sync-dataset", help="增量/全量导出腰椎突出物分割训练集（nnU-Net v2 标准结构）")
    p.add_argument("--data-root", dest="data_root", help="原始 DICOM 影像根目录")
    p.add_argument("--measurement-root", dest="measurement_root", help="正式测量目录（默认取配置）")
    p.add_argument("--legacy-root", dest="legacy_root", help="Slicer 历史测量目录（默认取配置）")
    p.add_argument("--out", help="分割训练集输出目录（默认取配置）")
    p.add_argument("--label-mode", dest="label_mode", choices=["binary", "multi_level"], help="标签编码方式")
    p.add_argument("--no-legacy", dest="no_legacy", action="store_true", help="不导出 Slicer 历史勾画")
    p.add_argument("--no-spine-prior", dest="no_spine_prior", action="store_true", help="不附带 Spinodyne step2 参考结构")
    p.set_defaults(func=cmd_sync_dataset)

    p = sub.add_parser("gui", help="实时控制桌面 GUI（status/open_exam/select_series/set_layout/goto_slice/locate_axial/set_window/screenshot）")
    p.add_argument("action", choices=[
        "ping", "status", "bring_to_front", "open_exam", "select_series",
        "set_layout", "set_sync", "goto_slice", "locate_axial", "set_window", "screenshot",
    ])
    p.add_argument("--query", help="患者姓名/ID/检查文件夹名（用于 open_exam）")
    p.add_argument("--study-date", dest="study_date", help="检查日期过滤（用于 open_exam）")
    p.add_argument("--exam-index", dest="exam_index", type=int, help="患者第几次检查，默认0（用于 open_exam）")
    p.add_argument("--role", help="窗格角色 sagittal|axial|coronal|other|default|all")
    p.add_argument("--series", help="序列描述或目录子串（用于 select_series）")
    p.add_argument("--mode", help="布局模式 single|horizontal|vertical|three 或 窗位模式 auto|default|custom")
    p.add_argument("--sync", choices=["on", "off"], help="联动定位开关 on|off（用于 set_sync）")
    p.add_argument("--slice-number", dest="slice_number", type=int, help="1-based 层号（用于 goto_slice）")
    p.add_argument("--slice-index", dest="slice_index", type=int, help="0-based 层索引（用于 goto_slice）")
    p.add_argument("--delta", type=int, help="相对翻层步数（用于 goto_slice）")
    p.add_argument("--position", choices=["first", "middle", "last"], help="跳到首/中/末层（用于 goto_slice）")
    p.add_argument("--i", type=float, help="矢状位列像素坐标 i（用于 locate_axial）")
    p.add_argument("--j", type=float, help="矢状位行像素坐标 j（用于 locate_axial）")
    p.add_argument("--ww", type=float, help="自定义窗宽（用于 set_window --mode custom）")
    p.add_argument("--wc", type=float, help="自定义窗位（用于 set_window --mode custom）")
    p.add_argument("--reset-view", dest="reset_view", action="store_true", help="重置缩放平移")
    p.add_argument("--out-path", dest="out_path", help="截图输出路径（用于 screenshot）")
    p.add_argument("--target", help="截图目标 window|review|sagittal|axial|coronal")
    p.set_defaults(func=cmd_gui)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
