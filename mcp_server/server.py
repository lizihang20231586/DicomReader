# -*- coding: utf-8 -*-
"""DicomReader MCP Server —— 把阅读器核心能力暴露给 AI 代理（ZCode 等）。

用户以自然语言下指令（"看看 R0105 的矢状位中间层"、"把某某导出到模型输入"），
代理调用这些工具替用户执行。stdio 传输，注册于工作区 .zcode\\config.json。

运行：由 MCP 客户端拉起（命令 = DicomReader venv python.exe，参数 = 本文件）。
"""
import json
import sys
from datetime import datetime
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from mcp.server.mcpserver import MCPServer  # mcp 2.x（FastMCP 已改名）

server = MCPServer(
    name="dicom-reader",
    description="腰椎重吸收研究 DICOM 阅读器：目录索引/选序/加载/渲染/导出/体积复算",
)


def _json(obj) -> str:
    return json.dumps(obj, ensure_ascii=False, indent=2, default=str)


def _catalog():
    from spine_reader import catalog
    return catalog.get_catalog()


def _resolve_exam(folder_name: str):
    """按检查文件夹名（支持部分匹配及合并的补充增强文件夹）找 exam dict。"""
    data = _catalog()
    name = folder_name.strip()
    exact = None
    partial = []
    for patient in data["patients"]:
        for exam in patient["exams"]:
            folder = exam.get("exam_folder", "")
            supp_folder = exam.get("supplement_exam_folder", "") or ""
            if folder == name or (supp_folder and supp_folder == name):
                exact = exam
            elif name in folder or (supp_folder and name in supp_folder):
                partial.append(exam)
    if exact:
        return exact, []
    return (partial[0] if len(partial) == 1 else None), partial


@server.tool()
def catalog_index(force: bool = False) -> str:
    """构建/刷新 DICOM 目录索引（患者→检查→序列，与 3D Slicer DHV 插件共用缓存）。
    首次约 3-5 分钟；force=True 强制全量重建。返回摘要统计。"""
    from spine_reader import catalog
    data = catalog.get_catalog(force=force)
    return _json({
        "患者数": data["patient_count"],
        "检查文件夹数": data["exam_folder_count"],
        "跳过": len(data.get("skipped") or []),
        "缓存": data.get("cache_path"),
    })


@server.tool()
def catalog_list(filter_text: str = "", limit: int = 15) -> str:
    """列出患者与检查（含每次检查的最佳矢状/轴位 T2、T2压脂、T1 及增强 MRI 序列描述）。
    filter_text 可按姓名拼音/患者编号过滤。默认前 15 位患者。"""
    data = _catalog()
    rows = []
    for patient in data["patients"]:
        if filter_text and filter_text.lower() not in patient.get("display_name", "").lower():
            continue
        exams = []
        for exam in patient["exams"]:
            item = {
                "检查文件夹": exam["exam_folder"],
                "日期": exam["study_date_display"],
                "最佳矢状T2": (exam.get("sagittal") or {}).get("series_description"),
                "最佳轴位T2": (exam.get("axial") or {}).get("series_description"),
                "最佳矢状T2压脂": (exam.get("sagittal_t2_fs") or {}).get("series_description"),
                "最佳矢状T1": (exam.get("sagittal_t1") or {}).get("series_description"),
                "增强矢状T1+C": (exam.get("ce_sagittal") or {}).get("series_description"),
                "增强轴位T1+C": (exam.get("ce_axial") or {}).get("series_description"),
                "series_uid_矢状": (exam.get("sagittal") or {}).get("series_uid"),
            }
            if exam.get("supplement_exam_folder"):
                item["补充增强文件夹"] = exam["supplement_exam_folder"]
                item["补充增强日期"] = exam.get("supplement_study_date")
            exams.append(item)
        rows.append({"患者": patient["display_name"], "检查数": patient["exam_count"], "检查": exams})
        if len(rows) >= limit:
            break
    return _json({"共匹配": len(rows), "患者": rows})


@server.tool()
def exam_series(exam_folder: str) -> str:
    """列出某次检查的全部序列（描述/平面/层数/矢状轴位评分）。
    exam_folder 传检查文件夹名，如 R0105_张三_20260630（支持部分匹配）。"""
    from spine_reader import catalog
    exam, candidates = _resolve_exam(exam_folder)
    if exam is None:
        return _json({"错误": "匹配到 0 个或多个检查", "候选": [c["exam_folder"] for c in candidates[:10]]})
    rows = []
    for series_dir in catalog.load_catalog_module().iter_series_dirs(Path(exam["exam_dir"])):
        header = catalog.read_series_header(series_dir)
        if header:
            rows.append({
                "series_dir": header["series_dir"],
                "描述": header["series_description"],
                "平面": header["plane"],
                "层数": header["n_files"],
                "矢状评分": header["sagittal_t2_score"],
                "轴位评分": header["axial_t2_score"],
            })
    return _json({"检查": exam["exam_folder"], "序列数": len(rows), "序列": rows})


@server.tool()
def series_info(series_dir: str, with_pixels: bool = True) -> str:
    """加载一个序列并返回元数据/几何（t/g/sbs/像素间距）/损坏修复情况/像素统计。"""
    from spine_reader import load_series
    vol = load_series(series_dir, with_pixels=with_pixels)
    out = {
        "meta": vol.meta, "geometry": vol.geometry, "plane": vol.plane,
        "multi_orientation": vol.multi_orientation,
        "修复": {"总文件": vol.repair.n_total, "损坏修复": vol.repair.n_broken},
    }
    if vol.array is not None:
        import numpy as np
        out["像素"] = {
            "shape_KJI": list(vol.array.shape), "dtype": str(vol.array.dtype),
            "min": float(np.min(vol.array)), "max": float(np.max(vol.array)),
            "中间层均值": float(np.mean(vol.array[vol.array.shape[0] // 2])),
        }
    return _json(out)


@server.tool()
def series_render(series_dir: str, slice_k: int = -1, window: str = "auto",
                  out_png: str = "") -> str:
    """渲染某一层为 PNG 供人/代理查看。slice_k=-1 取中间层；window=auto（DICOM 窗位
    级联→百分位回退）或 percentile（1-99%，SpineScan 同款）。返回 PNG 路径。"""
    import numpy as np
    from PIL import Image

    from spine_reader import load_series
    from spine_reader.config import EXPORT_ROOT
    vol = load_series(series_dir)
    n = vol.array.shape[0]
    k = n // 2 if slice_k < 0 else min(slice_k, n - 1)
    arr = vol.array[k].astype(np.float64)
    if window == "percentile":
        lo, hi = np.percentile(arr, 1), np.percentile(arr, 99)
    else:
        import pydicom
        first = pydicom.dcmread(vol.files[0], stop_before_pixels=True, force=True)
        ww, wc = getattr(first, "WindowWidth", None), getattr(first, "WindowCenter", None)
        try:
            if ww is not None and float(ww) >= 1 and wc is not None:
                lo, hi = float(wc) - float(ww) / 2, float(wc) + float(ww) / 2
            else:
                raise ValueError
        except (TypeError, ValueError):
            lo, hi = np.percentile(arr, 1), np.percentile(arr, 99)
    scaled = np.clip((arr - lo) / max(hi - lo, 1e-6) * 255, 0, 255).astype(np.uint8)
    if not out_png:
        out_dir = EXPORT_ROOT / "_renders"
        out_dir.mkdir(parents=True, exist_ok=True)
        stem = Path(series_dir).parent.name + "_" + Path(series_dir).name[:8]
        out_png = str(out_dir / f"{stem}_k{k:03d}.png")
    Image.fromarray(scaled).save(out_png)
    return _json({"png": out_png, "层": k, "共": n, "窗": [round(float(lo), 1), round(float(hi), 1)],
                  "提示": "代理可直接 Read 该 PNG 查看影像"})


@server.tool()
def series_export(series_dir: str, prefix: str = "", out_dir: str = "",
                  formats: str = "nrrd,npy,json,meta,png") -> str:
    """导出一个序列为数据桥（nrrd/npy+geometry.json/meta.csv/PNG 预览）。
    prefix 留空则按平面自动取 sagittal/axial。不规则序列只支持 NPY 和逐层几何。"""
    from spine_reader import load_series
    from spine_reader.export import export_series
    from spine_reader.geometry import GeometryError
    vol = load_series(series_dir)
    prefix = prefix or ("sagittal" if vol.plane == "sagittal" else
                        "axial" if vol.plane == "axial" else "series")
    try:
        written = export_series(vol, prefix, out_dir=out_dir or None,
                                formats=tuple(x.strip() for x in formats.split(",") if x.strip()))
    except GeometryError as exc:
        return _json({"prefix": prefix, "错误": str(exc)})
    return _json({"prefix": prefix, "写入": written})


@server.tool()
def exam_export_best(exam_folder: str, which: str = "both", out_dir: str = "") -> str:
    """一键导出某检查的最佳矢状/轴位 T2（which=sagittal|axial|both）到模型输入目录。
    exam_folder 支持部分匹配，如 R0105 或 张三。"""
    from spine_reader import load_series
    from spine_reader.export import export_series
    exam, candidates = _resolve_exam(exam_folder)
    if exam is None:
        return _json({"错误": "匹配到 0 个或多个检查", "候选": [c["exam_folder"] for c in candidates[:10]]})
    keys = {"both": ["sagittal", "axial"], "sagittal": ["sagittal"], "axial": ["axial"]}.get(which)
    if keys is None:
        return _json({"错误": "which 取值 sagittal|axial|both"})
    written = {}
    for key in keys:
        series = exam.get(key)
        if not series:
            written[key] = "该检查无合格序列"
            continue
        vol = load_series(series["series_dir"])
        written[key] = export_series(vol, key, out_dir=out_dir or None,
                                     formats=("nrrd", "npy", "json", "meta", "png"))
    return _json({"检查": exam["exam_folder"], "导出": written})


@server.tool()
def find_series(series_uid: str) -> str:
    """按 SeriesInstanceUID（完整或前缀）定位序列目录（measurements.csv 挂接查询）。"""
    data = _catalog()
    hits = []
    for patient in data["patients"]:
        for exam in patient["exams"]:
            for key in ("sagittal", "axial"):
                thin = exam.get(key)
                if thin and thin.get("series_uid", "").startswith(series_uid):
                    hits.append({"检查": exam["exam_folder"], "类型": key,
                                 "series_dir": thin["series_dir"],
                                 "series_uid": thin["series_uid"], "描述": thin["series_description"]})
    return _json({"匹配": len(hits), "结果": hits[:10]})


@server.tool()
def repair_check(limit: int = 30) -> str:
    """只读扫描前 N 个检查文件夹中的损坏 DCM（8-bit像素+16-bit头），不修改任何源文件。"""
    from spine_reader import catalog, repair
    from spine_reader.config import DATA_ROOT
    import pydicom

    module = catalog.load_catalog_module()
    exam_dirs = sorted(p for p in Path(DATA_ROOT).iterdir() if p.is_dir())[:limit]
    n_broken = n_files = 0
    broken = []
    for exam_dir in exam_dirs:
        for series_dir in module.iter_series_dirs(exam_dir):
            for f in module.list_dcm_files(series_dir):
                try:
                    ds = pydicom.dcmread(f, force=True)
                except Exception:
                    continue
                n_files += 1
                if repair.classify_pixel_mismatch(ds) == "broken8":
                    n_broken += 1
                    broken.append(f)
    return _json({"扫描检查数": len(exam_dirs), "文件数": n_files, "损坏数": n_broken,
                  "损坏文件": broken[:20]})


@server.tool()
def volume_recompute(series_dir: str, seg_nrrd: str) -> str:
    """按 DicomReader 修订或 DHV 历史记录核验来源、物理位置并复算体积。"""
    from spine_reader import load_series
    from spine_reader.measurements import MeasurementStore, measure_mask

    try:
        vol = load_series(series_dir, with_pixels=False)
        store = MeasurementStore()
        target = Path(seg_nrrd).resolve(strict=True)
        refs = [ref for ref in store.list_records(vol)
                if ref.segmentation_path and ref.segmentation_path.resolve() == target]
        if len(refs) != 1:
            raise ValueError("该掩膜未唯一绑定到此矢状序列的本地或历史测量记录")
        saved = store.open(vol, refs[0])
        if saved is None:
            raise ValueError("找不到匹配的测量记录")
        result = measure_mask(vol, saved.mask, confirmed_zero=saved.record.get("kind") == "zero")
        result.pop("slices", None)
        return _json({"series_uid": vol.meta["series_uid"], **result})
    except (OSError, ValueError, RuntimeError) as exc:
        return _json({"错误": str(exc)})


@server.tool()
def gui_control(
    action: str = "status",
    query: str = "",
    study_date: str = "",
    exam_index: int = 0,
    role: str = "",
    series: str = "",
    mode: str = "",
    enabled: bool = True,
    slice_number: int = 0,
    delta: int = 0,
    position: str = "",
    i: float = -1.0,
    j: float = -1.0,
    ww: float = 0.0,
    wc: float = 0.0,
    out_path: str = "",
    target: str = "window",
) -> str:
    """实时控制已打开的 DicomReader 桌面 GUI 窗口。
    action 可选：status | bring_to_front | open_exam | select_series | set_layout | set_sync | goto_slice | locate_axial | set_window | screenshot。"""
    from app.remote_control import send_gui_command

    payload = {"action": action, "enabled": enabled, "exam_index": exam_index, "target": target}
    if query:
        payload["query"] = query
    if study_date:
        payload["study_date"] = study_date
    if role:
        payload["role"] = role
    if series:
        payload["series"] = series
    if mode:
        payload["mode"] = mode
    if slice_number > 0:
        payload["slice_number"] = slice_number
    if delta != 0:
        payload["delta"] = delta
    if position:
        payload["position"] = position
    if i >= 0 and j >= 0:
        payload["i"] = i
        payload["j"] = j
    if ww > 0:
        payload["ww"] = ww
        payload["wc"] = wc
    if out_path:
        payload["out_path"] = out_path
    try:
        return _json(send_gui_command(payload))
    except Exception as exc:
        return _json({"ok": False, "action": action, "error": str(exc)})


@server.tool()
def spinodyne_status() -> str:
    """检查本地经 SSH 隧道连接服务器 Spinodyne 推理服务的状态与配置。"""
    from spine_reader.config import spinodyne_settings
    from spine_reader.spinodyne import SpinodyneClient

    cfg = spinodyne_settings()
    client = SpinodyneClient()
    try:
        health = client.health()
        return _json({"ok": True, "base_url": cfg["base_url"], "health": health})
    except Exception as exc:
        return _json({"ok": False, "base_url": cfg["base_url"], "error": str(exc)})


@server.tool()
def spinodyne_infer(exam_folder: str, force: bool = False, dhi_method: str = "") -> str:
    """对某次检查的最佳原始矢状位 T2 调用服务器 Spinodyne 推理（结果存入独立 AI 缓存，不修改医生测量表）。
    exam_folder 支持部分匹配，如 R0105 或 张三；dhi_method 可选 original 或 four_corner。"""
    from spine_reader import load_series
    from spine_reader.spinodyne import SpinodyneCache, SpinodyneClient

    exam, candidates = _resolve_exam(exam_folder)
    if exam is None:
        return _json({"错误": "匹配到 0 个或多个检查", "候选": [c["exam_folder"] for c in candidates[:10]]})
    sag = exam.get("sagittal")
    if not sag:
        return _json({"错误": f"检查 {exam['exam_folder']} 无合格原始矢状位 T2"})
    try:
        vol = load_series(sag["series_dir"], with_pixels=True)
        cache = SpinodyneCache()
        cached = None if force else cache.get(vol)
        from_cache = cached is not None
        if cached is None:
            cached = SpinodyneClient(dhi_method=dhi_method or None).run_volume(
                vol, cache=cache, dhi_method=dhi_method or None,
            )
        return _json({
            "检查": exam["exam_folder"],
            "命中缓存": from_cache,
            "缓存目录": str(cached.cache_dir),
            "AI摘要": cached.meta,
            "全局指标": (cached.report or {}).get("global_metrics"),
        })
    except Exception as exc:
        return _json({"错误": str(exc)})


if __name__ == "__main__":
    server.run("stdio")
