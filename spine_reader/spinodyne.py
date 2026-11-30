# -*- coding: utf-8 -*-
"""Spinodyne 远程推理客户端与本地 AI 原始结果独立缓存库。

设计原则：
1. AI 原始输出（ldh_output / step2_output / stagea / report.json / ai_summary.csv）
   独立存放在 `_spinodyne_cache/<series_hash>/`，与医生正式测量目录及 Excel 总表完全隔离。
2. 零额外第三方依赖：仅使用 Python 标准库 urllib/http 与项目已有的 SimpleITK / numpy。
3. 物理几何严格对账：导出 .nii.gz 时保留原始 LPS 仿射矩阵；读回 LDH 掩码时校验或按
   物理坐标最近邻重采样回原始矢状切片；支持按 step2 椎间盘标签将多节段阳性掩码拆分到
   单个责任节段。
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import csv
import hashlib
import json
from pathlib import Path
import shutil
import tempfile
import time
from typing import Callable
import urllib.error
import urllib.request
from uuid import uuid4
import zipfile

import numpy as np
import SimpleITK as sitk

from .config import VALID_DHI_METHODS, spinodyne_settings
from .exam_series import is_original_sagittal_t2
from .load import SeriesVolume, sitk_image
from .measurements import measure_mask
from .measurement_summary import measurement_root_lock

DISC_LABEL_TO_LEVEL = {
    91: "T12/L1",
    92: "L1/2",
    93: "L2/3",
    94: "L3/4",
    95: "L4/5",
    100: "L5/S1",
}
LEVEL_TO_DISC_LABEL = {v: k for k, v in DISC_LABEL_TO_LEVEL.items()}
LEVEL_ALIASES = {
    "L1/L2": "L1/2", "L1_L2": "L1/2", "L1-L2": "L1/2", "L1_2": "L1/2", "L1-2": "L1/2",
    "L2/L3": "L2/3", "L2_L3": "L2/3", "L2-L3": "L2/3", "L2_3": "L2/3", "L2-3": "L2/3",
    "L3/L4": "L3/4", "L3_L4": "L3/4", "L3-L4": "L3/4", "L3_4": "L3/4", "L3-4": "L3/4",
    "L4/L5": "L4/5", "L4_L5": "L4/5", "L4-L5": "L4/5", "L4_5": "L4/5", "L4-5": "L4/5",
    "L5/S": "L5/S1", "L5_S": "L5/S1", "L5-S": "L5/S1",
    "L5/S1": "L5/S1", "L5_S1": "L5/S1", "L5-S1": "L5/S1",
    "T12/L1": "T12/L1", "T12_L1": "T12/L1", "T12-L1": "T12/L1",
}

AI_SUMMARY_FIELDS = [
    "cached_at", "series_hash", "patient_id", "study_date", "series_uid",
    "detected_levels", "primary_level", "primary_prob",
    "ai_total_volume_mm3", "ai_l45_volume_mm3", "ai_l5s1_volume_mm3",
    "l45_dhi_original", "l45_dhi_four_corner",
    "l5s1_dhi_original", "l5s1_dhi_four_corner",
    "ll_deg", "ss_deg", "lsa_deg", "pd_mm", "pa_mm2", "par", "plr",
    "device", "elapsed_sec", "source",
]


def extract_disc_dhi(dm: dict | None) -> dict:
    """从 report.json 的单个 discs[].dm 字典中提取原始 DHI 与四角点法 DHI（兼容旧缓存）。"""
    dm = dm or {}
    detail = dm.get("dhi_four_corner_detail")
    if not isinstance(detail, dict):
        detail = {}
    active = str(dm.get("dhi_method_active") or "").strip().lower()
    raw_dhi = dm.get("dhi")
    dhi_orig = dm.get("dhi_original")
    if dhi_orig is None and active != "four_corner":
        dhi_orig = raw_dhi
    dhi_4pt = dm.get("dhi_four_corner")
    if dhi_4pt is None and isinstance(detail.get("dhi"), (int, float)):
        dhi_4pt = detail.get("dhi")
    return {
        "dhi": raw_dhi,
        "dhi_original": dhi_orig,
        "dhi_four_corner": dhi_4pt,
        "dhi_method_active": active or "original",
        "detail": detail,
    }


def normalize_level(text: str) -> str:
    cleaned = (text or "").strip().upper()
    return LEVEL_ALIASES.get(cleaned, cleaned)


def _is_ascii_path(path: Path) -> bool:
    try:
        str(path).encode("ascii")
        return True
    except UnicodeEncodeError:
        return False


def write_nii_ascii_safe(image: sitk.Image, dst: Path) -> None:
    dst = Path(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    if _is_ascii_path(dst):
        sitk.WriteImage(image, str(dst), True)
        return
    with tempfile.TemporaryDirectory(prefix="spinodyne_nii_wr_") as tmp:
        tmp_path = Path(tmp) / "scan.nii.gz"
        sitk.WriteImage(image, str(tmp_path), True)
        shutil.move(str(tmp_path), str(dst))


def read_nii_ascii_safe(src: Path) -> sitk.Image:
    src = Path(src)
    if _is_ascii_path(src):
        return sitk.ReadImage(str(src))
    suffix = "".join(src.suffixes) or ".nii.gz"
    with tempfile.TemporaryDirectory(prefix="spinodyne_nii_rd_") as tmp:
        tmp_path = Path(tmp) / f"image{suffix}"
        shutil.copyfile(src, tmp_path)
        return sitk.ReadImage(str(tmp_path))


def series_cache_key(vol: SeriesVolume) -> str:
    study_uid = vol.meta.get("study_uid") or ""
    series_uid = vol.meta.get("series_uid") or ""
    if not study_uid or not series_uid:
        raise ValueError("原始 DICOM 缺少检查或序列 UID")
    return hashlib.sha256(f"{study_uid}\n{series_uid}".encode("utf-8")).hexdigest()[:32]


def resample_mask_to_reference(mask_img: sitk.Image, ref_img: sitk.Image) -> tuple[np.ndarray, bool]:
    """将掩码对齐到参考原始序列网格，返回 (bool_mask_KJI, exact_grid_match)。"""
    same_grid = (
        mask_img.GetSize() == ref_img.GetSize()
        and np.allclose(mask_img.GetSpacing(), ref_img.GetSpacing(), atol=1e-3)
        and np.allclose(mask_img.GetOrigin(), ref_img.GetOrigin(), atol=1e-2)
        and np.allclose(mask_img.GetDirection(), ref_img.GetDirection(), atol=1e-3)
    )
    if same_grid:
        return sitk.GetArrayFromImage(mask_img) > 0, True
    resampler = sitk.ResampleImageFilter()
    resampler.SetReferenceImage(ref_img)
    resampler.SetInterpolator(sitk.sitkNearestNeighbor)
    resampler.SetDefaultPixelValue(0)
    out = resampler.Execute(mask_img)
    return sitk.GetArrayFromImage(out) > 0, False


def filter_mask_by_level(
    pred_mask: np.ndarray,
    step2_path: Path | None,
    ref_img: sitk.Image,
    target_level: str,
) -> np.ndarray:
    """利用 step2 椎间盘分割掩码，按三维物理最近邻提取属于指定节段的 LDH 掩码。"""
    norm_lvl = normalize_level(target_level)
    target_label = LEVEL_TO_DISC_LABEL.get(norm_lvl)
    if (
        target_label is None
        or step2_path is None
        or not step2_path.is_file()
        or not np.any(pred_mask)
    ):
        return pred_mask
    s2_img = read_nii_ascii_safe(step2_path)
    resampler = sitk.ResampleImageFilter()
    resampler.SetReferenceImage(ref_img)
    resampler.SetInterpolator(sitk.sitkNearestNeighbor)
    resampler.SetDefaultPixelValue(0)
    s2_nat = sitk.GetArrayFromImage(resampler.Execute(s2_img))
    present_labels = [lbl for lbl in LEVEL_TO_DISC_LABEL.values() if np.any(s2_nat == lbl)]
    if target_label not in present_labels or len(present_labels) <= 1:
        return pred_mask

    def _phys_dist(lbl: int) -> np.ndarray:
        bin_img = sitk.GetImageFromArray((s2_nat == lbl).astype(np.uint8))
        bin_img.CopyInformation(ref_img)
        dist_img = sitk.SignedMaurerDistanceMap(
            bin_img, insideIsPositive=False, squaredDistance=False, useImageSpacing=True,
        )
        return np.maximum(sitk.GetArrayFromImage(dist_img), 0.0)

    target_dist = _phys_dist(target_label)
    keep = np.ones_like(pred_mask, dtype=bool)
    for other_lbl in present_labels:
        if other_lbl == target_label:
            continue
        keep &= (target_dist <= _phys_dist(other_lbl))
    return pred_mask & keep


def parse_stagea_decisions(stagea: dict | list | None) -> list[dict]:
    """统一解析 ldh_stagea/*.json，返回按概率降序排列的节段判定列表。"""
    if not stagea:
        return []
    items = stagea if isinstance(stagea, list) else (
        stagea.get("decisions") or stagea.get("discs") or stagea.get("results") or []
    )
    parsed: list[dict] = []
    if isinstance(items, list):
        for entry in items:
            if not isinstance(entry, dict):
                continue
            raw_lbl = entry.get("disc_label", entry.get("label", entry.get("level")))
            try:
                level = DISC_LABEL_TO_LEVEL.get(int(raw_lbl), normalize_level(str(raw_lbl)))
            except (TypeError, ValueError):
                level = normalize_level(str(raw_lbl or ""))
            prob = entry.get("prob", entry.get("probability", entry.get("score")))
            prob_f = float(prob) if isinstance(prob, (int, float)) else None
            positive = bool(entry.get("positive", entry.get("has_ldh", entry.get("has_LDH", False))))
            if not positive and prob_f is not None and prob_f >= 0.5:
                positive = True
            if level:
                parsed.append({
                    "level": level,
                    "disc_label": raw_lbl,
                    "prob": prob_f,
                    "positive": positive,
                })
    parsed.sort(key=lambda d: (not d["positive"], -(d["prob"] or 0.0)))
    return parsed


@dataclass(frozen=True)
class SpinodyneCachedResult:
    cache_dir: Path
    meta: dict
    ldh_path: Path
    step2_path: Path | None
    stagea: dict
    report: dict

    def preview_path(self, relpath: str) -> Path | None:
        """按 report.json 中的相对路径（如 previews/global/global_cobb_ss.png）定位本地标注图。"""
        if not relpath:
            return None
        cleaned = str(relpath).replace("\\", "/").lstrip("/")
        candidate = (self.cache_dir / cleaned).resolve()
        try:
            if not candidate.is_relative_to(self.cache_dir.resolve()):
                return None
        except ValueError:
            return None
        return candidate if candidate.is_file() else None

    @property
    def decisions(self) -> list[dict]:
        return parse_stagea_decisions(self.stagea)

    @property
    def detected_levels(self) -> list[str]:
        return [d["level"] for d in self.decisions if d["positive"]]

    @property
    def primary_level(self) -> str:
        pos = [d for d in self.decisions if d["positive"]]
        if pos:
            return pos[0]["level"]
        return self.decisions[0]["level"] if self.decisions else ""

    def load_mask(self, vol: SeriesVolume, *, level: str = "") -> tuple[np.ndarray, bool]:
        """读取 AI 原始 LDH 掩码并对齐到 vol 原始网格；指定 level 时仅保留该节段。"""
        ref_img = sitk_image(vol)
        ldh_img = read_nii_ascii_safe(self.ldh_path)
        mask, exact = resample_mask_to_reference(ldh_img, ref_img)
        if level:
            mask = filter_mask_by_level(mask, self.step2_path, ref_img, level)
        return mask, exact

    def load_overlay(self, vol: SeriesVolume) -> dict:
        """读取供画布独立叠加显示的 AI 标注包（不修改医生掩码）：
        含原始网格对齐后的 ldh_mask (bool K,J,I)、step2_labels (int16 K,J,I 或 None) 与检出摘要。"""
        ref_img = sitk_image(vol)
        ldh_img = read_nii_ascii_safe(self.ldh_path)
        ldh_mask, exact = resample_mask_to_reference(ldh_img, ref_img)
        step2_labels = None
        if self.step2_path is not None and self.step2_path.is_file():
            s2_img = read_nii_ascii_safe(self.step2_path)
            resampler = sitk.ResampleImageFilter()
            resampler.SetReferenceImage(ref_img)
            resampler.SetInterpolator(sitk.sitkNearestNeighbor)
            resampler.SetDefaultPixelValue(0)
            step2_labels = sitk.GetArrayFromImage(resampler.Execute(s2_img)).astype(np.int16)
        return {
            "ldh_mask": ldh_mask,
            "step2_labels": step2_labels,
            "grid_exact": exact,
            "detected_levels": self.detected_levels,
            "ai_level_volumes_mm3": dict(self.meta.get("ai_level_volumes_mm3") or {}),
            "ai_total_volume_mm3": self.meta.get("ai_total_volume_mm3"),
        }


class SpinodyneCache:
    """独立的 AI 原始结果缓存库（与医生正式测量目录隔离）。"""

    def __init__(self, cache_root: Path | str | None = None):
        cfg = spinodyne_settings()
        self.root = Path(cache_root) if cache_root is not None else Path(cfg["cache_root"])

    def series_dir(self, vol: SeriesVolume) -> Path:
        return self.root / series_cache_key(vol)

    def get(self, vol: SeriesVolume) -> SpinodyneCachedResult | None:
        sdir = self.series_dir(vol)
        meta_path = sdir / "ai_meta.json"
        ldh_path = sdir / "ldh_output.nii.gz"
        if not meta_path.is_file() or not ldh_path.is_file():
            return None
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if meta.get("series_uid") != vol.meta.get("series_uid"):
            return None
        step2_path = sdir / "step2_output.nii.gz"
        stagea_path = sdir / "stagea.json"
        report_path = sdir / "report.json"
        stagea = json.loads(stagea_path.read_text(encoding="utf-8")) if stagea_path.is_file() else {}
        report = json.loads(report_path.read_text(encoding="utf-8")) if report_path.is_file() else {}
        return SpinodyneCachedResult(
            cache_dir=sdir,
            meta=meta,
            ldh_path=ldh_path,
            step2_path=step2_path if step2_path.is_file() else None,
            stagea=stagea,
            report=report,
        )

    def store(
        self,
        vol: SeriesVolume,
        *,
        ldh_bytes: bytes,
        step2_bytes: bytes | None = None,
        stagea: dict | None = None,
        report: dict | None = None,
        previews_zip_bytes: bytes | None = None,
        previews_dir: Path | None = None,
        device: str = "",
        elapsed_sec: float | None = None,
        source: str = "remote_api",
    ) -> SpinodyneCachedResult:
        if not is_original_sagittal_t2(vol, require_pixels=True):
            raise ValueError("Spinodyne 仅支持原始矢状位 T2 序列")
        self.root.mkdir(parents=True, exist_ok=True)
        # The remote job runs outside this local publication lock. Serialize
        # cache writes with deletion so their folders and shared CSV agree.
        with measurement_root_lock(self.root):
            return self._store_locked(
                vol, ldh_bytes=ldh_bytes, step2_bytes=step2_bytes,
                stagea=stagea, report=report, previews_zip_bytes=previews_zip_bytes,
                previews_dir=previews_dir, device=device, elapsed_sec=elapsed_sec,
                source=source,
            )

    def _store_locked(
        self,
        vol: SeriesVolume,
        *,
        ldh_bytes: bytes,
        step2_bytes: bytes | None,
        stagea: dict | None,
        report: dict | None,
        previews_zip_bytes: bytes | None,
        previews_dir: Path | None,
        device: str,
        elapsed_sec: float | None,
        source: str,
    ) -> SpinodyneCachedResult:
        sdir = self.series_dir(vol)
        sdir.mkdir(parents=True, exist_ok=True)
        ldh_path = sdir / "ldh_output.nii.gz"
        ldh_path.write_bytes(ldh_bytes)
        step2_path: Path | None = None
        if step2_bytes:
            step2_path = sdir / "step2_output.nii.gz"
            step2_path.write_bytes(step2_bytes)
        stagea_obj = stagea or {}
        report_obj = report or {}
        (sdir / "stagea.json").write_text(
            json.dumps(stagea_obj, ensure_ascii=False, indent=2), encoding="utf-8",
        )
        (sdir / "report.json").write_text(
            json.dumps(report_obj, ensure_ascii=False, indent=2), encoding="utf-8",
        )
        dst_previews = sdir / "previews"
        if previews_zip_bytes:
            if dst_previews.is_dir():
                shutil.rmtree(dst_previews)
            dst_previews.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(suffix=".zip", delete=False) as tf:
                tf.write(previews_zip_bytes)
                tmp_zip = Path(tf.name)
            try:
                with zipfile.ZipFile(tmp_zip, "r") as zf:
                    for member in zf.infolist():
                        if member.is_dir():
                            continue
                        norm = member.filename.replace("\\", "/").lstrip("/")
                        if norm.startswith("previews/"):
                            norm = norm[len("previews/"):]
                        if not norm or ".." in Path(norm).parts:
                            continue
                        target = (dst_previews / norm).resolve()
                        if not target.is_relative_to(dst_previews.resolve()):
                            continue
                        target.parent.mkdir(parents=True, exist_ok=True)
                        target.write_bytes(zf.read(member))
            finally:
                tmp_zip.unlink(missing_ok=True)
        elif previews_dir is not None and Path(previews_dir).is_dir():
            if dst_previews.is_dir():
                shutil.rmtree(dst_previews)
            shutil.copytree(previews_dir, dst_previews)

        # 计算原始切片空间下 AI 总体积与按节段拆分体积（留作科研对比基线）
        ref_img = sitk_image(vol)
        ldh_img = read_nii_ascii_safe(ldh_path)
        mask_all, grid_exact = resample_mask_to_reference(ldh_img, ref_img)
        meas_all = measure_mask(vol, mask_all)
        per_level_volumes: dict[str, float] = {}
        for lvl in ("L4/5", "L5/S1"):
            sub_mask = filter_mask_by_level(mask_all, step2_path, ref_img, lvl)
            sub_meas = measure_mask(vol, sub_mask)
            per_level_volumes[lvl] = round(float(sub_meas["volume_mm3"] or 0.0), 2)

        decisions = parse_stagea_decisions(stagea_obj)
        detected = [d["level"] for d in decisions if d["positive"]]
        primary = decisions[0]["level"] if decisions else ""
        primary_prob = decisions[0]["prob"] if decisions else None
        now_iso = datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")
        key = series_cache_key(vol)
        meta = {
            "schema": "spinodyne_ai_cache_v1",
            "cached_at": now_iso,
            "series_hash": key,
            "study_uid": vol.meta.get("study_uid", ""),
            "series_uid": vol.meta.get("series_uid", ""),
            "patient_id": vol.meta.get("patient_id", ""),
            "study_date": vol.meta.get("study_date", ""),
            "series_description": vol.meta.get("series_description", ""),
            "grid_exact_match": bool(grid_exact),
            "detected_levels": detected,
            "primary_level": primary,
            "primary_prob": primary_prob,
            "ai_total_volume_mm3": round(float(meas_all["volume_mm3"] or 0.0), 2),
            "ai_level_volumes_mm3": per_level_volumes,
            "device": device,
            "elapsed_sec": round(float(elapsed_sec), 1) if elapsed_sec is not None else None,
            "source": source,
        }
        (sdir / "ai_meta.json").write_text(
            json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8",
        )
        self._update_ai_summary_csv_locked(meta, report_obj)
        return SpinodyneCachedResult(
            cache_dir=sdir,
            meta=meta,
            ldh_path=ldh_path,
            step2_path=step2_path,
            stagea=stagea_obj,
            report=report_obj,
        )

    def import_local_dir(self, vol: SeriesVolume, case_dir: Path | str) -> SpinodyneCachedResult:
        """离线导入已从服务器下载的结果目录（支持 pilot_results/case_XXX 结构）。"""
        base = Path(case_dir)
        ldh_file = next(
            (p for p in (
                *base.glob("infer_output/ldh_output/*.nii.gz"),
                *base.glob("ldh_output/*.nii.gz"),
                base / "ldh_output.nii.gz",
            ) if p.is_file()),
            None,
        )
        if ldh_file is None:
            raise FileNotFoundError(f"目录中找不到 ldh_output/*.nii.gz：{base}")
        step2_file = next(
            (p for p in (
                *base.glob("infer_output/step2_output/*.nii.gz"),
                *base.glob("step2_output/*.nii.gz"),
                base / "step2_output.nii.gz",
            ) if p.is_file()),
            None,
        )
        stagea_file = next(
            (p for p in (
                *base.glob("infer_output/ldh_stagea/*.json"),
                *base.glob("ldh_stagea/*.json"),
                base / "stagea.json",
            ) if p.is_file()),
            None,
        )
        report_file = next(
            (p for p in (
                base / "result" / "report.json",
                base / "result" / "clinical_report.json",
                base / "report.json",
            ) if p.is_file()),
            None,
        )
        previews_dir = next(
            (p for p in (base / "result" / "previews", base / "previews") if p.is_dir()),
            None,
        )
        return self.store(
            vol,
            ldh_bytes=ldh_file.read_bytes(),
            step2_bytes=step2_file.read_bytes() if step2_file else None,
            stagea=json.loads(stagea_file.read_text(encoding="utf-8")) if stagea_file else {},
            report=json.loads(report_file.read_text(encoding="utf-8")) if report_file else {},
            previews_dir=previews_dir,
            source=f"local_import:{base}",
        )

    def delete(self, vol: SeriesVolume) -> bool:
        """删除当前序列在独立缓存库中的 AI 原始标注与指标，并同步从 ai_summary.csv 移除。"""
        key = series_cache_key(vol)
        if not self.root.is_dir():
            return False
        with measurement_root_lock(self.root):
            sdir = self.root / key
            if sdir.resolve().parent != self.root.resolve():
                raise ValueError("AI 缓存目录超出配置的缓存根目录")
            existed = sdir.is_dir()
            # Keep the cache recoverable if Excel or another reader prevents
            # publishing the updated summary.
            with tempfile.TemporaryDirectory(prefix=".ai-delete-", dir=self.root) as temporary:
                pending = Path(temporary) / key
                if existed:
                    sdir.rename(pending)
                try:
                    self._remove_from_ai_summary_csv_locked(key)
                except Exception:
                    if existed:
                        pending.rename(sdir)
                    raise
            return existed

    def _remove_from_ai_summary_csv(self, series_hash: str) -> None:
        if not self.root.is_dir():
            return
        with measurement_root_lock(self.root):
            self._remove_from_ai_summary_csv_locked(series_hash)

    def _remove_from_ai_summary_csv_locked(self, series_hash: str) -> None:
        if not (self.root / "ai_summary.csv").is_file():
            return
        rows = self._read_ai_summary_csv()
        rows.pop(series_hash, None)
        self._write_ai_summary_csv(rows)

    def _read_ai_summary_csv(self) -> dict[str, dict]:
        rows = {}
        try:
            with (self.root / "ai_summary.csv").open("r", encoding="utf-8-sig", newline="") as stream:
                reader = csv.DictReader(stream)
                if reader.fieldnames is not None and "series_hash" not in reader.fieldnames:
                    raise ValueError("AI 总表缺少序列标识，无法安全更新")
                for row in reader:
                    if row.get("series_hash"):
                        rows[row["series_hash"]] = row
        except FileNotFoundError:
            pass
        return rows

    def _write_ai_summary_csv(self, rows: dict[str, dict]) -> None:
        with tempfile.TemporaryDirectory(prefix=".ai-summary-", dir=self.root) as temporary:
            staged = Path(temporary) / "ai_summary.csv"
            with staged.open("w", encoding="utf-8-sig", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=AI_SUMMARY_FIELDS)
                writer.writeheader()
                for key in sorted(rows):
                    writer.writerow({field: rows[key].get(field, "") for field in AI_SUMMARY_FIELDS})
            staged.replace(self.root / "ai_summary.csv")

    def _update_ai_summary_csv(self, meta: dict, report: dict) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        with measurement_root_lock(self.root):
            self._update_ai_summary_csv_locked(meta, report)

    def _update_ai_summary_csv_locked(self, meta: dict, report: dict) -> None:
        rows_by_hash = self._read_ai_summary_csv()
        gm = (report or {}).get("global_metrics") or {}
        lv = meta.get("ai_level_volumes_mm3") or {}
        disc_by_lvl: dict[str, dict] = {}
        for entry in (report or {}).get("discs") or []:
            if isinstance(entry, dict):
                lvl_key = normalize_level(str(entry.get("level") or entry.get("name") or ""))
                if lvl_key:
                    disc_by_lvl[lvl_key] = extract_disc_dhi(entry.get("dm"))
        l45_dhi = disc_by_lvl.get("L4/5") or {}
        l5s1_dhi = disc_by_lvl.get("L5/S1") or {}
        rows_by_hash[meta["series_hash"]] = {
            "cached_at": meta.get("cached_at", ""),
            "series_hash": meta.get("series_hash", ""),
            "patient_id": meta.get("patient_id", ""),
            "study_date": meta.get("study_date", ""),
            "series_uid": meta.get("series_uid", ""),
            "detected_levels": ",".join(meta.get("detected_levels") or []),
            "primary_level": meta.get("primary_level", ""),
            "primary_prob": (
                f"{meta['primary_prob']:.4f}" if isinstance(meta.get("primary_prob"), (int, float)) else ""
            ),
            "ai_total_volume_mm3": meta.get("ai_total_volume_mm3", ""),
            "ai_l45_volume_mm3": lv.get("L4/5", ""),
            "ai_l5s1_volume_mm3": lv.get("L5/S1", ""),
            "l45_dhi_original": l45_dhi.get("dhi_original", "") if l45_dhi.get("dhi_original") is not None else "",
            "l45_dhi_four_corner": l45_dhi.get("dhi_four_corner", "") if l45_dhi.get("dhi_four_corner") is not None else "",
            "l5s1_dhi_original": l5s1_dhi.get("dhi_original", "") if l5s1_dhi.get("dhi_original") is not None else "",
            "l5s1_dhi_four_corner": l5s1_dhi.get("dhi_four_corner", "") if l5s1_dhi.get("dhi_four_corner") is not None else "",
            "ll_deg": gm.get("ll_deg", ""),
            "ss_deg": gm.get("ss_deg", ""),
            "lsa_deg": gm.get("lsa_deg", ""),
            "pd_mm": gm.get("pd_mm", ""),
            "pa_mm2": gm.get("pa_mm2", ""),
            "par": gm.get("par", ""),
            "plr": gm.get("plr", ""),
            "device": meta.get("device", ""),
            "elapsed_sec": meta.get("elapsed_sec", ""),
            "source": meta.get("source", ""),
        }
        self._write_ai_summary_csv(rows_by_hash)


class SpinodyneClient:
    """对接服务器端极简推理服务（经 Future Terminal SSH 隧道访问 127.0.0.1:25025）。"""

    def __init__(
        self,
        base_url: str | None = None,
        token: str | None = None,
        timeout_sec: int | None = None,
        dhi_method: str | None = None,
    ):
        cfg = spinodyne_settings()
        self.base_url = (base_url if base_url is not None else cfg["base_url"]).rstrip("/")
        self.token = token if token is not None else cfg["token"]
        self.timeout_sec = int(timeout_sec if timeout_sec is not None else cfg["timeout_sec"])
        raw_method = str(dhi_method if dhi_method is not None else cfg.get("dhi_method", "original")).strip().lower()
        self.dhi_method = raw_method if raw_method in VALID_DHI_METHODS else "original"

    def _headers(self, extra: dict[str, str] | None = None) -> dict[str, str]:
        headers = {"Accept": "application/json"}
        if self.token:
            headers["Authorization"] = f"Bearer {self.token}"
        if extra:
            headers.update(extra)
        return headers

    def _request_bytes(
        self,
        method: str,
        path: str,
        *,
        data: bytes | None = None,
        headers: dict[str, str] | None = None,
        timeout: int = 30,
    ) -> bytes:
        url = f"{self.base_url}{path}"
        req = urllib.request.Request(
            url, data=data, headers=self._headers(headers), method=method,
        )
        # 访问 127.0.0.1 / localhost 隧道时显式绕过 Windows 系统代理，避免被本地代理工具误拦截
        opener = (
            urllib.request.build_opener(urllib.request.ProxyHandler({}))
            if self.base_url.startswith(("http://127.0.0.1", "http://localhost"))
            else urllib.request.build_opener()
        )
        try:
            with opener.open(req, timeout=timeout) as resp:
                return resp.read()
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", errors="replace")[:400]
            raise RuntimeError(f"服务器返回 HTTP {exc.code}: {body}") from exc
        except urllib.error.URLError as exc:
            raise ConnectionError(
                f"无法连接 Spinodyne 服务 ({self.base_url})：{exc.reason}。"
                "请确认 Future Terminal 本地转发隧道已开启且服务器推理服务正在运行。"
            ) from exc

    def _request_json(self, method: str, path: str, **kwargs) -> dict:
        raw = self._request_bytes(method, path, **kwargs)
        return json.loads(raw.decode("utf-8"))

    def health(self) -> dict:
        return self._request_json("GET", "/health", timeout=8)

    def submit_nifti(self, nii_path: Path, *, case_id: str = "scan", dhi_method: str | None = None) -> dict:
        method = str(dhi_method or self.dhi_method or "original").strip().lower()
        if method not in VALID_DHI_METHODS:
            method = "original"
        boundary = f"----DicomReaderSpinodyne{uuid4().hex}"
        file_bytes = Path(nii_path).read_bytes()
        filename = f"{case_id}.nii.gz"
        parts = [
            f"--{boundary}\r\n"
            f'Content-Disposition: form-data; name="dhi_method"\r\n\r\n'
            f"{method}\r\n".encode("utf-8"),
            f"--{boundary}\r\n"
            f'Content-Disposition: form-data; name="file"; filename="{filename}"\r\n'
            f"Content-Type: application/gzip\r\n\r\n".encode("utf-8"),
            file_bytes,
            f"\r\n--{boundary}--\r\n".encode("utf-8"),
        ]
        body = b"".join(parts)
        return self._request_json(
            "POST",
            "/v1/jobs",
            data=body,
            headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
            timeout=120,
        )

    def job_status(self, job_id: str) -> dict:
        return self._request_json("GET", f"/v1/jobs/{job_id}", timeout=15)

    def download_artifact(self, job_id: str, name: str) -> bytes:
        return self._request_bytes("GET", f"/v1/jobs/{job_id}/files/{name}", timeout=120)

    def run_volume(
        self,
        vol: SeriesVolume,
        *,
        cache: SpinodyneCache | None = None,
        dhi_method: str | None = None,
        progress_callback: Callable[[str], None] | None = None,
        should_cancel: Callable[[], bool] | None = None,
        poll_interval: float = 3.0,
    ) -> SpinodyneCachedResult:
        """导出匿名 NIfTI → 上传服务器 → 轮询至完成 → 下载掩码与报告并写入独立缓存。"""
        if not is_original_sagittal_t2(vol, require_pixels=True):
            raise ValueError("Spinodyne 仅支持原始矢状位 T2 序列")
        cache = cache or SpinodyneCache()
        report_progress = progress_callback or (lambda _msg: None)
        is_cancelled = should_cancel or (lambda: False)

        key = series_cache_key(vol)
        case_id = f"case_{key[:10]}"

        report_progress("正在导出匿名三维 NIfTI…")
        ref_img = sitk_image(vol)
        with tempfile.TemporaryDirectory(prefix="spinodyne_upload_") as tmp:
            nii_path = Path(tmp) / f"{case_id}.nii.gz"
            write_nii_ascii_safe(ref_img, nii_path)
            if is_cancelled():
                raise InterruptedError("已取消推理")
            report_progress("正在通过 SSH 隧道上传影像…")
            submitted = self.submit_nifti(nii_path, case_id=case_id, dhi_method=dhi_method)

        job_id = submitted["job_id"]
        started = time.monotonic()
        status_obj = submitted
        while True:
            if is_cancelled():
                raise InterruptedError("已取消推理（服务器任务可在后台自行结束）")
            state = status_obj.get("status", "")
            stage_msg = status_obj.get("stage") or state
            elapsed = int(time.monotonic() - started)
            if state == "success":
                break
            if state == "failed":
                raise RuntimeError(status_obj.get("error") or "服务器推理失败")
            if elapsed > self.timeout_sec:
                raise TimeoutError(f"等待服务器推理超时（>{self.timeout_sec}s）")
            queued = state in ("pending", "queued") or stage_msg == "queued"
            activity = "服务器排队中" if queued else "服务器推理中"
            if stage_msg in ("pending", "queued"):
                stage_msg = "等待服务器开始处理"
            report_progress(f"{activity}：{stage_msg}（提交后 {elapsed // 60:02d}:{elapsed % 60:02d}）")
            time.sleep(poll_interval)
            status_obj = self.job_status(job_id)

        report_progress("推理完成，正在下载掩码与定量指标…")
        ldh_bytes = self.download_artifact(job_id, "ldh_output.nii.gz")
        step2_bytes: bytes | None = None
        try:
            step2_bytes = self.download_artifact(job_id, "step2_output.nii.gz")
        except RuntimeError:
            step2_bytes = None
        stagea = json.loads(self.download_artifact(job_id, "stagea.json").decode("utf-8"))
        report = json.loads(self.download_artifact(job_id, "report.json").decode("utf-8"))
        previews_zip_bytes: bytes | None = None
        try:
            previews_zip_bytes = self.download_artifact(job_id, "previews.zip")
        except RuntimeError:
            previews_zip_bytes = None

        return cache.store(
            vol,
            ldh_bytes=ldh_bytes,
            step2_bytes=step2_bytes,
            stagea=stagea,
            report=report,
            previews_zip_bytes=previews_zip_bytes,
            device=str(status_obj.get("device") or ""),
            elapsed_sec=status_obj.get("elapsed_sec") or (time.monotonic() - started),
            source=f"remote:{self.base_url}",
        )
