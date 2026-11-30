# -*- coding: utf-8 -*-
"""腰椎间盘突出（临床显著突出物）分割训练集增量与全量导出引擎。

设计原则：
1. 与医生正式测量目录（measurement_root）及原始 DICOM 目录完全物理隔离，只读消费已核验的正体积定稿。
2. 原生输出 nnU-Net v2 标准结构（imagesTr / labelsTr / dataset.json / splits_final.json），开箱即训。
3. 零泄漏患者级分组（Patient-level K-Fold）：同一患者的基线与所有随访检查强制锁定在同一折。
4. 状态自洽（.dataset_sync_state.json）：自动处理新增、勾画重修覆盖、多节段合并、编码切换及失效记录清理。
"""
from __future__ import annotations

from contextlib import contextmanager
import csv
from dataclasses import dataclass, field
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from typing import Callable

import numpy as np
import SimpleITK as sitk

from . import catalog
from .config import (
    DATA_ROOT,
    save_training_dataset_settings,
    spinodyne_settings,
    training_dataset_settings,
)
from .exam_series import is_original_sagittal_t2
from .load import SeriesVolume, load_series
from .measurement_summary import measurement_records
from .measurements import MeasurementRef, MeasurementStore
from .spinodyne import SpinodyneCache, read_nii_ascii_safe, write_nii_ascii_safe

DATASET_NAME = "Dataset501_LumbarLDH"
STATE_FILENAME = ".dataset_sync_state.json"
ANON_MANIFEST_FILENAME = "manifest_anon.csv"
LOCAL_MANIFEST_FILENAME = "manifest_本地溯源勿上传.csv"
README_FILENAME = "README_使用说明.txt"
_STATE_VERSION = 1

# 解剖自上而下固定顺序与多分类编码（严格连续整数 0..6，符合 nnU-Net v2 要求）
ORDERED_LEVELS: tuple[str, ...] = ("T12/L1", "L1/2", "L2/3", "L3/4", "L4/5", "L5/S1")
LEVEL_TO_CLASS_ID: dict[str, int] = {lvl: idx for idx, lvl in enumerate(ORDERED_LEVELS, start=1)}
LABEL_MAPS: dict[str, dict[str, int]] = {
    "binary": {
        "background": 0,
        "disc_herniation": 1,
    },
    "multi_level": {
        "background": 0,
        "T12_L1": 1,
        "L1_2": 2,
        "L2_3": 3,
        "L3_4": 4,
        "L4_5": 5,
        "L5_S1": 6,
    },
}

ANON_MANIFEST_FIELDS = [
    "case_id",
    "anon_patient_id",
    "annotated_levels",
    "n_levels",
    "label_mode",
    "total_volume_mm3",
    "total_voxels",
    "n_positive_slices",
    "shape_KJI",
    "spacing_IJK_mm",
    "slice_thickness_mm",
    "center_spacing_mm",
    "field_strength_T",
    "manufacturer",
    "has_legacy_slicer",
    "has_spine_prior",
    "exported_at",
]

LOCAL_MANIFEST_FIELDS = [
    "case_id",
    "anon_patient_id",
    "patient_id",
    "patient_name",
    "study_date",
    "study_uid",
    "series_uid",
    "annotated_levels",
    "raters",
    "total_volume_mm3",
    "level_volumes_mm3",
    "revision_ids",
    "sources",
    "has_spine_prior",
    "image_file",
    "label_file",
    "exported_at",
]


@dataclass(frozen=True)
class DatasetSyncReport:
    dataset_root: Path
    total_cases: int
    total_patients: int
    written_cases: int
    skipped_unchanged: int
    removed_cases: int
    skipped_invalid: int
    last_case_id: str = ""
    warnings: tuple[str, ...] = field(default_factory=tuple)


@contextmanager
def _dataset_lock(root: Path):
    root.mkdir(parents=True, exist_ok=True)
    lock_file = root / ".dataset-sync.lock"
    with lock_file.open("a+b") as stream:
        if os.name == "nt":
            import msvcrt

            stream.seek(0)
            msvcrt.locking(stream.fileno(), msvcrt.LK_LOCK, 1)
            try:
                yield
            finally:
                stream.seek(0)
                msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl

            fcntl.flock(stream, fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(stream, fcntl.LOCK_UN)


def _atomic_write_text(dst: Path, content: str, *, encoding: str = "utf-8") -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".ds_wr_", dir=dst.parent) as tmp:
        staged = Path(tmp) / dst.name
        staged.write_text(content, encoding=encoding)
        staged.replace(dst)


def _series_key(study_uid: str, series_uid: str) -> str:
    return hashlib.sha256(f"{study_uid}\n{series_uid}".encode("utf-8")).hexdigest()[:32]


def _patient_group_key(
    *,
    patient_id: str = "",
    patient_name: str = "",
    patient_birth_date: str = "",
    study_uid: str = "",
    catalog_group: str = "",
) -> str:
    if catalog_group:
        return f"cat:{catalog_group}"
    pid = (patient_id or "").strip().upper()
    if pid:
        return f"pid:{pid}"
    pname = (patient_name or "").strip().upper()
    pbirth = (patient_birth_date or "").strip()
    if pname:
        return f"name:{pname}|{pbirth}"
    return f"study:{study_uid}"


def _anon_patient_id(group_key: str) -> str:
    digest = hashlib.sha256(f"DicomReader_LDH_Anon\n{group_key}".encode("utf-8")).hexdigest()[:10]
    return f"P_{digest}"


def validate_dataset_root(
    dataset_root: str | Path,
    store: MeasurementStore,
    data_root: str | Path | None = None,
) -> Path:
    """校验训练集导出目录不与原始 DICOM 目录、正式测量目录或 AI 缓存目录互相覆盖或包含。"""
    cleaned = str(dataset_root or "").strip()
    if not cleaned:
        raise ValueError("请选择训练集保存目录")
    target = Path(cleaned).resolve()
    protected: list[tuple[str, Path]] = [("正式测量保存目录", store.root.resolve())]
    for hroot in store.history_roots:
        protected.append(("历史测量目录", hroot.resolve()))
    if store.legacy_root is not None:
        protected.append(("Slicer 历史测量目录", store.legacy_root.resolve()))
    if data_root is not None and str(data_root).strip():
        protected.append(("原始 DICOM 影像目录", Path(data_root).resolve()))
    spino_root = spinodyne_settings().get("cache_root")
    if spino_root:
        protected.append(("Spinodyne AI 缓存目录", Path(spino_root).resolve()))

    for title, other in protected:
        if target == other or target.is_relative_to(other) or other.is_relative_to(target):
            raise ValueError(
                f"训练集目录不能与「{title}」相同或互相包含（{other}），请选择独立的专用文件夹。"
            )
    return target


def resolve_active_positive_refs(
    store: MeasurementStore,
    vol_or_stub,
    *,
    include_legacy: bool = True,
    errors: list[str] | None = None,
) -> list[MeasurementRef]:
    """按每个节段最新修订优先规则，解析当前序列全部有效正体积勾画引用。

    若某节段最新修订已被改为草稿（draft）或确认完全重吸收（zero），旧版阳性或历史阳性自动被遮蔽，绝不复活。
    """
    refs = store.list_records(vol_or_stub, errors=errors)
    seen_levels: set[str] = set()
    chosen: list[MeasurementRef] = []
    for ref in refs:
        rec = ref.record
        level = str(rec.get("level") or "").strip()
        if not level or level in seen_levels:
            continue
        seen_levels.add(level)
        if ref.legacy and not include_legacy:
            continue
        try:
            vol_val = float(rec.get("volume_mm3") or 0.0)
        except (TypeError, ValueError):
            vol_val = 0.0
        if rec.get("kind") == "positive" and rec.get("status") == "measured" and vol_val > 0:
            chosen.append(ref)
    chosen.sort(key=lambda r: ORDERED_LEVELS.index(r.record["level"])
                if r.record.get("level") in ORDERED_LEVELS else 99)
    return chosen


def _revisions_signature(refs: list[MeasurementRef]) -> list[dict]:
    sig = []
    for ref in refs:
        rec = ref.record
        sha = rec.get("segmentation_sha256") or ""
        if not sha and ref.segmentation_path.is_file():
            st = ref.segmentation_path.stat()
            sha = f"stat:{st.st_size}:{st.st_mtime_ns}"
        sig.append({
            "level": rec.get("level", ""),
            "revision_id": ref.revision_id,
            "sha": sha,
            "legacy": bool(ref.legacy),
        })
    return sig


def _step2_signature(spino_cache: SpinodyneCache | None, study_uid: str, series_uid: str, enabled: bool) -> str:
    if not enabled or spino_cache is None:
        return "disabled"
    key = _series_key(study_uid, series_uid)
    sdir = spino_cache.root / key
    meta_path = sdir / "ai_meta.json"
    step2_path = sdir / "step2_output.nii.gz"
    if not meta_path.is_file() or not step2_path.is_file():
        return "none"
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if meta.get("series_uid") != series_uid:
            return "none"
        st = step2_path.stat()
        return f"step2:{st.st_size}:{st.st_mtime_ns}"
    except (OSError, ValueError):
        return "none"


def _sitk_image_for_training(vol: SeriesVolume) -> sitk.Image:
    if vol.grid is None:
        raise ValueError(vol.grid_error or "缺少可核验的规则三维网格")
    if vol.array is None:
        raise ValueError("未加载原始 DICOM 像素")
    arr = vol.array
    if arr.dtype.kind == "f":
        arr = arr.astype(np.float32, copy=False)
    elif arr.dtype not in (np.uint8, np.int8, np.uint16, np.int16, np.int32):
        arr = arr.astype(np.float32)
    img = sitk.GetImageFromArray(arr)
    img.SetOrigin(vol.grid.origin)
    img.SetSpacing(vol.grid.spacing)
    img.SetDirection(vol.grid.direction)
    return img


def _build_combined_label(
    masks_by_level: list[tuple[str, np.ndarray]],
    shape: tuple[int, int, int],
    label_mode: str,
) -> np.ndarray:
    label = np.zeros(shape, dtype=np.uint8)
    if label_mode == "binary":
        for _lvl, m in masks_by_level:
            label[m] = 1
    elif label_mode == "multi_level":
        for lvl, m in masks_by_level:
            cls_id = LEVEL_TO_CLASS_ID.get(lvl)
            if cls_id is not None:
                label[m] = np.uint8(cls_id)
    else:
        raise ValueError(f"不支持的标签编码方式：{label_mode}")
    return label


def _build_patient_folds(entries: list[dict], max_folds: int = 5) -> list[dict[str, list[str]]]:
    """按患者匿名组贪心均衡切分 K 折交叉验证，确保同一患者不同随访期绝不跨折泄漏。"""
    groups: dict[str, list[str]] = {}
    for item in sorted(entries, key=lambda d: d["case_id"]):
        groups.setdefault(item["anon_patient_id"], []).append(item["case_id"])
    n_groups = len(groups)
    if n_groups < 2:
        return []
    k = min(max_folds, n_groups)
    # 按每位患者的检查数量降序、再按匿名 ID 字典序排列，确定性分配到当前样本最少的折
    ordered_groups = sorted(groups.items(), key=lambda kv: (-len(kv[1]), kv[0]))
    buckets: list[list[str]] = [[] for _ in range(k)]
    bucket_sizes = [0] * k
    for _pid, case_ids in ordered_groups:
        target_fold = min(range(k), key=lambda idx: (bucket_sizes[idx], idx))
        buckets[target_fold].extend(case_ids)
        bucket_sizes[target_fold] += len(case_ids)

    all_cases = [item["case_id"] for item in sorted(entries, key=lambda d: d["case_id"])]
    splits = []
    for fold_idx in range(k):
        val_set = set(buckets[fold_idx])
        val_cases = sorted(buckets[fold_idx])
        train_cases = [cid for cid in all_cases if cid not in val_set]
        splits.append({"train": train_cases, "val": val_cases})
    return splits


def _readme_text(label_mode: str) -> str:
    mode_desc = (
        "合并二值（0=背景/无临床意义膨出，1=临床显著突出物）"
        if label_mode == "binary"
        else "按节段多分类（0=背景，1=T12/L1，2=L1/2，3=L2/3，4=L3/4，5=L4/5，6=L5/S1）"
    )
    return (
        "====================================================================\n"
        "  DicomReader 导出的腰椎间盘突出（临床显著突出物）分割训练数据集\n"
        "====================================================================\n\n"
        f"当前标签编码：{mode_desc}\n\n"
        "目录说明：\n"
        "  1. imagesTr/           原始矢状位 T2 MRI（.nii.gz，保留精确患者 LPS 物理坐标，已剥离患者隐私头）\n"
        "  2. labelsTr/           医生审定突出物分割掩膜（uint8，与 imagesTr 体素网格严格一一对齐）\n"
        "  3. spinePriorTr/       [可选] 本地已缓存的 TotalSpineSeg 椎体/椎间盘结构分割掩膜（供局部裁剪训练使用）\n"
        "  4. dataset.json        nnU-Net v2 标准数据集描述文件\n"
        "  5. splits_final.json   按【患者】分组生成的交叉验证划分（同一患者多次随访锁定在同一折，防止跨期泄漏）\n"
        "  6. manifest_anon.csv   纯脱敏元数据表（可随影像与标签一同上传至训练服务器）\n"
        "  7. manifest_本地溯源勿上传.csv  本地病案溯源对照表（含患者姓名/ID/日期，请勿外传！）\n\n"
        "直接用于 nnU-Net v2 训练方法：\n"
        "  将 imagesTr、labelsTr、dataset.json 复制到 $nnUNet_raw/Dataset501_LumbarLDH/，\n"
        "  运行 nnUNetv2_plan_and_preprocess -d 501 --verify_dataset_integrity 后，\n"
        "  可将 splits_final.json 放入 $nnUNet_preprocessed/Dataset501_LumbarLDH/ 直接开始训练。\n"
    )


class TrainingDatasetExporter:
    """管理单个分割训练集目录的增量同步（单序列保存触发）与全量对账同步。"""

    def __init__(
        self,
        *,
        dataset_root: str | Path | None = None,
        label_mode: str | None = None,
        include_legacy: bool | None = None,
        include_spine_prior: bool | None = None,
        spinodyne_cache: SpinodyneCache | None = None,
    ):
        cfg = training_dataset_settings()
        self.dataset_root = Path(dataset_root if dataset_root is not None else cfg["dataset_root"])
        self.label_mode = label_mode if label_mode is not None else cfg["label_mode"]
        if self.label_mode not in LABEL_MAPS:
            raise ValueError(f"不支持的标签编码方式：{self.label_mode}")
        self.include_legacy = bool(cfg["include_legacy"] if include_legacy is None else include_legacy)
        self.include_spine_prior = bool(
            cfg["include_spine_prior"] if include_spine_prior is None else include_spine_prior
        )
        self.spinodyne_cache = spinodyne_cache if spinodyne_cache is not None else SpinodyneCache()

    def _load_state_unlocked(self) -> dict:
        state_path = self.dataset_root / STATE_FILENAME
        if state_path.is_file():
            try:
                raw = json.loads(state_path.read_text(encoding="utf-8"))
                if (
                    isinstance(raw, dict)
                    and raw.get("version") == _STATE_VERSION
                    and isinstance(raw.get("case_id_by_series"), dict)
                    and isinstance(raw.get("cases"), dict)
                ):
                    return raw
            except (OSError, ValueError, json.JSONDecodeError):
                pass
        return {
            "version": _STATE_VERSION,
            "next_index": 1,
            "label_mode": self.label_mode,
            "include_legacy": self.include_legacy,
            "include_spine_prior": self.include_spine_prior,
            "case_id_by_series": {},
            "cases": {},
        }

    def _assign_case_id_unlocked(self, state: dict, s_key: str) -> str:
        mapping: dict[str, str] = state["case_id_by_series"]
        if s_key in mapping:
            return mapping[s_key]
        used = set(mapping.values())
        idx = max(1, int(state.get("next_index") or 1))
        while f"LDH_{idx:04d}" in used:
            idx += 1
        case_id = f"LDH_{idx:04d}"
        mapping[s_key] = case_id
        state["next_index"] = idx + 1
        return case_id

    def _remove_case_files_unlocked(self, case_id: str) -> None:
        for rel in (
            Path("imagesTr") / f"{case_id}_0000.nii.gz",
            Path("labelsTr") / f"{case_id}.nii.gz",
            Path("spinePriorTr") / f"{case_id}_step2.nii.gz",
        ):
            (self.dataset_root / rel).unlink(missing_ok=True)

    def _case_files_exist_unlocked(self, case_id: str, has_spine_prior: bool) -> bool:
        img_ok = (self.dataset_root / "imagesTr" / f"{case_id}_0000.nii.gz").is_file()
        lbl_ok = (self.dataset_root / "labelsTr" / f"{case_id}.nii.gz").is_file()
        if not (img_ok and lbl_ok):
            return False
        if self.include_spine_prior and has_spine_prior:
            return (self.dataset_root / "spinePriorTr" / f"{case_id}_step2.nii.gz").is_file()
        return True

    def _export_one_volume_unlocked(
        self,
        state: dict,
        vol: SeriesVolume,
        store: MeasurementStore,
        chosen_refs: list[MeasurementRef],
        *,
        catalog_group: str = "",
    ) -> tuple[dict | None, str]:
        """导出单个已加载像素的序列，返回 (case_entry_dict, error_msg)。"""
        if not is_original_sagittal_t2(vol, require_pixels=True):
            return None, "不是可导出的原始矢状位 T2 序列"
        if vol.grid is None:
            return None, vol.grid_error or "切片缺少规则三维物理网格"

        study_uid = vol.meta.get("study_uid") or ""
        series_uid = vol.meta.get("series_uid") or ""
        if not study_uid or not series_uid:
            return None, "缺少检查或序列 UID"

        opened_masks: list[tuple[str, np.ndarray]] = []
        opened_records: list[tuple[dict, bool]] = []
        for ref in chosen_refs:
            try:
                saved = store.open(vol, ref)
            except (OSError, ValueError, RuntimeError) as exc:
                return None, f"勾画核验未通过（{ref.record.get('level', '')}）：{exc}"
            if saved is None or saved.record.get("kind") != "positive" or saved.record.get("status") != "measured":
                continue
            if not np.any(saved.mask):
                continue
            opened_masks.append((saved.record["level"], saved.mask))
            opened_records.append((saved.record, ref.legacy))

        if not opened_masks:
            return None, ""

        s_key = _series_key(study_uid, series_uid)
        case_id = self._assign_case_id_unlocked(state, s_key)

        images_dir = self.dataset_root / "imagesTr"
        labels_dir = self.dataset_root / "labelsTr"
        images_dir.mkdir(parents=True, exist_ok=True)
        labels_dir.mkdir(parents=True, exist_ok=True)

        img_sitk = _sitk_image_for_training(vol)
        img_path = images_dir / f"{case_id}_0000.nii.gz"
        prev_entry = state["cases"].get(s_key)
        img_sig = [
            series_uid,
            list(vol.array.shape),
            [round(float(v), 6) for v in vol.grid.origin],
            [round(float(v), 6) for v in vol.grid.spacing],
            [round(float(v), 6) for v in vol.grid.direction],
            int(vol.repair.n_broken),
        ]
        if not (img_path.is_file() and prev_entry and prev_entry.get("image_sig") == img_sig):
            write_nii_ascii_safe(img_sitk, img_path)

        label_arr = _build_combined_label(opened_masks, vol.array.shape, self.label_mode)
        lbl_sitk = sitk.GetImageFromArray(label_arr)
        lbl_sitk.CopyInformation(img_sitk)
        lbl_path = labels_dir / f"{case_id}.nii.gz"
        write_nii_ascii_safe(lbl_sitk, lbl_path)

        has_prior = False
        prior_path = self.dataset_root / "spinePriorTr" / f"{case_id}_step2.nii.gz"
        if self.include_spine_prior and self.spinodyne_cache is not None:
            cached = None
            try:
                cached = self.spinodyne_cache.get(vol)
            except Exception:  # noqa: BLE001
                cached = None
            if cached is not None and cached.step2_path is not None and cached.step2_path.is_file():
                try:
                    s2_img = read_nii_ascii_safe(cached.step2_path)
                    resampler = sitk.ResampleImageFilter()
                    resampler.SetReferenceImage(img_sitk)
                    resampler.SetInterpolator(sitk.sitkNearestNeighbor)
                    resampler.SetDefaultPixelValue(0)
                    aligned = sitk.Cast(resampler.Execute(s2_img), sitk.sitkInt16)
                    aligned.CopyInformation(img_sitk)
                    write_nii_ascii_safe(aligned, prior_path)
                    has_prior = True
                except Exception:  # noqa: BLE001
                    prior_path.unlink(missing_ok=True)
            else:
                prior_path.unlink(missing_ok=True)
        else:
            prior_path.unlink(missing_ok=True)

        first_source = opened_records[0][0].get("source") or {}
        patient_id = str(vol.meta.get("patient_id") or first_source.get("patient_id") or "")
        patient_name = str(first_source.get("patient_name") or vol.meta.get("patient_name") or "")
        patient_birth = str(vol.meta.get("patient_birth_date") or first_source.get("patient_birth_date") or "")
        study_date = str(vol.meta.get("study_date") or first_source.get("study_date") or "")

        # 若增量同步时已知存在同一患者的历史分组，优先沿用避免分组跳变
        prev_group = (
            prev_entry.get("group_key")
            if prev_entry and str(prev_entry.get("group_key", "")).startswith("cat:") and not catalog_group
            else ""
        )
        group_key = prev_group or _patient_group_key(
            patient_id=patient_id,
            patient_name=patient_name,
            patient_birth_date=patient_birth,
            study_uid=study_uid,
            catalog_group=catalog_group,
        )
        anon_pid = _anon_patient_id(group_key)

        levels = [rec["level"] for rec, _leg in opened_records]
        raters = list(dict.fromkeys(rec.get("rater", "") for rec, _leg in opened_records if rec.get("rater")))
        total_vol = round(sum(float(rec.get("volume_mm3") or 0.0) for rec, _leg in opened_records), 2)
        level_vols = ";".join(
            f"{rec['level']}:{float(rec.get('volume_mm3') or 0.0):.2f}" for rec, _leg in opened_records
        )
        union_mask = label_arr > 0
        total_voxels = int(np.count_nonzero(union_mask))
        pos_slices = int(np.count_nonzero(np.any(union_mask, axis=(1, 2))))
        now_iso = datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")

        entry = {
            "series_key": s_key,
            "case_id": case_id,
            "group_key": group_key,
            "anon_patient_id": anon_pid,
            "patient_id": patient_id,
            "patient_name": patient_name,
            "study_date": study_date,
            "study_uid": study_uid,
            "series_uid": series_uid,
            "annotated_levels": ";".join(levels),
            "n_levels": len(levels),
            "raters": ";".join(raters),
            "total_volume_mm3": total_vol,
            "level_volumes_mm3": level_vols,
            "total_voxels": total_voxels,
            "n_positive_slices": pos_slices,
            "shape_KJI": "x".join(str(x) for x in vol.array.shape),
            "spacing_IJK_mm": "x".join(f"{float(x):.4f}" for x in vol.grid.spacing),
            "slice_thickness_mm": vol.slices[0].thickness_mm if vol.slices else None,
            "center_spacing_mm": round(float(vol.grid.step_mm), 4),
            "field_strength_T": str(vol.meta.get("magnetic_field_strength") or ""),
            "manufacturer": str(vol.meta.get("manufacturer") or ""),
            "has_legacy_slicer": any(leg for _rec, leg in opened_records),
            "has_spine_prior": has_prior,
            "revision_ids": ";".join(rec["revision_id"] for rec, _leg in opened_records),
            "sources": ";".join("legacy_slicer" if leg else "dicom_reader" for _rec, leg in opened_records),
            "revisions_sig": _revisions_signature(chosen_refs),
            "prior_sig": _step2_signature(self.spinodyne_cache, study_uid, series_uid, self.include_spine_prior),
            "image_sig": img_sig,
            "label_mode": self.label_mode,
            "exported_at": now_iso,
        }
        return entry, ""

    def _publish_metadata_unlocked(self, state: dict) -> None:
        self.dataset_root.mkdir(parents=True, exist_ok=True)
        (self.dataset_root / "imagesTr").mkdir(parents=True, exist_ok=True)
        (self.dataset_root / "labelsTr").mkdir(parents=True, exist_ok=True)
        if not self.include_spine_prior:
            prior_dir = self.dataset_root / "spinePriorTr"
            if prior_dir.is_dir():
                shutil.rmtree(prior_dir, ignore_errors=True)

        entries = sorted(state["cases"].values(), key=lambda d: d["case_id"])
        dataset_json = {
            "channel_names": {"0": "T2w_Sagittal"},
            "labels": LABEL_MAPS[self.label_mode],
            "numTraining": len(entries),
            "file_ending": ".nii.gz",
            "name": DATASET_NAME,
            "description": (
                "Clinically significant lumbar disc herniation sagittal T2w MRI dataset "
                "curated in DicomReader"
            ),
            "overwrite_image_reader_writer": "SimpleITKIO",
        }
        _atomic_write_text(
            self.dataset_root / "dataset.json",
            json.dumps(dataset_json, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )

        splits = _build_patient_folds(entries)
        splits_path = self.dataset_root / "splits_final.json"
        if splits:
            _atomic_write_text(
                splits_path,
                json.dumps(splits, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
        else:
            splits_path.unlink(missing_ok=True)

        # 1. 纯脱敏元数据表（ASCII/UTF-8，安全上传）
        with TemporaryDirectory(prefix=".ds_csv_", dir=self.dataset_root) as tmp:
            anon_tmp = Path(tmp) / ANON_MANIFEST_FILENAME
            with anon_tmp.open("w", encoding="utf-8", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=ANON_MANIFEST_FIELDS)
                writer.writeheader()
                for item in entries:
                    writer.writerow({
                        "case_id": item["case_id"],
                        "anon_patient_id": item["anon_patient_id"],
                        "annotated_levels": item["annotated_levels"],
                        "n_levels": item["n_levels"],
                        "label_mode": self.label_mode,
                        "total_volume_mm3": item["total_volume_mm3"],
                        "total_voxels": item["total_voxels"],
                        "n_positive_slices": item["n_positive_slices"],
                        "shape_KJI": item["shape_KJI"],
                        "spacing_IJK_mm": item["spacing_IJK_mm"],
                        "slice_thickness_mm": item.get("slice_thickness_mm") or "",
                        "center_spacing_mm": item["center_spacing_mm"],
                        "field_strength_T": item.get("field_strength_T", ""),
                        "manufacturer": item.get("manufacturer", ""),
                        "has_legacy_slicer": int(bool(item.get("has_legacy_slicer"))),
                        "has_spine_prior": int(bool(item.get("has_spine_prior"))),
                        "exported_at": item["exported_at"],
                    })
            anon_tmp.replace(self.dataset_root / ANON_MANIFEST_FILENAME)

            local_tmp = Path(tmp) / LOCAL_MANIFEST_FILENAME
            with local_tmp.open("w", encoding="utf-8-sig", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=LOCAL_MANIFEST_FIELDS)
                writer.writeheader()
                for item in entries:
                    cid = item["case_id"]
                    writer.writerow({
                        "case_id": cid,
                        "anon_patient_id": item["anon_patient_id"],
                        "patient_id": item.get("patient_id", ""),
                        "patient_name": item.get("patient_name", ""),
                        "study_date": item.get("study_date", ""),
                        "study_uid": item["study_uid"],
                        "series_uid": item["series_uid"],
                        "annotated_levels": item["annotated_levels"],
                        "raters": item.get("raters", ""),
                        "total_volume_mm3": item["total_volume_mm3"],
                        "level_volumes_mm3": item.get("level_volumes_mm3", ""),
                        "revision_ids": item.get("revision_ids", ""),
                        "sources": item.get("sources", ""),
                        "has_spine_prior": int(bool(item.get("has_spine_prior"))),
                        "image_file": f"imagesTr/{cid}_0000.nii.gz",
                        "label_file": f"labelsTr/{cid}.nii.gz",
                        "exported_at": item["exported_at"],
                    })
            local_tmp.replace(self.dataset_root / LOCAL_MANIFEST_FILENAME)

        _atomic_write_text(self.dataset_root / README_FILENAME, _readme_text(self.label_mode), encoding="utf-8")

        state["label_mode"] = self.label_mode
        state["include_legacy"] = self.include_legacy
        state["include_spine_prior"] = self.include_spine_prior
        _atomic_write_text(
            self.dataset_root / STATE_FILENAME,
            json.dumps(state, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )

    def sync_volume(
        self,
        vol: SeriesVolume,
        store: MeasurementStore,
        *,
        data_root: str | Path | None = None,
    ) -> DatasetSyncReport:
        """单序列轻量增量同步（供保存测量后在后台毫秒级静默调用，无需扫描全盘目录）。"""
        target_root = validate_dataset_root(self.dataset_root, store, data_root)
        self.dataset_root = target_root
        study_uid = vol.meta.get("study_uid") or ""
        series_uid = vol.meta.get("series_uid") or ""
        if not study_uid or not series_uid:
            raise ValueError("原始序列缺少检查或序列 UID")

        s_key = _series_key(study_uid, series_uid)
        warnings: list[str] = []
        need_full_reconcile = False
        with _dataset_lock(self.dataset_root):
            state = self._load_state_unlocked()
            if state["cases"] and (
                state.get("label_mode") != self.label_mode
                or state.get("include_legacy") != self.include_legacy
                or state.get("include_spine_prior") != self.include_spine_prior
            ):
                need_full_reconcile = True
        if need_full_reconcile and data_root is not None and Path(data_root).is_dir():
            return self.sync_all(store, data_root=data_root)

        with _dataset_lock(self.dataset_root):
            state = self._load_state_unlocked()
            problems: list[str] = []
            chosen_refs = resolve_active_positive_refs(
                store, vol, include_legacy=self.include_legacy, errors=problems,
            )
            warnings.extend(problems)

            written = removed = skipped = 0
            last_case_id = ""

            if not chosen_refs:
                existing = state["cases"].pop(s_key, None)
                if existing is not None:
                    self._remove_case_files_unlocked(existing["case_id"])
                    removed = 1
                    self._publish_metadata_unlocked(state)
                entries = list(state["cases"].values())
                patients = {item["anon_patient_id"] for item in entries}
                return DatasetSyncReport(
                    dataset_root=self.dataset_root,
                    total_cases=len(entries),
                    total_patients=len(patients),
                    written_cases=0,
                    skipped_unchanged=0,
                    removed_cases=removed,
                    skipped_invalid=0,
                    last_case_id="",
                    warnings=tuple(warnings),
                )

            entry, err = self._export_one_volume_unlocked(state, vol, store, chosen_refs)
            if err:
                warnings.append(err)
                existing = state["cases"].pop(s_key, None)
                if existing is not None:
                    self._remove_case_files_unlocked(existing["case_id"])
                    removed = 1
                    self._publish_metadata_unlocked(state)
            elif entry is not None:
                state["cases"][s_key] = entry
                written = 1
                last_case_id = entry["case_id"]
                self._publish_metadata_unlocked(state)

            entries = list(state["cases"].values())
            patients = {item["anon_patient_id"] for item in entries}
            return DatasetSyncReport(
                dataset_root=self.dataset_root,
                total_cases=len(entries),
                total_patients=len(patients),
                written_cases=written,
                skipped_unchanged=skipped,
                removed_cases=removed,
                skipped_invalid=1 if err else 0,
                last_case_id=last_case_id,
                warnings=tuple(warnings),
            )

    def sync_all(
        self,
        store: MeasurementStore,
        *,
        data_root: str | Path | None = None,
        progress_callback: Callable[[int, int, str], None] | None = None,
        should_cancel: Callable[[], bool] | None = None,
    ) -> DatasetSyncReport:
        """扫描当前与历史测量目录，对账导出全部有效阳性勾画，并自动清理已失效或取消勾选的旧样本。"""
        actual_data_root = Path(data_root if data_root is not None else DATA_ROOT)
        target_root = validate_dataset_root(self.dataset_root, store, actual_data_root)
        self.dataset_root = target_root

        def check_cancel():
            if should_cancel is not None and should_cancel():
                raise InterruptedError("已取消训练集同步")

        check_cancel()
        if progress_callback is not None:
            progress_callback(0, 1, "正在检索测量记录…")

        # 1. 收集所有候选序列 UID（含正式目录、历史只读目录及可选 Slicer 历史表）
        candidate_series_uids: set[str] = set()
        for m_root in (store.root, *store.history_roots):
            if not m_root.is_dir():
                continue
            try:
                for _path, rec in measurement_records(m_root):
                    src = rec.get("source") or {}
                    suid = str(src.get("series_uid") or "").strip()
                    if suid:
                        candidate_series_uids.add(suid)
            except OSError:
                continue

        if self.include_legacy and store.legacy_root is not None:
            legacy_csv = store.legacy_root / "measurements.csv"
            if legacy_csv.is_file():
                try:
                    with legacy_csv.open(encoding="utf-8-sig", newline="") as stream:
                        for row in csv.DictReader(stream):
                            suid = str(row.get("series_uid") or "").strip()
                            if suid:
                                candidate_series_uids.add(suid)
                except OSError:
                    pass

        check_cancel()
        # 2. 从目录索引定位候选序列所在文件夹与患者分组标识
        series_locations: dict[str, dict] = {}
        study_to_catalog_group: dict[str, str] = {}
        if candidate_series_uids and actual_data_root.is_dir():
            if progress_callback is not None:
                progress_callback(0, max(1, len(candidate_series_uids)), "正在核对影像目录索引…")
            cat = catalog.get_catalog(actual_data_root)
            for p_idx, patient in enumerate(cat.get("patients") or ()):
                # 用患者在目录中的稳定主键（首检 study_uid 或 patient_id）构造跨随访统一组号
                exams = patient.get("exams") or ()
                anchor = next(
                    (str(ex.get("study_uid")) for ex in exams if ex.get("study_uid")),
                    str(patient.get("patient_id") or f"idx_{p_idx}"),
                )
                for ex in exams:
                    if ex.get("study_uid"):
                        study_to_catalog_group[str(ex["study_uid"])] = anchor
                    for role_key, info in ex.items():
                        if isinstance(info, dict) and info.get("series_uid") in candidate_series_uids:
                            suid = info["series_uid"]
                            series_locations.setdefault(suid, {
                                "series_dir": Path(info["series_dir"]),
                                "study_uid": str(ex.get("study_uid") or ""),
                                "series_uid": suid,
                                "patient_id": str(ex.get("patient_id") or patient.get("patient_id") or ""),
                                "study_date": str(ex.get("study_date") or "").replace("-", ""),
                                "catalog_group": anchor,
                            })

            missing = candidate_series_uids - series_locations.keys()
            if missing:
                module = catalog.load_catalog_module()
                for exam_dir in sorted(actual_data_root.iterdir()):
                    check_cancel()
                    if not exam_dir.is_dir():
                        continue
                    for s_dir in module.iter_series_dirs(exam_dir):
                        header = catalog.read_series_header(s_dir)
                        if not header:
                            continue
                        suid = header.get("series_uid")
                        if suid in missing:
                            st_uid = str(header.get("study_uid") or "")
                            series_locations[suid] = {
                                "series_dir": Path(s_dir),
                                "study_uid": st_uid,
                                "series_uid": suid,
                                "patient_id": str(header.get("patient_id") or ""),
                                "study_date": str(header.get("study_date") or "").replace("-", ""),
                                "catalog_group": study_to_catalog_group.get(st_uid, ""),
                            }
                            missing.discard(suid)
                            if not missing:
                                break
                    if not missing:
                        break

        warnings: list[str] = []
        written = skipped_unchanged = removed = skipped_invalid = 0
        last_case_id = ""

        with _dataset_lock(self.dataset_root):
            state = self._load_state_unlocked()
            active_series_keys: set[str] = set()
            ordered_suids = sorted(candidate_series_uids)
            total = len(ordered_suids)

            for idx, suid in enumerate(ordered_suids, start=1):
                check_cancel()
                loc = series_locations.get(suid)
                if loc is None or not loc["series_dir"].is_dir():
                    # 先确认是否其实只是已归零/草稿而无需报错
                    continue

                if progress_callback is not None:
                    progress_callback(idx, max(1, total), f"正在同步序列 ({idx}/{total})…")

                stub_meta = {
                    "study_uid": loc["study_uid"],
                    "series_uid": loc["series_uid"],
                    "patient_id": loc["patient_id"],
                    "study_date": loc["study_date"],
                }
                # 若目录头缺 study_uid，轻量读头补全
                if not stub_meta["study_uid"]:
                    try:
                        hdr_vol = load_series(loc["series_dir"], with_pixels=False)
                        stub_meta = dict(hdr_vol.meta)
                    except Exception as exc:  # noqa: BLE001
                        warnings.append(f"读取序列头失败（{loc['series_dir'].name}）：{exc}")
                        skipped_invalid += 1
                        continue

                problems: list[str] = []
                try:
                    chosen_refs = resolve_active_positive_refs(
                        store, SimpleNamespace(meta=stub_meta),
                        include_legacy=self.include_legacy, errors=problems,
                    )
                except (OSError, ValueError, RuntimeError) as exc:
                    warnings.append(str(exc))
                    skipped_invalid += 1
                    continue
                warnings.extend(problems)
                if not chosen_refs:
                    continue

                s_key = _series_key(stub_meta["study_uid"], stub_meta["series_uid"])
                rev_sig = _revisions_signature(chosen_refs)
                prior_sig = _step2_signature(
                    self.spinodyne_cache, stub_meta["study_uid"], stub_meta["series_uid"],
                    self.include_spine_prior,
                )
                prev = state["cases"].get(s_key)
                if (
                    prev is not None
                    and prev.get("label_mode") == self.label_mode
                    and prev.get("revisions_sig") == rev_sig
                    and prev.get("prior_sig") == prior_sig
                    and self._case_files_exist_unlocked(prev["case_id"], bool(prev.get("has_spine_prior")))
                ):
                    # 若本次拿到了目录患者分组，顺手升级 group_key 保证跨随访分折精确
                    if loc["catalog_group"]:
                        new_group = _patient_group_key(catalog_group=loc["catalog_group"])
                        prev["group_key"] = new_group
                        prev["anon_patient_id"] = _anon_patient_id(new_group)
                    active_series_keys.add(s_key)
                    skipped_unchanged += 1
                    last_case_id = prev["case_id"]
                    continue

                try:
                    vol = load_series(loc["series_dir"], with_pixels=True)
                except Exception as exc:  # noqa: BLE001
                    warnings.append(f"加载影像失败（{loc['series_dir'].name}）：{exc}")
                    skipped_invalid += 1
                    continue

                entry, err = self._export_one_volume_unlocked(
                    state, vol, store, chosen_refs, catalog_group=loc["catalog_group"],
                )
                if err:
                    warnings.append(err)
                    skipped_invalid += 1
                    continue
                if entry is not None:
                    state["cases"][s_key] = entry
                    active_series_keys.add(s_key)
                    written += 1
                    last_case_id = entry["case_id"]

            # 3. 清理已不再符合条件的旧导出样本（如关闭了历史勾画开关、或某序列勾画被改为草稿/0）
            stale_keys = [k for k in list(state["cases"].keys()) if k not in active_series_keys]
            for s_key in stale_keys:
                old = state["cases"].pop(s_key)
                self._remove_case_files_unlocked(old["case_id"])
                removed += 1

            # 同时清理目录中可能残留的孤立 NIfTI 文件
            valid_case_ids = {item["case_id"] for item in state["cases"].values()}
            for img_file in (self.dataset_root / "imagesTr").glob("LDH_*_0000.nii.gz"):
                cid = img_file.name.removesuffix("_0000.nii.gz")
                if cid not in valid_case_ids:
                    img_file.unlink(missing_ok=True)
            for lbl_file in (self.dataset_root / "labelsTr").glob("LDH_*.nii.gz"):
                cid = lbl_file.name.removesuffix(".nii.gz")
                if cid not in valid_case_ids:
                    lbl_file.unlink(missing_ok=True)
            prior_dir = self.dataset_root / "spinePriorTr"
            if prior_dir.is_dir():
                for p_file in prior_dir.glob("LDH_*_step2.nii.gz"):
                    cid = p_file.name.removesuffix("_step2.nii.gz")
                    if cid not in valid_case_ids or not self.include_spine_prior:
                        p_file.unlink(missing_ok=True)

            self._publish_metadata_unlocked(state)

            entries = list(state["cases"].values())
            patients = {item["anon_patient_id"] for item in entries}
            return DatasetSyncReport(
                dataset_root=self.dataset_root,
                total_cases=len(entries),
                total_patients=len(patients),
                written_cases=written,
                skipped_unchanged=skipped_unchanged,
                removed_cases=removed,
                skipped_invalid=skipped_invalid,
                last_case_id=last_case_id,
                warnings=tuple(warnings),
            )


__all__ = [
    "DATASET_NAME",
    "ORDERED_LEVELS",
    "LEVEL_TO_CLASS_ID",
    "LABEL_MAPS",
    "DatasetSyncReport",
    "TrainingDatasetExporter",
    "resolve_active_positive_refs",
    "validate_dataset_root",
    "save_training_dataset_settings",
    "training_dataset_settings",
]
