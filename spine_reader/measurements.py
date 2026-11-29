"""Local measurement revisions and read-only restoration of historical Slicer masks."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import csv
import hashlib
import json
from math import isclose
from pathlib import Path
import re
from tempfile import TemporaryDirectory
from uuid import uuid4

import numpy as np

from .config import LEGACY_MEASUREMENT_ROOT, measurement_locations
from .exam_series import is_original_sagittal_t2
from .geometry import DIRECTION_TOLERANCE, POSITION_TOLERANCE_MM
from .measurement_summary import (
    first_revision_id, measurement_key, measurement_records, measurement_root_lock,
    refresh_measurement_summary,
)
from .segmentation_io import (
    DRAFT_GRID, Segmentation, map_segmentation, read_segmentation, write_segmentation,
)


VOLUME_TOLERANCE_MM3 = 0.01
_LEVELS = ("L1/2", "L2/3", "L3/4", "L4/5", "L5/S1", "T12/L1")
_SCHEMA_VERSION = 1
_NATIVE_INDEX_TOLERANCE = 0.49
_REVISION_ID = re.compile(r"\d{8}T\d{12}-[a-f0-9]{8}")
_FOLDER_SEPARATOR = "--"
_SLICE_FIELDS = (
    "slice_index", "sop_uid", "instance_number", "n_pixels", "area_mm2",
)


@dataclass(frozen=True)
class MeasurementRef:
    revision_id: str
    path: Path                        # measurement.json for native records
    segmentation_path: Path
    record: dict
    legacy: bool = False


@dataclass(frozen=True)
class SavedMeasurement:
    mask: np.ndarray
    record: dict
    reference: MeasurementRef
    summary_error: str = ""
    overwrite_error: str = ""

    @property
    def path(self) -> Path:
        return self.reference.path


def _volume_shape(vol) -> tuple[int, int, int]:
    if not vol.slices:
        raise ValueError("没有原始 DICOM 切片")
    rows, cols = vol.slices[0].rows, vol.slices[0].cols
    if (min(rows, cols) <= 0 or
            any((s.rows, s.cols) != (rows, cols) for s in vol.slices)):
        raise ValueError("原始 DICOM 切片尺寸缺失或不一致")
    shape = (len(vol.slices), rows, cols)
    if vol.array is not None and vol.array.shape != shape:
        raise ValueError("原始 DICOM 像素与切片尺寸不一致")
    return shape


def measure_mask(vol, mask: np.ndarray, *, confirmed_zero=False) -> dict:
    """Original-plane area and paper volume using observed DICOM center spacing."""
    if mask.shape != _volume_shape(vol):
        raise ValueError("勾画尺寸与原始 DICOM 不一致")
    counts = np.count_nonzero(mask, axis=(1, 2))
    voxel_count = int(np.sum(counts))
    if confirmed_zero and voxel_count:
        raise ValueError("完全重吸收的测量只能保存空勾画")
    rows = []
    missing_area = False
    for k, (frame, count) in enumerate(zip(vol.slices, counts)):
        pixel_i = frame.pixel_i_mm
        pixel_j = frame.pixel_j_mm
        if count == 0:
            area = 0.0
        elif pixel_i is not None and pixel_j is not None:
            area = float(count) * pixel_i * pixel_j
        else:
            area = None
            missing_area = True
        rows.append({
            "slice_index": k, "sop_uid": frame.sop_uid,
            "instance_number": frame.instance_number,
            "n_pixels": int(count), "area_mm2": area,
        })
    grid = _verified_grid(vol)
    center_spacing = _center_spacing(vol.slices)
    sum_area = None if missing_area else sum(row["area_mm2"] for row in rows)
    thicknesses = [frame.thickness_mm for frame in vol.slices]
    thickness = thicknesses[0]
    if thickness is not None and any(
        other is None or not isclose(other, thickness, abs_tol=0.01)
        for other in thicknesses
    ):
        thickness = None
    gap = None if thickness is None or center_spacing is None else center_spacing - thickness
    issues = []
    if missing_area:
        issues.append("勾画切片缺少可靠像素间距")
    if center_spacing is None:
        issues.append(vol.grid_error or "无法由原始 DICOM 验证实际层中心距")
    elif grid is None:
        issues.append(vol.grid_error or "切片不能安全导出为单一患者坐标网格")
    if confirmed_zero:
        status, volume = "confirmed_zero", 0.0
    elif not voxel_count:
        status, volume = "empty", None
    elif issues:
        status, volume = "pending", None
    else:
        status, volume = "measured", sum_area * center_spacing
    return {
        "slices": rows, "status": status, "issues": issues,
        "n_slices": int(np.count_nonzero(counts)), "voxel_count": voxel_count,
        "sum_area_mm2": sum_area, "t_plus_g_mm": center_spacing,
        "slice_thickness_t_mm": thickness, "slice_gap_g_mm": gap,
        "spacing_source": "ImagePositionPatient" if center_spacing is not None else "",
        "volume_mm3": volume,
        "formula": "V=(sum Ai)*(t+g)",
    }


def _verified_grid(vol):
    frame_uids = {s.frame_uid for s in vol.slices}
    if (len(frame_uids) == 1 and "" not in frame_uids and vol.grid is not None
            and min(vol.grid.spacing) > POSITION_TOLERANCE_MM / _NATIVE_INDEX_TOLERANCE):
        return vol.grid
    return None


def _center_spacing(frames):
    if len(frames) < 2 or any(not frame.valid for frame in frames):
        return None
    identity = {(frame.study_uid, frame.series_uid, frame.frame_uid) for frame in frames}
    if len(identity) != 1 or not all(next(iter(identity))):
        return None
    normal = frames[0].normal
    if any(np.linalg.norm(frame.normal - normal) > DIRECTION_TOLERANCE for frame in frames[1:]):
        return None
    positions = np.sort(np.asarray([frame.origin for frame in frames]) @ normal)
    gaps = np.diff(positions)
    pitch = float(np.median(gaps))
    if np.any(gaps <= POSITION_TOLERANCE_MM) or np.max(np.abs(gaps - pitch)) > POSITION_TOLERANCE_MM:
        return None
    return pitch


def _identity(vol):
    study_uid = vol.meta.get("study_uid") or ""
    series_uid = vol.meta.get("series_uid") or ""
    if not study_uid or not series_uid:
        raise ValueError("原始 DICOM 缺少检查或序列 UID")
    return study_uid, series_uid


def _vec(values):
    return None if values is None else list(values)


def _source(vol) -> dict:
    study_uid, series_uid = _identity(vol)
    _volume_shape(vol)
    frames = [
        {
            "sop_uid": s.sop_uid, "instance_number": s.instance_number,
            "frame_uid": s.frame_uid, "rows": s.rows, "cols": s.cols,
            "origin_lps_mm": _vec(s.origin), "direction_i": _vec(s.direction_i),
            "direction_j": _vec(s.direction_j), "pixel_i_mm": s.pixel_i_mm,
            "pixel_j_mm": s.pixel_j_mm, "thickness_mm": s.thickness_mm,
        }
        for s in vol.slices
    ]
    sops = {record["sop_uid"] for record in frames}
    if "" in sops or len(sops) != len(frames):
        raise ValueError("原始 DICOM 切片的 SOPInstanceUID 缺失或重复")
    if any((frame.study_uid, frame.series_uid) != (study_uid, series_uid)
           for frame in vol.slices):
        raise ValueError("原始 DICOM 切片混有其他检查或序列")
    return {
        "study_uid": study_uid, "series_uid": series_uid, "frames": frames,
        "patient_id": vol.meta.get("patient_id", ""),
        "patient_name": vol.meta.get("patient_name", ""),
        "patient_birth_date": vol.meta.get("patient_birth_date", ""),
        "patient_sex": vol.meta.get("patient_sex", ""),
        "study_date": vol.meta.get("study_date", ""),
        "study_time": vol.meta.get("study_time", ""),
    }


def _verify_snapshot(vol, saved_source: dict) -> list[int]:
    current = _source(vol)
    for key in ("study_uid", "series_uid", "patient_id", "study_date"):
        if saved_source.get(key) != current[key]:
            raise ValueError("保存的勾画来源与当前 DICOM 不一致")
    saved_frames = saved_source.get("frames") or []
    if not isinstance(saved_frames, list) or any(
        not isinstance(frame, dict) or not isinstance(frame.get("sop_uid"), str)
        for frame in saved_frames
    ):
        raise ValueError("保存的原始切片清单无效")
    saved = {frame["sop_uid"]: (k, frame) for k, frame in enumerate(saved_frames)}
    if len(saved_frames) != len(current["frames"]) or len(saved_frames) != len(saved):
        raise ValueError("保存的原始切片清单不完整")
    original_indices = []
    for frame in current["frames"]:
        old = saved.get(frame["sop_uid"])
        if old is None or any(old[1].get(key) != value for key, value in frame.items()
                              if key != "instance_number"):
            raise ValueError("保存的 SOP 标识或物理坐标与当前 DICOM 不一致")
        original_indices.append(old[0])
    return original_indices


def _verify_native_mapping(seg, frames, original_indices) -> np.ndarray:
    mapped = map_segmentation(seg, frames, index_tolerance=_NATIVE_INDEX_TOLERANCE)
    if list(mapped.nrrd_k_by_dicom_k) != original_indices or not np.array_equal(
        mapped.mask, seg.mask[original_indices]
    ):
        raise ValueError("掩膜物理坐标与记录的 SOP 切片清单不一致")
    return mapped.mask


def _read_json(path: Path) -> dict:
    raw = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(raw, dict):
        raise ValueError(f"测量记录格式无效：{path.name}")
    return raw


def _hash_file(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _valid_date(value):
    if not isinstance(value, str) or not re.fullmatch(r"\d{8}", value):
        return None
    try:
        return datetime.strptime(value, "%Y%m%d").date()
    except (ValueError, TypeError):
        return None


def _series_digest(study_uid, series_uid):
    return hashlib.sha256(f"{study_uid}\n{series_uid}".encode("utf-8")).hexdigest()[:32]


def _folder_token(value, fallback):
    value = re.sub(r'[<>:"/\\|?*\x00-\x1f]', '-', str(value or ""))
    return value.strip(" .")[:32].rstrip(" .") or fallback


def native_revision_folder(record: dict) -> str:
    """Format the top-level folder for a native measurement manifest."""
    source = record["source"]
    saved_at = datetime.fromisoformat(record["saved_at"])
    revision_id = record["revision_id"]
    if not _REVISION_ID.fullmatch(revision_id):
        raise ValueError("保存的测量版本标识无效")
    study_date = _valid_date(source.get("study_date"))
    exam = study_date.isoformat() if study_date else "日期未知"
    study_time = str(source.get("study_time") or "")
    if re.fullmatch(r"(?:[01]\d|2[0-3])(?:[0-5]\d(?:(?:[0-5]\d|60)(?:\.\d{1,6})?)?)?", study_time):
        digits = study_time.partition(".")[0]
        exam += "_" + "-".join(digits[i:i + 2] for i in range(0, len(digits), 2))
    patient = _folder_token(source.get("patient_name") or source.get("patient_id"), "姓名未知")
    level = _folder_token(record.get("level"), "节段未知")
    digest = _series_digest(source["study_uid"], source["series_uid"])
    title = f"{saved_at:%Y-%m-%d_%H-%M-%S}_{patient}_{level}_检查{exam}"
    return _FOLDER_SEPARATOR.join((title, digest[:16], revision_id))


def _named_revision_id(name: str, digest: str) -> str | None:
    title, separator, revision_id = name.rpartition(f"{_FOLDER_SEPARATOR}{digest[:16]}{_FOLDER_SEPARATOR}")
    if separator and title and _REVISION_ID.fullmatch(revision_id):
        return revision_id
    return None


def _readable_path(root: Path, value: str, subdir: str) -> Path:
    name = value.replace("\\", "/").split("/")[-1]
    if not name or name in {".", ".."}:
        raise ValueError("历史记录缺少有效文件名")
    source = Path(value)
    if not source.is_absolute():
        source = root / source
    if source.resolve().is_relative_to(root.resolve()) and source.is_file():
        return source
    fallback = root / subdir / name
    if not fallback.resolve().is_relative_to(root.resolve()):
        raise ValueError("历史文件指向只读测量目录之外")
    return fallback


def _safe_child(directory: Path, filename: str) -> Path:
    if not isinstance(filename, str) or not filename or Path(filename).name != filename:
        raise ValueError("测量记录含无效的内部文件路径")
    child = directory / filename
    if child.resolve().parent != directory.resolve():
        raise ValueError("测量文件指向记录目录之外")
    return child


def _legacy_revision_id(row):
    key = [
        row.get("series_uid", ""), row.get("export_time", ""), row.get("level", ""),
        row.get("segmentation_path", "").replace("\\", "/").split("/")[-1],
    ]
    return "legacy:" + hashlib.sha256(json.dumps(key).encode("utf-8")).hexdigest()[:32]


def _discard_replaced_revisions(root: Path, replaced):
    if not replaced:
        return
    folders = []
    for manifest, record in replaced:
        folder = manifest.parent
        source = record["source"]
        digest = _series_digest(source["study_uid"], source["series_uid"])
        revision = record["revision_id"]
        if (folder.resolve() != folder or manifest.resolve() != manifest or
                not (folder.parent == root and _named_revision_id(folder.name, digest) == revision
                     or folder.parent == root / digest and folder.name == revision)):
            raise ValueError("旧记录的文件夹不在当前保存目录内，无法替换。")
        folders.append(folder)
    with TemporaryDirectory(prefix=".replaced-", dir=root) as temporary:
        staging = Path(temporary).resolve()
        if staging.parent != root:
            raise ValueError("旧文件夹的清理位置不在当前保存目录内。")
        for index, folder in enumerate(folders):
            folder.rename(staging / str(index))
    for wrapper in {folder.parent for folder in folders if folder.parent != root}:
        if not any(wrapper.iterdir()):
            wrapper.rmdir()


class MeasurementStore:
    def __init__(self, root=None, legacy_root=LEGACY_MEASUREMENT_ROOT, *, history_roots=None):
        if root is None:
            root, configured_history = measurement_locations()
            if history_roots is None:
                history_roots = configured_history
        self.root = Path(root)
        self.legacy_root = Path(legacy_root) if legacy_root is not None else None
        active = self.root.resolve()
        legacy = self.legacy_root.resolve() if self.legacy_root is not None else None
        if active == legacy:
            raise ValueError("DicomReader 的保存目录不能与历史只读目录相同")
        history = dict.fromkeys(Path(path).resolve() for path in (history_roots or ()))
        self.history_roots = tuple(path for path in history if path not in (active, legacy))

    def refresh_summary(self) -> Path:
        return refresh_measurement_summary(self.root)

    def _native_paths(self, vol, *, errors=None):
        digest = _series_digest(*_identity(vol))
        named_pattern = f"*{_FOLDER_SEPARATOR}{digest[:16]}{_FOLDER_SEPARATOR}*/measurement.json"
        for index, root in enumerate((self.root, *self.history_roots)):
            try:
                for path in root.glob(named_pattern):
                    if not path.parent.name.startswith("."):
                        revision_id = _named_revision_id(path.parent.name, digest)
                        if revision_id is not None:
                            yield path, revision_id
                for path in (root / digest).glob("*/measurement.json"):
                    if not path.parent.name.startswith("."):
                        yield path, path.parent.name
            except OSError as exc:
                if index == 0:
                    raise
                if errors is not None:
                    errors.append(f"无法读取历史测量目录 {root}：{exc}")

    def _native_ref(self, vol, path: Path, revision_id: str) -> MeasurementRef:
        record = _read_json(path)
        source = record.get("source") or {}
        if (not isinstance(source, dict) or
                (source.get("study_uid"), source.get("series_uid")) != _identity(vol)):
            raise ValueError("保存的测量记录来源与当前检查或序列不一致")
        if (record.get("schema_version") != _SCHEMA_VERSION or
                record.get("revision_id") != revision_id or
                record.get("kind") not in ("positive", "draft", "zero") or
                record.get("status") not in ("measured", "pending", "confirmed_zero") or
                not isinstance(record.get("slices"), list) or
                not isinstance(record.get("voxel_count"), int)):
            raise ValueError("保存的测量版本标识无效")
        seg_path = _safe_child(path.parent, record.get("segmentation_file") or "")
        return MeasurementRef(record["revision_id"], path, seg_path, record)

    def _legacy_ref(self, vol, row, recorded_study) -> MeasurementRef:
        study_uid, series_uid = _identity(vol)
        patient_id, study_date = row.get("patient_id", ""), row.get("study_date", "")
        if (row.get("study_uid") not in (None, "", study_uid)
                or (patient_id and patient_id != vol.meta.get("patient_id"))
                or (study_date and study_date != vol.meta.get("study_date"))):
            raise ValueError("历史测量记录身份与当前 DICOM 不一致")
        if not (recorded_study or row.get("study_uid") or (patient_id and study_date)):
            raise ValueError("历史测量缺少校验原始检查的来源信息")
        if not row.get("segment_name"):
            raise ValueError("历史测量缺少勾画名称")
        volume = float(row["volume_mm3"])
        if not np.isfinite(volume) or volume <= 0:
            raise ValueError("历史勾画缺少有效的原始体积记录")
        seg_path = _readable_path(self.legacy_root, row.get("segmentation_path") or "", "勾画")
        revision_id = _legacy_revision_id(row)
        record = {
            "revision_id": revision_id, "parent_revision_id": None,
            "source": {
                "study_uid": recorded_study or row.get("study_uid") or study_uid,
                "series_uid": series_uid, "patient_id": patient_id or vol.meta.get("patient_id", ""),
                "study_date": study_date or vol.meta.get("study_date", ""),
            },
            "saved_at": row.get("export_time") or "",
            "rater": row.get("rater") or "", "level": row.get("level") or "",
            "volume_mm3": volume, "kind": "positive", "status": "measured",
            "segment_name": row["segment_name"], "legacy": True,
            "legacy_detail_path": row.get("json_path") or "",
            "legacy_slices_path": row.get("slices_csv_path") or "",
        }
        return MeasurementRef(revision_id, seg_path, seg_path, record, True)

    def _legacy_refs(self, vol, *, errors=None) -> list[MeasurementRef]:
        root = self.legacy_root
        if root is None or not (root / "measurements.csv").is_file():
            return []
        study_uid, series_uid = _identity(vol)
        completion = root / "completion_history.json"
        recorded_study = None
        if completion.is_file():
            entry = _read_json(completion).get(f"series:{series_uid}") or {}
            recorded_study = entry.get("study_uid")
            if recorded_study and recorded_study != study_uid:
                raise ValueError("历史完成记录的检查 UID 与当前 DICOM 不一致")
        result = []
        with (root / "measurements.csv").open(encoding="utf-8-sig", newline="") as stream:
            for number, row in enumerate(csv.DictReader(stream), start=2):
                if row.get("series_uid") != series_uid:
                    continue
                try:
                    result.append(self._legacy_ref(vol, row, recorded_study))
                except (OSError, ValueError, KeyError, TypeError) as exc:
                    if errors is None:
                        raise ValueError(f"历史测量表第 {number} 行无效：{exc}") from exc
                    errors.append(f"历史测量表第 {number} 行无效：{exc}")
        return sorted(result, key=lambda ref: (ref.record["saved_at"], ref.revision_id), reverse=True)

    def list_records(self, vol, *, errors: list[str] | None = None) -> list[MeasurementRef]:
        """List usable references and optionally report unreadable manifests separately."""
        problems = []
        native = {}
        for path, revision_id in self._native_paths(vol, errors=problems):
            if revision_id in native:
                continue
            try:
                native[revision_id] = self._native_ref(vol, path, revision_id)
            except (OSError, ValueError, AttributeError, TypeError) as exc:
                problems.append(f"测量版本 {revision_id} 无效：{exc}")
        try:
            legacy = self._legacy_refs(vol, errors=problems)
        except (OSError, ValueError, AttributeError, TypeError) as exc:
            problems.append(f"历史测量索引无效：{exc}")
            legacy = []
        refs = sorted(native.values(), key=lambda ref: ref.revision_id, reverse=True) + legacy
        if errors is not None:
            errors.extend(problems)
        elif problems and not refs:
            raise ValueError("；".join(problems))
        return refs

    def _resolve_ref(self, vol, reference: MeasurementRef | None):
        if reference is None:
            newest = max(self._native_paths(vol), key=lambda entry: entry[1], default=None)
            if newest is not None:
                return self._native_ref(vol, *newest)
            return next(iter(self._legacy_refs(vol)), None)
        if reference.legacy:
            problems = []
            for ref in self._legacy_refs(vol, errors=problems):
                if ref.revision_id == reference.revision_id and ref.path.resolve() == reference.path.resolve():
                    return ref
            raise ValueError("找不到所选历史测量" + ("：" + "；".join(problems) if problems else ""))
        path = reference.path.resolve()
        directory = path.parent
        if path.name == "measurement.json" and not directory.name.startswith("."):
            digest = _series_digest(*_identity(vol))
            for root in (self.root, *self.history_roots):
                root = root.resolve()
                if directory.parent == root / digest:
                    return self._native_ref(vol, reference.path, directory.name)
                if directory.parent == root:
                    revision_id = _named_revision_id(directory.name, digest)
                    if revision_id is not None:
                        return self._native_ref(vol, reference.path, revision_id)
        raise ValueError("所选测量不属于当前原始序列")

    def _open_legacy(self, vol, reference: MeasurementRef) -> SavedMeasurement:
        record = dict(reference.record)
        detail_path = record.pop("legacy_detail_path")
        slices_path = record.pop("legacy_slices_path")
        if detail_path:
            path = _readable_path(self.legacy_root, detail_path, "结果")
            if path.is_file():
                detail = _read_json(path).get("record") or {}
                source = record["source"]
                if any(str(detail.get(key) or "") != str(source[key])
                       for key in ("series_uid", "patient_id", "study_date")):
                    raise ValueError("历史明细与测量来源不一致")
                if detail.get("segment_name") != record["segment_name"]:
                    raise ValueError("历史明细与记录的勾画名称不一致")
        seg = read_segmentation(reference.segmentation_path, record["segment_name"])
        study_uid, series_uid = _identity(vol)
        for key, expected in (("StudyInstanceUID", study_uid), ("SeriesInstanceUID", series_uid)):
            if seg.fields.get("DicomReader_" + key, expected) != expected:
                raise ValueError("历史掩膜内的 DICOM 来源与当前序列不一致")
        mapped = map_segmentation(seg, vol.slices)
        result = measure_mask(vol, mapped.mask)
        if not result["voxel_count"]:
            raise ValueError("历史突出物记录的掩膜为空")
        if slices_path:
            path = _readable_path(self.legacy_root, slices_path, "结果")
            if path.is_file():
                try:
                    offset = int(seg.fields.get("Segmentation_ReferenceImageExtentOffset", "0 0 0").split()[2])
                except (ValueError, IndexError) as exc:
                    raise ValueError("历史勾画的参考层偏移无效") from exc
                with path.open(encoding="utf-8-sig", newline="") as stream:
                    counts = {int(row["slice_index"]): int(row["n_pixels"])
                              for row in csv.DictReader(stream)}
                actual = {k + offset: row["n_pixels"]
                          for k, row in zip(mapped.nrrd_k_by_dicom_k, result["slices"])
                          if row["n_pixels"]}
                if counts != actual:
                    raise ValueError("历史逐层面积表的像素数和标签图不一致")
        record["historical_volume_mm3"] = record["volume_mm3"]
        record.update(result)
        record["kind"] = "positive" if result["status"] == "measured" else "draft"
        record["source"] = _source(vol)
        record["current_sop_uid"] = next(
            row["sop_uid"] for row in result["slices"] if row["n_pixels"]
        )
        record["legacy_nrrd_k_by_dicom_k"] = list(mapped.nrrd_k_by_dicom_k)
        record["grid_error_vox"] = mapped.max_error_vox
        if result["volume_mm3"] is not None and abs(
            result["volume_mm3"] - record["historical_volume_mm3"]
        ) > VOLUME_TOLERANCE_MM3:
            raise ValueError("历史记录体积与按原始 DICOM 复算值不符，待核对")
        return SavedMeasurement(mapped.mask, record, reference)

    def open(self, vol, reference: MeasurementRef | None = None) -> SavedMeasurement | None:
        ref = self._resolve_ref(vol, reference)
        if ref is None:
            return None
        if not is_original_sagittal_t2(vol, require_pixels=False):
            raise ValueError("勾画只能恢复到原始矢状位 T2")
        if ref.legacy:
            return self._open_legacy(vol, ref)
        record = ref.record
        original_indices = _verify_snapshot(vol, record["source"])
        if _hash_file(ref.segmentation_path) != record.get("segmentation_sha256"):
            raise ValueError("勾画文件与测量记录的校验值不符")
        seg = read_segmentation(ref.segmentation_path, record.get("segment_name"), allow_draft=True)
        study_uid, series_uid = _identity(vol)
        for key, expected in (
            ("StudyInstanceUID", study_uid), ("SeriesInstanceUID", series_uid),
            ("RevisionID", ref.revision_id), ("MeasurementKind", record.get("kind")),
        ):
            if seg.fields.get("DicomReader_" + key) != expected:
                raise ValueError("勾画文件的来源或版本与测量记录不一致")
        if seg.mask.shape != _volume_shape(vol):
            raise ValueError("原始图像和已保存勾画的尺寸不一致")
        if seg.fields.get("DicomReader_Grid") == DRAFT_GRID:
            if record["status"] not in ("pending", "confirmed_zero"):
                raise ValueError("无患者坐标的草稿不能作为已核对测量")
            mask = seg.mask[original_indices]
        else:
            mask = _verify_native_mapping(seg, vol.slices, original_indices)
        if record["kind"] == "zero":
            evidence = record.get("zero_evidence") or {}
            if (evidence.get("evidence_basis") not in {"visual_confirmation", "measured"}
                    or any(evidence.get(flag) is not True for flag in (
                        "is_final", "confirmed_resorption", "confirmed_same_patient",
                    ))):
                raise ValueError("零体积记录缺少末访人工确认")
        result = measure_mask(vol, mask, confirmed_zero=record["kind"] == "zero")
        # Preserve saved provenance/confirmation but expose slice rows in the current SOP order.
        if result["status"] != record["status"] or result["voxel_count"] != record["voxel_count"]:
            raise ValueError("保存的测量状态与当前 DICOM 复算结果不一致")
        if record["current_sop_uid"] not in {s.sop_uid for s in vol.slices}:
            raise ValueError("保存的定位切片不在当前序列")
        current_rows = {row["sop_uid"]: row for row in result["slices"]}
        saved_rows = {row.get("sop_uid"): row for row in record["slices"] if isinstance(row, dict)}
        if current_rows.keys() != saved_rows.keys() or len(saved_rows) != len(record["slices"]):
            raise ValueError("保存的逐层测量未覆盖当前切片")
        for sop, row in current_rows.items():
            saved = saved_rows[sop]
            if (saved.get("n_pixels"), saved.get("area_mm2")) != (row["n_pixels"], row["area_mm2"]):
                raise ValueError("保存的逐层面积与勾画不一致")
        volume = result["volume_mm3"]
        saved_volume = record.get("volume_mm3")
        if (volume is None) != (saved_volume is None) or (
            volume is not None and not isclose(volume, saved_volume, abs_tol=1e-6)
        ):
            raise ValueError("保存的体积与复算值不一致")
        return SavedMeasurement(mask, {**record, **result}, ref)

    def _check_zero_evidence(self, vol, earlier_vol, evidence: dict, level: str) -> dict:
        for flag in ("is_final", "confirmed_resorption", "confirmed_same_patient"):
            if evidence.get(flag) is not True:
                raise ValueError("保存 0 需要确认末访、完全重吸收和同一患者")
        if not is_original_sagittal_t2(earlier_vol, require_pixels=False):
            raise ValueError("保存 0 需要核对较早检查的原始矢状位 T2")
        prior_source = _source(earlier_vol)
        current_source = _source(vol)
        earlier_date = _valid_date(prior_source["study_date"])
        current_date = _valid_date(current_source["study_date"])
        if (earlier_date is None or current_date is None or earlier_date >= current_date
                or prior_source["study_uid"] == current_source["study_uid"]):
            raise ValueError("正体积依据必须来自本次末访之前的另一检查")
        earlier_birth = _valid_date(prior_source["patient_birth_date"])
        current_birth = _valid_date(current_source["patient_birth_date"])
        earlier_sex, current_sex = (source["patient_sex"].upper()
                                    for source in (prior_source, current_source))
        if ((earlier_birth and current_birth and earlier_birth != current_birth)
                or ({earlier_sex, current_sex} <= {"F", "M"} and earlier_sex != current_sex)):
            raise ValueError("较早检查与当前检查的患者信息冲突")
        for key in ("study_uid", "series_uid", "study_date"):
            if evidence.get("earlier_" + key) != prior_source[key]:
                raise ValueError("较早检查来源与所选依据不一致")
        if evidence.get("earlier_level") != level:
            raise ValueError("较早检查与末访的节段不一致")
        sop_uid = evidence.get("earlier_sop_uid")
        prior_frame = next((frame for frame in earlier_vol.slices if frame.sop_uid == sop_uid), None)
        if prior_frame is None:
            raise ValueError("所选的较早来源切片不在该序列")
        if not prior_frame.valid:
            raise ValueError("较早来源切片缺少可核对的原始患者坐标")
        prior_frame_snapshot = next(row for row in prior_source["frames"] if row["sop_uid"] == sop_uid)
        revision_id = evidence.get("earlier_revision_id")
        if not revision_id:
            if (evidence.get("confirmed_earlier_herniation") is not True
                    or evidence.get("earlier_volume_mm3") is not None):
                raise ValueError("没有已保存体积时，需要人工确认较早原始切片上的同节段突出")
            return {**evidence, "earlier_patient_id": prior_source["patient_id"],
                    "earlier_revision_id": None, "earlier_volume_mm3": None,
                    "evidence_basis": "visual_confirmation",
                    "earlier_source_frame": prior_frame_snapshot}
        candidates = [
            ref for ref in self.list_records(earlier_vol)
            if ref.revision_id == revision_id
        ]
        if len(candidates) != 1:
            raise ValueError("找不到可核对的较早测量版本")
        prior = self.open(earlier_vol, candidates[0]).record
        volume = prior.get("volume_mm3")
        if (prior.get("kind") != "positive" or prior.get("status") != "measured"
                or volume is None or volume <= 0):
            raise ValueError("较早测量没有已核对的正体积")
        if not any(row["sop_uid"] == sop_uid and row["n_pixels"] > 0
                   for row in prior["slices"]):
            raise ValueError("较早测量的来源切片不在非空勾画上")
        if not level == evidence.get("earlier_level") == prior.get("level"):
            raise ValueError("较早测量与末访的节段不一致")
        try:
            volume_matches = isclose(float(evidence["earlier_volume_mm3"]), volume,
                                     abs_tol=VOLUME_TOLERANCE_MM3)
        except (KeyError, TypeError, ValueError):
            volume_matches = False
        if not volume_matches:
            raise ValueError("所记录的较早正体积与原始测量不一致")
        return {**evidence, "earlier_patient_id": prior_source["patient_id"],
                "earlier_volume_mm3": volume, "evidence_basis": "measured",
                "earlier_source_frame": prior_frame_snapshot}

    def save(self, vol, mask, level, rater, *, earlier_vol=None, zero_evidence=None,
             parent_revision_id=None, current_k=0, patient_name=None) -> SavedMeasurement:
        level = level.strip()
        rater = rater.strip()
        if level not in _LEVELS or not rater:
            raise ValueError("请选择节段并填写测量者")
        if not is_original_sagittal_t2(vol, require_pixels=False):
            raise ValueError("突出物勾画只能保存在原始矢状位 T2")
        source = _source(vol)
        if patient_name and patient_name.strip():
            source["patient_name"] = patient_name.strip()
        mask = np.asarray(mask, dtype=bool)
        result = measure_mask(vol, mask, confirmed_zero=zero_evidence is not None)
        if result["status"] == "empty":
            raise ValueError("空勾画没有体积，完全重吸收请先完成末访确认")
        if not 0 <= current_k < len(vol.slices):
            raise ValueError("当前定位切片不在原始序列")
        grid = _verified_grid(vol)
        if grid is not None:
            affine = grid.affine
            _verify_native_mapping(
                Segmentation(mask, affine[:3, 3], affine[:3, :3], {}),
                vol.slices, list(range(len(vol.slices))),
            )
        root = self.root.resolve()
        root.mkdir(parents=True, exist_ok=True)
        with measurement_root_lock(root):
            if parent_revision_id and not any(ref.revision_id == parent_revision_id
                                              for ref in self.list_records(vol)):
                raise ValueError("找不到当前勾画所依据的原始版本")
            if zero_evidence is not None:
                zero_evidence = self._check_zero_evidence(vol, earlier_vol, zero_evidence, level)
                kind = "zero"
            else:
                kind = "positive" if result["status"] == "measured" else "draft"

            replaced = [(path, record) for path, record in measurement_records(root)
                        if measurement_key(record) == (source["study_uid"], level)]
            now = datetime.now(timezone.utc)
            revision_id = f"{now:%Y%m%dT%H%M%S%f}-{uuid4().hex[:8]}"
            initial = min((first_revision_id(record) for _, record in replaced), default=revision_id)
            seg_name = "segmentation.seg.nrrd" if grid is not None else "draft.nrrd"
            record = {
                "schema_version": _SCHEMA_VERSION,
                "source": source, "saved_at": now.astimezone().isoformat(timespec="microseconds"),
                "kind": kind, "level": level, "rater": rater, **result,
                "revision_id": revision_id, "parent_revision_id": parent_revision_id,
                "first_revision_id": initial,
                "current_sop_uid": vol.slices[current_k].sop_uid,
                "zero_evidence": zero_evidence,
                "segment_name": "Disc herniation", "segmentation_file": seg_name,
                "slice_areas_file": "slice_areas.csv",
            }
            directory = self._write_revision(root, record, mask, grid)
            try:
                _discard_replaced_revisions(root, replaced)
                overwrite_error = ""
            except (OSError, ValueError, RuntimeError) as exc:
                overwrite_error = str(exc)

        path = directory / "measurement.json"
        ref = MeasurementRef(revision_id, path, directory / seg_name, record)
        try:
            self.refresh_summary()
            summary_error = ""
        except (OSError, ValueError, RuntimeError) as exc:
            summary_error = str(exc)
        return SavedMeasurement(mask, record, ref, summary_error, overwrite_error)

    def _write_revision(self, root, record, mask, grid):
        directory = root / native_revision_folder(record)
        source = record["source"]
        with TemporaryDirectory(prefix=".saving-", dir=root) as temporary:
            temp_dir = Path(temporary)
            seg_path = temp_dir / record["segmentation_file"]
            write_segmentation(
                seg_path, mask, grid, study_uid=source["study_uid"],
                series_uid=source["series_uid"], revision_id=record["revision_id"],
                segment_name=record["segment_name"], kind=record["kind"],
            )
            record["segmentation_sha256"] = _hash_file(seg_path)
            with (temp_dir / "slice_areas.csv").open("w", encoding="utf-8-sig", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=_SLICE_FIELDS)
                writer.writeheader()
                writer.writerows(record["slices"])
            (temp_dir / "measurement.json").write_text(
                json.dumps(record, ensure_ascii=False, indent=2, allow_nan=False),
                encoding="utf-8",
            )
            temp_dir.rename(directory)
        return directory
