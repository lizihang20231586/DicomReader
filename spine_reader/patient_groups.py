"""Reader-local patient folders and the indexed count of MRI visits."""
from __future__ import annotations

import json
import os
from datetime import date
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory


ALL = "all"
MRI = "mri"
CUSTOM = "custom"
VIEWS = (ALL, MRI, CUSTOM)
CATALOG_ORDER = "catalog"
FIRST_MRI_ASC = "first_mri_asc"
FIRST_MRI_DESC = "first_mri_desc"
SORT_ORDERS = (CATALOG_ORDER, FIRST_MRI_ASC, FIRST_MRI_DESC)
UNGROUPED = "未分组"
MRI_FOLDERS = ("1 次 MRI", "2 次及以上 MRI", "未识别到 MRI")
MRI_ROLES = (
    "sagittal", "axial", "sagittal_t2_fs", "sagittal_t1", "sagittal_t1_fs",
    "ce_sagittal", "ce_axial", "ce_coronal",
)


def _digest(value: str) -> str:
    return sha256(value.encode("utf-8")).hexdigest()


def _exam_key(exam: dict) -> str:
    uid = exam.get("study_uid")
    if uid:
        return f"study:{uid}"
    directory = exam.get("exam_dir") or exam.get("exam_folder")
    return f"visit:{directory}:{exam.get('study_date', '')}" if directory else ""


def patient_anchors(patient: dict) -> set[str]:
    keys = set()
    for exam in patient.get("exams", ()):
        key = _exam_key(exam)
        if key:
            keys.add(_digest(key))
        if exam.get("supplement_study_uid"):
            keys.add(_digest(f"study:{exam['supplement_study_uid']}"))
    return keys


def mri_exam_summary(patient: dict, scan_exam=None) -> tuple[int, str]:
    """Return the unique MRI visit count and earliest valid indexed StudyDate."""
    visits = set()
    first_date = ""
    for exam in patient.get("exams", ()):
        key = _exam_key(exam)
        if not key:
            continue
        if key not in visits:
            has_mr = any(exam.get(role) and not exam[role].get("is_supplement") for role in MRI_ROLES)
            if not has_mr and (scan_exam is None or not scan_exam(exam)):
                continue
            visits.add(key)
        raw_date = str(exam.get("study_date") or "").strip()
        if len(raw_date) == 8 and raw_date.isascii() and raw_date.isdigit():
            raw_date = f"{raw_date[:4]}-{raw_date[4:6]}-{raw_date[6:]}"
        if len(raw_date) != 10 or raw_date[4] != "-" or raw_date[7] != "-":
            continue
        try:
            study_date = date.fromisoformat(raw_date).isoformat()
        except ValueError:
            continue
        if not first_date or study_date < first_date:
            first_date = study_date
    return len(visits), first_date


def has_mr_series(dhv, exam: dict) -> bool:
    directory = exam.get("exam_dir")
    if not directory or not Path(directory).is_dir():
        return False
    study = exam.get("study_uid") or ""
    has_real_uid = bool(study) and all(part.isdigit() for part in study.split("."))
    try:
        for series in dhv.iter_series_dirs(Path(directory)):
            header = dhv.read_series_header(series)
            if (header and header.get("modality") == "MR"
                    and (not has_real_uid or header.get("study_uid") == study)):
                return True
    except OSError:
        return False
    return False


class PatientGroups:
    def __init__(self, root):
        local = os.environ.get("LOCALAPPDATA") or Path.home() / ".local" / "share"
        directory_key = _digest(os.path.normcase(str(Path(root).resolve())))
        self.path = Path(local) / "DicomReader" / "patient_groups" / f"{directory_key}.json"
        self.groups: dict[str, set[str]] = {}
        self.view = ALL
        self.sort_order = CATALOG_ORDER
        self.error = ""
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
            if data["version"] != 1 or data["view"] not in VIEWS or not isinstance(data["groups"], dict):
                raise ValueError("无效的分组文件格式")
            for name, anchors in data["groups"].items():
                if not name.strip() or name == UNGROUPED or not isinstance(anchors, list) or not all(
                    isinstance(anchor, str) and len(anchor) == 64 for anchor in anchors
                ):
                    raise ValueError("无效的分组记录")
            self.groups = {name: set(anchors) for name, anchors in data["groups"].items()}
            self.view = data["view"]
            if data.get("sort_order") in SORT_ORDERS:
                self.sort_order = data["sort_order"]
        except FileNotFoundError:
            pass
        except (OSError, ValueError, TypeError, KeyError) as exc:
            self.error = str(exc)

    def save(self, view: str, groups: dict[str, set[str]], *, sort_order: str | None = None):
        if self.error:
            raise ValueError(self.error)
        sort_order = self.sort_order if sort_order is None else sort_order
        data = {"version": 1, "view": view, "sort_order": sort_order,
                "groups": {name: sorted(anchors) for name, anchors in groups.items()}}
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(prefix=".groups-", dir=self.path.parent) as temporary:
            staged = Path(temporary) / self.path.name
            staged.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            staged.replace(self.path)
        self.view, self.groups, self.sort_order = view, groups, sort_order
