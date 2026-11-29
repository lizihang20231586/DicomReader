# -*- coding: utf-8 -*-
"""Select acquired MR series for the exam workspace without changing the DHV index."""
from __future__ import annotations

from pathlib import Path
import re

import pydicom

from . import catalog
from .load import is_original_slice

_REFORMAT = re.compile(r"(?<![a-z0-9])(?:mpr|mip|minip|reformat\w*|recon\w*|locali[sz]er)(?![a-z0-9])", re.I)


def _acquired_description(description: str) -> bool:
    dhv = catalog.load_catalog_module()
    return not (dhv.is_localizer_name(description) or dhv.is_junk_series_name(description)
                or _REFORMAT.search(description))


def is_original_sagittal_t2(vol, *, require_pixels: bool = True) -> bool:
    """Eligibility is based on the loaded source, not the label on a tree item."""
    if vol is None or (require_pixels and vol.array is None) or vol.plane != "sagittal":
        return False
    description = vol.meta.get("series_description", "")
    return (vol.meta.get("original_slice_series", False)
            and vol.meta.get("modality") == "MR"
            and "t2" in description.lower()
            and _acquired_description(description))


def _scan_folder_series(dhv, folder: Path, *, is_supplement: bool = False, supplement_study_date: str = "") -> list[dict]:
    rows = []
    if not folder.is_dir():
        return rows
    for series_dir in dhv.iter_series_dirs(folder):
        try:
            header = catalog.read_series_header(series_dir)
            files = catalog.list_dcm_files(series_dir)
            if not header or not files:
                continue
            ds = pydicom.dcmread(files[0], stop_before_pixels=True, force=True,
                                  specific_tags=["ImageType", "FrameOfReferenceUID"])
        except (OSError, ValueError, TypeError):
            continue
        description = header["series_description"]
        original = (
            header["modality"] == "MR"
            and is_original_slice(ds)
            and not header["is_localizer"]
            and _acquired_description(description)
        )
        row = dict(
            header,
            original=original,
            t2="t2" in description.lower(),
            frame_uid=str(getattr(ds, "FrameOfReferenceUID", "") or header.get("frame_uid", "")),
        )
        if is_supplement:
            row["is_supplement"] = True
            row["supplement_study_date"] = supplement_study_date or str(header.get("study_date") or "")
        rows.append(row)
    return rows


def discover_exam_series(exam: dict) -> dict:
    """Return default T2/coronal roles, T1/T2FS/CE roles, and the complete list of series."""
    dhv = catalog.load_catalog_module()
    study_uid = str(exam.get("study_uid") or "")
    rows = _scan_folder_series(dhv, Path(exam["exam_dir"]))
    selected = dhv.select_exam_roles(rows, study_uid=study_uid, compute_coronal=True)

    supp_dir = str(exam.get("supplement_exam_dir") or "")
    if supp_dir:
        supp_study_uid = str(exam.get("supplement_study_uid") or "")
        supp_date = str(exam.get("supplement_study_date") or "")
        supp_rows = _scan_folder_series(
            dhv,
            Path(supp_dir),
            is_supplement=True,
            supplement_study_date=supp_date,
        )
        if supp_rows:
            supp_selected = dhv.select_exam_roles(
                supp_rows, study_uid=supp_study_uid, compute_coronal=True
            )
            for ce_key, fallback_key in (
                ("ce_sagittal", "sagittal"),
                ("ce_axial", "axial"),
                ("ce_coronal", "coronal"),
            ):
                chosen = supp_selected.get(ce_key) or supp_selected.get(fallback_key)
                if chosen and not selected.get(ce_key):
                    selected[ce_key] = chosen
            if not selected.get("sagittal_t1") and supp_selected.get("sagittal_t1"):
                selected["sagittal_t1"] = supp_selected["sagittal_t1"]
            elif supp_selected.get("sagittal_t1") and not selected.get("sagittal_t1_fs"):
                selected["sagittal_t1_fs"] = supp_selected["sagittal_t1"]
            selected["has_contrast"] = bool(
                selected.get("ce_sagittal") or selected.get("ce_axial") or selected.get("ce_coronal")
            )
            rows.extend(supp_rows)

    return {
        "study_uid": selected["study_uid"],
        "sagittal": selected["sagittal"],
        "axial": selected["axial"],
        "coronal": selected["coronal"],
        "sagittal_t2_fs": selected.get("sagittal_t2_fs"),
        "sagittal_t1": selected.get("sagittal_t1"),
        "sagittal_t1_fs": selected.get("sagittal_t1_fs"),
        "ce_sagittal": selected.get("ce_sagittal"),
        "ce_axial": selected.get("ce_axial"),
        "ce_coronal": selected.get("ce_coronal"),
        "has_plain_t2": bool(selected.get("has_plain_t2")),
        "has_contrast": bool(selected.get("has_contrast")),
        "series": rows,
    }
