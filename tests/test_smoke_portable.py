# -*- coding: utf-8 -*-
"""Zero-PHI portable end-to-end verification suite for clean/recipient environments."""
from __future__ import annotations

import asyncio
import json
import os
import sys
import tempfile
from pathlib import Path

import numpy as np
from pydicom.dataset import FileDataset, FileMetaDataset
from pydicom.uid import ExplicitVRLittleEndian, MRImageStorage, generate_uid

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))


def _write_dcm(path: Path, *, study_uid: str, series_uid: str, frame_uid: str,
               patient_id: str, patient_name: str, study_date: str,
               desc: str, iop, origin, contrast: str = "", idx: int = 0):
    uid = generate_uid()
    meta = FileMetaDataset()
    meta.TransferSyntaxUID = ExplicitVRLittleEndian
    meta.MediaStorageSOPClassUID = MRImageStorage
    meta.MediaStorageSOPInstanceUID = uid
    ds = FileDataset(path, {}, file_meta=meta, preamble=b"\0" * 128)
    ds.SOPClassUID = MRImageStorage
    ds.SOPInstanceUID = uid
    ds.StudyInstanceUID = study_uid
    ds.SeriesInstanceUID = series_uid
    ds.FrameOfReferenceUID = frame_uid
    ds.PatientID = patient_id
    ds.PatientName = patient_name
    ds.StudyDate = study_date
    ds.Modality = "MR"
    ds.BodyPartExamined = "LSPINE"
    ds.SeriesDescription = desc
    ds.ImageType = ["ORIGINAL", "PRIMARY", "M", "NONE"]
    if contrast:
        ds.ContrastBolusAgent = contrast
    ds.Rows, ds.Columns = 32, 32
    ds.InstanceNumber = idx + 1
    ds.ImagePositionPatient = list(origin)
    ds.ImageOrientationPatient = list(iop)
    ds.PixelSpacing = [0.5, 0.5]
    ds.SliceThickness = 3.0
    ds.PhotometricInterpretation = "MONOCHROME2"
    ds.SamplesPerPixel = 1
    ds.BitsAllocated = ds.BitsStored = 16
    ds.HighBit = 15
    ds.PixelRepresentation = 0
    arr = (np.arange(32 * 32, dtype="<u2").reshape(32, 32) % 400) + idx * 5
    ds.PixelData = arr.tobytes()
    ds.save_as(path, enforce_file_format=True)


def _build_synthetic_dataset(root: Path):
    sag_iop = (0, 1, 0, 0, 0, -1)
    ax_iop = (1, 0, 0, 0, 1, 0)
    # 1) Plain exam at time A
    e1 = root / "P001_张三_20250110"
    suid1, fuid1 = generate_uid(), generate_uid()
    for sname, desc, iop, ca in (
        ("t2_sag", "Sag T2", sag_iop, ""),
        ("t2_fs", "Sag T2 FS", sag_iop, ""),
        ("t1_sag", "Sag T1", sag_iop, ""),
        ("t2_ax", "Ax T2", ax_iop, ""),
    ):
        sdir = e1 / sname
        sdir.mkdir(parents=True)
        ser_uid = generate_uid()
        for k in range(6):
            orig = (5 - 2 * k, -8, 12) if iop == sag_iop else (-8, -8, -4 + 3 * k)
            _write_dcm(sdir / f"{k + 1}.dcm", study_uid=suid1, series_uid=ser_uid,
                       frame_uid=fuid1, patient_id="P001", patient_name="ZhangSan",
                       study_date="20250110", desc=desc, iop=iop, origin=orig,
                       contrast=ca, idx=k)
    # 2) Standalone CE exam at A + 10 days (should merge as supplementary contrast)
    e2 = root / "P001_张三_20250120"
    suid2, fuid2 = generate_uid(), generate_uid()
    for sname, desc, iop, ca in (
        ("ce_sag", "Sag T1 FS+C", sag_iop, "Gd_DTPA"),
        ("ce_ax", "Ax T1 FS+C", ax_iop, "Gd_DTPA"),
    ):
        sdir = e2 / sname
        sdir.mkdir(parents=True)
        ser_uid = generate_uid()
        for k in range(6):
            orig = (5 - 2 * k, -8, 12) if iop == sag_iop else (-8, -8, -4 + 3 * k)
            _write_dcm(sdir / f"{k + 1}.dcm", study_uid=suid2, series_uid=ser_uid,
                       frame_uid=fuid2, patient_id="P001", patient_name="ZhangSan",
                       study_date="20250120", desc=desc, iop=iop, origin=orig,
                       contrast=ca, idx=k)


def _check_mcp_stdio():
    from mcp.client.session import ClientSession
    from mcp.client.stdio import StdioServerParameters, stdio_client

    server = PROJECT_ROOT / "mcp_server" / "server.py"
    params = StdioServerParameters(command=sys.executable, args=[str(server)])

    async def _run():
        async with stdio_client(params) as (read, write):
            async with ClientSession(read, write) as session:
                await session.initialize()
                tools = await session.list_tools()
                names = {t.name for t in tools.tools}
                assert "gui_control" in names and len(names) >= 10, names

    asyncio.run(_run())


def main():
    from spine_reader import catalog, load_series
    from spine_reader.exam_series import discover_exam_series
    from spine_reader.export import export_series
    from spine_reader.roi_stats import polygon_mask, roi_statistics

    dhv = catalog.load_catalog_module()
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        dicoms = tmp_path / "dicoms"
        dicoms.mkdir()
        _build_synthetic_dataset(dicoms)

        cat = dhv.build_catalog(dicoms)
        assert cat["patient_count"] == 1
        exams = cat["patients"][0]["exams"]
        assert len(exams) == 1, "A+10d standalone CE should merge into time-A exam"
        exam = exams[0]
        assert exam.get("supplement_exam_folder") == "P001_张三_20250120"

        disc = discover_exam_series(exam)
        assert disc["sagittal"]["series_description"] == "Sag T2"
        assert disc["sagittal_t2_fs"]["series_description"] == "Sag T2 FS"
        assert disc["sagittal_t1"]["series_description"] == "Sag T1"
        assert disc["ce_sagittal"]["series_description"] == "Sag T1 FS+C"
        assert disc["ce_axial"]["series_description"] == "Ax T1 FS+C"

        vol = load_series(disc["sagittal"]["series_dir"])
        mask = polygon_mask(vol.array.shape[1:3], [(6, 6), (18, 6), (18, 18), (6, 18)])
        stats = roi_statistics(vol.array[2], mask, (0.5, 0.5), ww=100.0, wc=50.0)
        assert stats and stats["n_pixels"] > 0 and "norm255_mean" in stats

        out = export_series(vol, "sagittal", out_dir=tmp_path / "out",
                            formats=("nrrd", "npy", "json", "png", "meta"))
        assert Path(out["nrrd"]).is_file() and out["png"] and Path(out["png"][0]).is_file()

    _check_mcp_stdio()
    print("Portable smoke check passed (catalog + phases + merge + ROI + export + MCP)")


if __name__ == "__main__":
    main()
