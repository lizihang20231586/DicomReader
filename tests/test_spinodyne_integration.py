# -*- coding: utf-8 -*-
"""Spinodyne 客户端、双 DHI 公式解析、独立 AI 缓存库与非模态指标窗口端到端合成测试（零 PHI 依赖）。"""
from __future__ import annotations

import csv
from http.server import BaseHTTPRequestHandler, HTTPServer
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import threading
import zipfile

import numpy as np
from PIL import Image
import SimpleITK as sitk

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from spine_reader.geometry import SliceGeometry, regular_grid
from spine_reader.load import SeriesVolume, sitk_image
from spine_reader.spinodyne import (
    AI_SUMMARY_FIELDS, SpinodyneCache, SpinodyneClient, extract_disc_dhi,
)


def _make_synthetic_sagittal_volume() -> SeriesVolume:
    study, series = "1.2.826.0.1.999001", "1.2.826.0.1.999001.2"
    frames = tuple(
        SliceGeometry(
            study_uid=study,
            series_uid=series,
            frame_uid=f"{study}.3",
            sop_uid=f"{series}.{k + 1}",
            instance_number=k + 1,
            origin=(k * 4.0, 0.0, 0.0),
            direction_i=(0.0, 1.0, 0.0),
            direction_j=(0.0, 0.0, -1.0),
            pixel_i_mm=1.0,
            pixel_j_mm=1.0,
            rows=32,
            cols=32,
            thickness_mm=3.5,
        )
        for k in range(5)
    )
    arr = np.full((5, 32, 32), 120, dtype=np.uint16)
    return SeriesVolume(
        series_dir="",
        array=arr,
        files=[],
        geometry={"slice_thickness_t_mm": 3.5, "t_plus_g_mm": 4.0},
        spacing=(1.0, 1.0, 4.0),
        slices=frames,
        grid=regular_grid(frames),
        plane="sagittal",
        meta={
            "study_uid": study,
            "series_uid": series,
            "patient_id": "SYN-DHI-001",
            "study_date": "20261130",
            "modality": "MR",
            "series_description": "Sag T2",
            "original_slice_series": True,
        },
    )


def _build_synthetic_artifacts(vol: SeriesVolume, work_dir: Path) -> dict[str, bytes]:
    ref_img = sitk_image(vol)

    # step2: disc L4/5 (95) near upper half, disc L5/S1 (100) near lower half
    s2 = np.zeros(vol.array.shape, dtype=np.uint8)
    s2[1:4, 8:12, 10:20] = 95
    s2[1:4, 20:24, 10:20] = 100
    s2_img = sitk.GetImageFromArray(s2)
    s2_img.CopyInformation(ref_img)
    s2_path = work_dir / "step2.nii.gz"
    sitk.WriteImage(s2_img, str(s2_path), True)

    # ldh: two positive blobs (one near L4/5, one smaller near L5/S1)
    ldh = np.zeros(vol.array.shape, dtype=np.uint8)
    ldh[2, 9:12, 20:23] = 1     # 9 px near L4/5 -> 9 * 4.0 = 36 mm3
    ldh[2, 21:23, 20:22] = 1    # 4 px near L5/S1 -> 4 * 4.0 = 16 mm3
    ldh_img = sitk.GetImageFromArray(ldh)
    ldh_img.CopyInformation(ref_img)
    ldh_path = work_dir / "ldh.nii.gz"
    sitk.WriteImage(ldh_img, str(ldh_path), True)

    stagea = {
        "decisions": [
            {"disc_label": 95, "prob": 0.96, "positive": True},
            {"disc_label": 100, "prob": 0.82, "positive": True},
        ]
    }
    report = {
        "global_metrics": {
            "ll_deg": 31.5,
            "ss_deg": 28.2,
            "lsa_deg": 8.4,
            "pd_mm": 5.2,
            "pa_mm2": 140.0,
            "par": 0.22,
            "plr": 0.18,
        },
        "discs": [
            {
                "level": "L4-L5",
                "dm": {
                    "dh_mm": 8.5,
                    "hdr": 0.23,
                    "dhi": 0.3175,
                    "dhi_original": 0.3310,
                    "dhi_four_corner": 0.3175,
                    "dhi_method_active": "four_corner",
                    "dhi_four_corner_detail": {
                        "status": "ok",
                        "formula": "DHI = (a + c) / (n + o)",
                        "a_mm": 13.60,
                        "c_mm": 9.06,
                        "n_mm": 34.01,
                        "o_mm": 37.34,
                        "dhi": 0.3175,
                        "dhi_x100": 31.75,
                    },
                },
                "dia": {"dia_deg": 6.4},
                "previews": {
                    "dm": "previews/discs/disc_L4-L5_dm.png",
                    "dia": "previews/discs/disc_L4-L5_dia.png",
                    "dhi_4pt": "previews/discs/disc_L4-L5_dhi_4pt.png",
                },
            },
            {
                "level": "L5-S",
                "dm": {
                    "dh_mm": 10.2,
                    "hdr": 0.29,
                    "dhi": 0.4315,
                    "dhi_original": 0.4427,
                    "dhi_four_corner": 0.4315,
                    "dhi_method_active": "four_corner",
                    "dhi_four_corner_detail": {
                        "status": "ok",
                        "formula": "DHI = (a + c) / (n + o)",
                        "a_mm": 16.76,
                        "c_mm": 11.18,
                        "n_mm": 32.98,
                        "o_mm": 31.78,
                        "dhi": 0.4315,
                        "dhi_x100": 43.15,
                    },
                },
                "dia": {"dia_deg": 11.2},
                "previews": {
                    "dm": "previews/discs/disc_L5-S_dm.png",
                    "dia": "previews/discs/disc_L5-S_dia.png",
                    "dhi_4pt": "previews/discs/disc_L5-S_dhi_4pt.png",
                },
            },
        ],
        "vertebrae": [
            {
                "level": "L4",
                "vh": {"anterior_mm": 24.1, "posterior_mm": 25.1},
                "ap": {"ap_diameter_mm": 38.0},
                "previews": {
                    "vh": "previews/vertebrae/vert_L4_vh.png",
                    "ap": "previews/vertebrae/vert_L4_ap.png",
                },
            }
        ],
    }

    png_buf = io.BytesIO()
    Image.new("RGB", (64, 48), color=(24, 48, 72)).save(png_buf, format="PNG")
    png_bytes = png_buf.getvalue()

    zip_buf = io.BytesIO()
    with zipfile.ZipFile(zip_buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for rel in (
            "previews/global/global_cobb_ss.png",
            "previews/discs/disc_L4-L5_dm.png",
            "previews/discs/disc_L4-L5_dia.png",
            "previews/discs/disc_L4-L5_dhi_4pt.png",
            "previews/discs/disc_L5-S_dhi_4pt.png",
        ):
            zf.writestr(rel, png_bytes)

    return {
        "ldh_output.nii.gz": ldh_path.read_bytes(),
        "step2_output.nii.gz": s2_path.read_bytes(),
        "stagea.json": json.dumps(stagea).encode("utf-8"),
        "report.json": json.dumps(report).encode("utf-8"),
        "previews.zip": zip_buf.getvalue(),
    }


def test_import_and_mock_remote_roundtrip():
    vol = _make_synthetic_sagittal_volume()

    with tempfile.TemporaryDirectory(prefix="test_spinodyne_syn_") as tmp:
        tmp_path = Path(tmp)
        artifacts = _build_synthetic_artifacts(vol, tmp_path)

        # 1) 构造离线目录并测试导入 + 按节段物理距离拆分 + 双 DHI CSV 汇总
        case_dir = tmp_path / "local_case"
        (case_dir / "infer_output" / "ldh_output").mkdir(parents=True)
        (case_dir / "infer_output" / "step2_output").mkdir(parents=True)
        (case_dir / "infer_output" / "ldh_stagea").mkdir(parents=True)
        (case_dir / "result" / "previews" / "discs").mkdir(parents=True)
        (case_dir / "infer_output" / "ldh_output" / "scan.nii.gz").write_bytes(artifacts["ldh_output.nii.gz"])
        (case_dir / "infer_output" / "step2_output" / "scan.nii.gz").write_bytes(artifacts["step2_output.nii.gz"])
        (case_dir / "infer_output" / "ldh_stagea" / "scan.json").write_bytes(artifacts["stagea.json"])
        (case_dir / "result" / "report.json").write_bytes(artifacts["report.json"])

        cache_dir = tmp_path / "cache_import"
        cache = SpinodyneCache(cache_dir)
        cached = cache.import_local_dir(vol, case_dir)
        assert cached.detected_levels == ["L4/5", "L5/S1"], cached.detected_levels
        assert cached.primary_level == "L4/5"
        m_all, exact_all = cached.load_mask(vol, level="")
        m_l45, exact_45 = cached.load_mask(vol, level="L4/5")
        m_l5s1, _ = cached.load_mask(vol, level="L5/S1")
        assert exact_all and exact_45
        assert np.count_nonzero(m_l45) == 9 and np.count_nonzero(m_l5s1) == 4
        assert np.count_nonzero(m_all) == 13

        with (cache_dir / "ai_summary.csv").open("r", encoding="utf-8-sig", newline="") as f:
            rows = list(csv.DictReader(f))
        assert len(rows) == 1
        assert list(rows[0].keys()) == AI_SUMMARY_FIELDS
        assert float(rows[0]["l45_dhi_original"]) == 0.3310
        assert float(rows[0]["l45_dhi_four_corner"]) == 0.3175
        assert float(rows[0]["l5s1_dhi_original"]) == 0.4427
        assert float(rows[0]["l5s1_dhi_four_corner"]) == 0.4315

        # 兼容旧版仅含单字段 dhi 的缓存
        legacy_dhi = extract_disc_dhi({"dhi": 0.295})
        assert legacy_dhi["dhi_original"] == 0.295 and legacy_dhi["dhi_four_corner"] is None

        # 2) 起本地模拟 HTTP 服务测试 dhi_method 表单上传、轮询、previews.zip 解压与 Token 鉴权
        token = "secret-test-token"
        received = {"dhi_method": None, "polls": 0}

        class MockHandler(BaseHTTPRequestHandler):
            def log_message(self, *_args):
                pass

            def _check_auth(self):
                if self.headers.get("Authorization") != f"Bearer {token}":
                    self.send_response(401)
                    self.end_headers()
                    self.wfile.write(b'{"detail":"unauthorized"}')
                    return False
                return True

            def do_GET(self):
                if not self._check_auth():
                    return
                if self.path == "/health":
                    self._send_json({"status": "ok", "gpu": "Mock GPU"})
                elif self.path == "/v1/jobs/job123":
                    received["polls"] += 1
                    if received["polls"] == 1:
                        self._send_json({"job_id": "job123", "status": "processing", "stage": "infer_ldh"})
                    else:
                        self._send_json({"job_id": "job123", "status": "success", "device": "cuda", "elapsed_sec": 9.8})
                elif self.path.startswith("/v1/jobs/job123/files/"):
                    name = self.path.rsplit("/", 1)[-1]
                    if name not in artifacts:
                        self.send_response(404)
                        self.end_headers()
                        return
                    payload = artifacts[name]
                    self.send_response(200)
                    self.send_header("Content-Length", str(len(payload)))
                    self.end_headers()
                    self.wfile.write(payload)
                else:
                    self.send_response(404)
                    self.end_headers()

            def do_POST(self):
                if not self._check_auth():
                    return
                length = int(self.headers.get("Content-Length", "0"))
                body = self.rfile.read(length)
                assert b'name="dhi_method"\r\n\r\nfour_corner\r\n' in body
                assert b"filename=" in body and b".nii.gz" in body
                received["dhi_method"] = "four_corner"
                self._send_json({"job_id": "job123", "status": "pending", "stage": "queued"})

            def _send_json(self, obj):
                data = json.dumps(obj).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

        server = HTTPServer(("127.0.0.1", 0), MockHandler)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            client = SpinodyneClient(
                base_url=f"http://127.0.0.1:{port}", token=token, dhi_method="four_corner",
            )
            assert client.health()["status"] == "ok"
            remote_cache = SpinodyneCache(tmp_path / "cache_remote")
            msgs = []
            remote_res = client.run_volume(
                vol, cache=remote_cache, progress_callback=msgs.append, poll_interval=0.05,
            )
            assert received["dhi_method"] == "four_corner"
            assert remote_res.meta["device"] == "cuda"
            assert remote_res.preview_path("previews/discs/disc_L4-L5_dhi_4pt.png") is not None
            assert len(msgs) >= 3

            # 3) Offscreen GUI 验证 SpinodyneMetricsDialog 三种 DHI 展示模式切换与四角点标注图预览
            from unittest.mock import patch
            from PySide6.QtWidgets import QApplication
            from app.spinodyne_dialog import SpinodyneMetricsDialog

            app = QApplication.instance() or QApplication([])
            with patch(
                "app.spinodyne_dialog.spinodyne_settings",
                return_value={"base_url": "", "token": "", "cache_root": "", "timeout_sec": 900.0, "dhi_method": "original"},
            ), patch("app.spinodyne_dialog.save_spinodyne_settings") as mock_save:
                dlg = SpinodyneMetricsDialog(remote_res)
                dlg._tabs.setCurrentIndex(1)  # 椎间盘页

                for mode, expected_col2 in (
                    ("original", "0.3310"),
                    ("four_corner", "0.3175"),
                    ("both", "0.3310"),
                ):
                    idx = dlg.dhi_mode_combo.findData(mode)
                    dlg.dhi_mode_combo.setCurrentIndex(idx)
                    disc_table = dlg._tabs.widget(1)
                    disc_table.selectRow(0)
                    assert disc_table.item(0, 2).text() == expected_col2, (mode, disc_table.item(0, 2).text())
                    if mode == "four_corner":
                        assert "13.60 / 9.06" == disc_table.item(0, 3).text()
                        assert "34.01 / 37.34" == disc_table.item(0, 4).text()
                        assert dlg._preview._current_path.name == "disc_L4-L5_dhi_4pt.png"
                    elif mode == "both":
                        assert disc_table.item(0, 3).text() == "0.3175"
                mock_save.assert_called_once_with(dhi_method="four_corner")
                dlg.close()
            _ = app

            # 4) 错误 Token 应返回 401
            bad = SpinodyneClient(base_url=f"http://127.0.0.1:{port}", token="wrong")
            try:
                bad.health()
                raise AssertionError("错误 Token 应返回 401")
            except RuntimeError as exc:
                assert "401" in str(exc)
        finally:
            server.shutdown()
            server.server_close()

    print("Spinodyne 合成导入 + 双 DHI 公式切换 + 四角点预览 + 模拟远端 API 全链路测试 通过 ✓")


import unittest


class SpinodyneIntegrationTests(unittest.TestCase):
    def test_roundtrip(self) -> None:
        test_import_and_mock_remote_roundtrip()


if __name__ == "__main__":
    unittest.main()
