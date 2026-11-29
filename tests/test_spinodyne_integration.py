# -*- coding: utf-8 -*-
"""Spinodyne 客户端、独立 AI 缓存库与模拟 HTTP 服务端到端测试。"""
from __future__ import annotations

from http.server import BaseHTTPRequestHandler, HTTPServer
import json
from pathlib import Path
import sys
import tempfile
import threading

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from spine_reader import load_series
from spine_reader.spinodyne import SpinodyneCache, SpinodyneClient

PILOT_ROOT = Path(r"D:\2026.8.2COA投稿时序模型\图像\模型输入\pilot_results")
MANIFEST = Path(r"D:\2026.8.2COA投稿时序模型\图像\模型输入\spinodyne_pilot\manifest.json")


def test_import_and_mock_remote_roundtrip():
    if not MANIFEST.is_file() or not (PILOT_ROOT / "case_008").is_dir():
        print("跳过：缺少本地 pilot_results 样本")
        return
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    item = next(c for c in manifest["cases"] if c["case_id"] == "case_008")
    vol = load_series(item["series_dir"], with_pixels=True)

    case_dir = PILOT_ROOT / "case_008"
    ldh_bytes = (case_dir / "infer_output" / "ldh_output" / "case_008.nii.gz").read_bytes()
    step2_bytes = (case_dir / "infer_output" / "step2_output" / "case_008.nii.gz").read_bytes()
    stagea_bytes = (case_dir / "infer_output" / "ldh_stagea" / "case_008.json").read_bytes()
    report_bytes = (case_dir / "result" / "report.json").read_bytes()

    # 1) 测试本地目录离线导入 + 按节段拆分
    with tempfile.TemporaryDirectory(prefix="test_spinodyne_cache_") as tmp:
        cache = SpinodyneCache(tmp)
        cached = cache.import_local_dir(vol, case_dir)
        assert cached.detected_levels == ["L4/5", "L5/S1"], cached.detected_levels
        assert cached.primary_level == "L4/5"
        m_all, exact_all = cached.load_mask(vol, level="")
        m_l45, exact_45 = cached.load_mask(vol, level="L4/5")
        m_l5s1, _ = cached.load_mask(vol, level="L5/S1")
        assert exact_all and exact_45
        assert np.count_nonzero(m_l45) > 0 and np.count_nonzero(m_l5s1) > 0
        assert np.count_nonzero(m_l45) < np.count_nonzero(m_all)
        assert (Path(tmp) / "ai_summary.csv").is_file()
        # 确认可重新从磁盘读取
        reloaded = cache.get(vol)
        assert reloaded is not None and reloaded.meta["series_uid"] == vol.meta["series_uid"]

    # 2) 起一个本地模拟 HTTP 服务测试完整上传 → 轮询 → 下载 → 缓存链路 + Bearer Token 校验
    token = "secret-test-token"
    poll_count = {"n": 0}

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
                self._send_json({"status": "ok", "gpu": "Mock RTX 5090"})
            elif self.path == "/v1/jobs/job123":
                poll_count["n"] += 1
                if poll_count["n"] == 1:
                    self._send_json({"job_id": "job123", "status": "processing", "stage": "infer_ldh"})
                else:
                    self._send_json({"job_id": "job123", "status": "success", "device": "cuda", "elapsed_sec": 12.3})
            elif self.path.startswith("/v1/jobs/job123/files/"):
                name = self.path.rsplit("/", 1)[-1]
                mapping = {
                    "ldh_output.nii.gz": ldh_bytes,
                    "step2_output.nii.gz": step2_bytes,
                    "stagea.json": stagea_bytes,
                    "report.json": report_bytes,
                }
                if name not in mapping:
                    self.send_response(404)
                    self.end_headers()
                    return
                payload = mapping[name]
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
            assert b"filename=" in body and b".nii.gz" in body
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
        client = SpinodyneClient(base_url=f"http://127.0.0.1:{port}", token=token)
        assert client.health()["status"] == "ok"
        with tempfile.TemporaryDirectory(prefix="test_spinodyne_remote_") as tmp:
            cache = SpinodyneCache(tmp)
            msgs = []
            cached = client.run_volume(
                vol, cache=cache, progress_callback=msgs.append, poll_interval=0.05,
            )
            assert cached.meta["device"] == "cuda"
            assert cached.meta["ai_level_volumes_mm3"]["L4/5"] > 0
            assert len(msgs) >= 3
        # 校验错误 Token 会被拒绝
        bad = SpinodyneClient(base_url=f"http://127.0.0.1:{port}", token="wrong")
        try:
            bad.health()
            raise AssertionError("错误 Token 应返回 401")
        except RuntimeError as exc:
            assert "401" in str(exc)
    finally:
        server.shutdown()
        server.server_close()

    print("Spinodyne 离线导入 + 节段拆分 + 模拟远端 API 全链路测试 通过 ✓")


if __name__ == "__main__":
    test_import_and_mock_remote_roundtrip()
