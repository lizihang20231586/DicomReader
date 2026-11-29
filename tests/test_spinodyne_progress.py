"""Server queue progress uses simulated responses and a deterministic clock."""
from __future__ import annotations

from contextlib import ExitStack
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from spine_reader.spinodyne import SpinodyneClient


class ProgressTests(unittest.TestCase):
    def setUp(self):
        self.patches = ExitStack()
        self.addCleanup(self.patches.close)
        self.now = 0.0
        self.messages = []
        self.volume = object()
        self.client = object.__new__(SpinodyneClient)
        self.client.base_url = "http://mock.invalid"
        self.client.timeout_sec = 60
        self.client.submit_nifti = Mock(return_value={
            "job_id": "mock-job", "status": "pending", "stage": "queued",
        })
        self.client.job_status = Mock()
        self.client.download_artifact = Mock(side_effect=lambda _job, name: (
            b"{}" if name.endswith(".json") else b"mock-artifact"))
        self.cache = SimpleNamespace(store=Mock(return_value="cached"))
        replacements = {
            "is_original_sagittal_t2": Mock(return_value=True),
            "series_cache_key": Mock(return_value="synthetic-series-key"),
            "sitk_image": Mock(),
            "write_nii_ascii_safe": Mock(),
            "time.monotonic": lambda: self.now,
            "time.sleep": self.advance_clock,
        }
        for name, value in replacements.items():
            self.patches.enter_context(patch(f"spine_reader.spinodyne.{name}", new=value))

    def advance_clock(self, seconds):
        self.now += seconds

    def run_volume(self, **kwargs):
        return self.client.run_volume(
            self.volume, cache=self.cache, progress_callback=self.messages.append,
            poll_interval=3, **kwargs)

    def test_waiting_and_processing_are_distinguished(self):
        self.client.job_status.side_effect = [
            {"status": "queued"},
            {"status": "processing", "stage": "queued"},
            {"status": "processing", "stage": "infer_ldh"},
            {"status": "success", "elapsed_sec": 7.0},
        ]
        self.assertEqual(self.run_volume(), "cached")
        progress = [text for text in self.messages if text.startswith("服务器")]
        self.assertEqual(len(progress), 4)
        self.assertTrue(all(text.startswith("服务器排队中：") for text in progress[:3]))
        self.assertIn("服务器推理中：infer_ldh", progress[3])
        self.assertIn("提交后 00:09", progress[3])
        self.client.submit_nifti.assert_called_once()
        self.cache.store.assert_called_once()

    def test_total_timeout_includes_server_queue_time(self):
        self.client.timeout_sec = 5
        self.client.job_status.side_effect = [
            {"status": "queued"},
            {"status": "processing", "stage": "infer_ldh"},
        ]
        with self.assertRaisesRegex(TimeoutError, "等待服务器推理超时"):
            self.run_volume()
        self.assertEqual(self.now, 6)
        self.assertEqual(self.client.job_status.call_count, 2)
        self.client.download_artifact.assert_not_called()
        self.cache.store.assert_not_called()

    def test_queued_task_can_be_cancelled_before_any_poll(self):
        with self.assertRaises(InterruptedError):
            self.run_volume(should_cancel=Mock(side_effect=[False, True]))
        self.client.job_status.assert_not_called()
        self.client.download_artifact.assert_not_called()

    def test_failed_response_preserves_server_error(self):
        self.client.job_status.return_value = {"status": "failed", "error": "mock failure"}
        with self.assertRaisesRegex(RuntimeError, "mock failure"):
            self.run_volume()
        self.client.download_artifact.assert_not_called()


if __name__ == "__main__":
    unittest.main()
