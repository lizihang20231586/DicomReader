# -*- coding: utf-8 -*-
"""本地 AI 三路并发、FIFO 补位及乱序回调回归；全部工作线程使用替身。"""
from __future__ import annotations

import os
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Barrier
from types import SimpleNamespace
import unittest
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
from PySide6.QtCore import Signal
from PySide6.QtWidgets import QApplication, QMessageBox

import test_gui_offscreen as base
from test_ai_marker_offscreen import FakeCache, FakeWorker, fake_result

from app.measurement_panel import MeasurementPanel
from app.spinodyne_dialog import SpinodyneWorker
from spine_reader.load import load_series
from spine_reader.measurements import MeasurementStore


class ParallelWorker(FakeWorker):
    skipped = Signal(str)
    started = []

    def __init__(self, vol, *, source=None, skip_cached=False, cache=None, client=None, parent=None):
        super().__init__(vol, cache=cache, client=client, parent=parent)
        assert vol is None and source is not None and skip_cached
        assert client is not None
        self.source = source

    def start(self):
        self.started.append(self.source["series_uid"])


class AIParallelQueueTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        temporary = self.enterContext(TemporaryDirectory(prefix="reader-parallel-ai-"))
        self.root = Path(temporary)
        self.enterContext(patch.dict(os.environ, {"LOCALAPPDATA": str(self.root / "settings")}))
        self.enterContext(patch("app.measurement_panel.SpinodyneWorker", ParallelWorker))
        self.enterContext(patch("app.measurement_panel.SpinodyneCache", return_value=FakeCache()))
        self.enterContext(patch("urllib.request.OpenerDirector.open",
                                side_effect=AssertionError("AI 回归测试禁止连接网络")))
        self.warning = self.enterContext(patch(
            "app.measurement_panel.QMessageBox.warning", return_value=QMessageBox.Ok))
        ParallelWorker.started = []
        store = MeasurementStore(root=self.root / "records", legacy_root=None)
        self.panel = MeasurementPanel(store=store)
        self.client = SimpleNamespace(base_url="http://127.0.0.1:25025")
        self.ended = []
        self.panel.ai_job_ended.connect(
            lambda state, job: self.ended.append((state, job["series_uid"])))

    def tearDown(self):
        self.panel.stop_background_workers()
        for worker in list(self.panel._ai_workers):
            worker.finished.emit()
        self.panel.close()
        self.panel.deleteLater()
        self.app.processEvents()

    def source(self, index):
        study_uid = f"1.2.840.10008.999.{index}"
        return {
            "patient": {"display_name": f"合成样本{index}"},
            "exam": {"study_uid": study_uid},
            "study_uid": study_uid,
            "series_uid": f"{study_uid}.1",
            "series_dir": str(self.root / f"source-{index}"),
        }

    def worker_for(self, source):
        return next(worker for worker, job in self.panel._ai_workers.items()
                    if job["series_uid"] == source["series_uid"])

    def active_ids(self):
        return {job["series_uid"] for job in self.panel._ai_workers.values()}

    def enqueue(self, sources):
        return self.panel.enqueue_ai_batch(sources, client=self.client)

    def complete(self, worker, state="finished", result=None):
        if state == "finished":
            worker.finished_ok.emit(result if result is not None else SimpleNamespace())
        elif state == "skipped":
            worker.skipped.emit("已有本地 AI 结果")
        else:
            worker.failed.emit("已取消推理" if state == "cancelled" else "合成样本几何无效")
        worker.finished.emit()

    def drain(self):
        while self.panel._ai_workers:
            self.complete(next(iter(self.panel._ai_workers)), "skipped")

    def test_default_starts_three_distinct_jobs(self):
        self.assertEqual(MeasurementPanel.AI_MAX_ACTIVE, 3)
        sources = [self.source(i) for i in range(3)]
        self.assertEqual(self.enqueue(sources), 3)
        self.assertEqual(self.panel.ai_queue_counts(), (3, 0))
        self.assertEqual(ParallelWorker.started, [source["series_uid"] for source in sources])
        self.assertEqual(self.active_ids(), {source["series_uid"] for source in sources})
        self.assertTrue(all(self.panel.has_ai_job(source) for source in sources))
        self.drain()
        self.assertEqual(self.panel.ai_queue_counts(), (0, 0))

    def test_more_than_three_refill_fifo_after_each_thread_finishes(self):
        sources = [self.source(i) for i in range(7)]
        self.assertEqual(self.enqueue(sources), 7)
        self.assertEqual(self.panel.ai_queue_counts(), (3, 4))
        self.assertEqual(ParallelWorker.started, [source["series_uid"] for source in sources[:3]])
        first, second, third = (self.worker_for(source) for source in sources[:3])

        # 有结果回调而线程尚未退出时，仍占用一个并发位置。
        third.skipped.emit("已有本地 AI 结果")
        self.assertEqual(self.panel.ai_queue_counts(), (3, 4))
        third.finished.emit()
        self.assertEqual(self.panel.ai_queue_counts(), (3, 3))
        self.assertEqual(ParallelWorker.started[-1], sources[3]["series_uid"])
        self.assertIn(first, self.panel._ai_workers)
        self.assertIn(second, self.panel._ai_workers)

        self.complete(first, "failed")
        self.assertEqual(self.panel.ai_queue_counts(), (3, 2))
        self.assertEqual(ParallelWorker.started[-1], sources[4]["series_uid"])
        self.complete(self.worker_for(sources[3]))
        self.assertEqual(self.panel.ai_queue_counts(), (3, 1))
        self.assertEqual(ParallelWorker.started[-1], sources[5]["series_uid"])
        self.complete(second)
        self.assertEqual(self.panel.ai_queue_counts(), (3, 0))
        self.assertEqual(ParallelWorker.started, [source["series_uid"] for source in sources])
        self.assertEqual(self.ended[:4], [
            ("skipped", sources[2]["series_uid"]), ("failed", sources[0]["series_uid"]),
            ("finished", sources[3]["series_uid"]), ("finished", sources[1]["series_uid"]),
        ])
        self.drain()
        self.assertEqual(len(self.ended), len(sources))
        self.assertEqual(len({uid for _, uid in self.ended}), len(sources))
        self.assertEqual(self.panel.ai_queue_counts(), (0, 0))
        self.warning.assert_not_called()

    def test_duplicate_active_and_waiting_sources_are_not_submitted_again(self):
        sources = [self.source(i) for i in range(5)]
        self.assertEqual(self.enqueue(sources), 5)
        self.assertEqual(self.enqueue([dict(source) for source in reversed(sources)]), 0)
        self.assertEqual(self.panel.ai_queue_counts(), (3, 2))
        new_source = self.source(5)
        self.assertEqual(self.enqueue([sources[1], new_source, new_source]), 1)
        self.assertEqual(self.panel.ai_queue_counts(), (3, 3))
        self.drain()
        self.assertEqual(ParallelWorker.started, [source["series_uid"] for source in (*sources, new_source)])

    def test_out_of_order_results_and_progress_stay_with_the_source(self):
        study = base._make_exam(self.root, "20240101", False, patient_id="PARALLEL-DEMO")
        volume = load_series(study["sagittal"]["series_dir"])
        current = {
            "patient": {"display_name": "合成当前样本"},
            "exam": study, "study_uid": study["study_uid"],
            "series_uid": volume.meta["series_uid"], "series_dir": volume.series_dir,
        }
        self.panel.set_context(volume, study, current["patient"])
        original_mask = self.panel.mask.copy()
        sources = [current, self.source(1), self.source(2), self.source(3)]
        self.enqueue(sources)
        first, second, third = (self.worker_for(source) for source in sources[:3])
        overlays = []
        self.panel.ai_overlay_changed.connect(overlays.append)
        first.progress.emit("当前样本进度")
        self.assertEqual(self.panel.ai_status_label.text(), "当前样本进度")
        second.progress.emit("其他样本进度")
        self.assertEqual(self.panel.ai_status_label.text(), "当前样本进度")

        # 非当前样本的结果故意不提供叠加接口，误应用到当前片会使测试失败。
        self.complete(second, result=SimpleNamespace())
        self.assertEqual(self.ended[-1], ("finished", sources[1]["series_uid"]))
        self.assertEqual(overlays, [])
        self.assertIsNone(self.panel._ai_cached)
        self.assertIn(first, self.panel._ai_workers)
        self.assertEqual(self.panel.ai_queue_counts(), (3, 0))

        third.failed.emit("合成样本几何无效")
        self.assertEqual(self.panel.ai_status_label.text(), "当前样本进度")
        third.finished.emit()
        self.assertEqual(self.ended[-1], ("failed", sources[2]["series_uid"]))
        result = fake_result(volume)
        self.complete(first, result=result)
        self.assertEqual(self.ended[-1], ("finished", current["series_uid"]))
        self.assertIs(self.panel._ai_cached, result)
        self.assertEqual(len(overlays), 1)
        self.assertIsNotNone(overlays[0]["ldh_mask"])
        np.testing.assert_array_equal(self.panel.mask, original_mask)
        self.drain()
        self.assertEqual(self.panel.ai_queue_counts(), (0, 0))
        self.assertEqual(len(self.ended), 4)
        self.warning.assert_not_called()

    def test_closing_interrupts_every_active_worker_without_starting_waiting_jobs(self):
        sources = [self.source(i) for i in range(6)]
        self.enqueue(sources)
        workers = list(self.panel._ai_workers)
        self.assertFalse(self.panel.stop_background_workers())
        self.assertTrue(all(worker.interrupted for worker in workers))
        self.assertEqual(self.panel.ai_queue_counts(), (3, 0))
        for worker in reversed(workers):
            worker.finished.emit()
        self.assertEqual(self.panel.ai_queue_counts(), (0, 0))
        self.assertEqual(ParallelWorker.started, [source["series_uid"] for source in sources[:3]])
        self.assertTrue(self.panel.stop_background_workers())
        self.assertEqual(self.enqueue([self.source(7)]), 0)

    def test_cancelling_current_check_releases_only_its_slot(self):
        study = base._make_exam(self.root, "20240101", False, patient_id="CANCEL-DEMO")
        volume = load_series(study["sagittal"]["series_dir"])
        current = {**self.source(0), "exam": study, "study_uid": study["study_uid"],
                   "series_uid": volume.meta["series_uid"], "series_dir": volume.series_dir}
        self.panel.set_context(volume, study, current["patient"])
        others = [self.source(index) for index in range(1, 4)]
        self.enqueue([current, *others])
        worker = self.worker_for(current)
        self.panel.ai_run_button.click()
        self.assertTrue(worker.interrupted)
        self.assertFalse(self.panel.ai_run_button.isEnabled())
        self.assertTrue(all(not other.interrupted for other in self.panel._ai_workers if other is not worker))
        self.assertEqual(self.panel.ai_queue_counts(), (3, 1))
        worker.progress.emit("不应替换取消提示")
        self.assertEqual(self.panel.ai_status_label.text(), "正在取消本地等待…")
        self.complete(worker, "cancelled")
        self.assertEqual(self.ended, [("cancelled", current["series_uid"])])
        self.assertEqual(self.active_ids(), {other["series_uid"] for other in others})
        self.assertEqual(self.panel.ai_queue_counts(), (3, 0))

    def test_three_real_qthreads_send_callbacks_to_the_correct_jobs(self):
        barrier = Barrier(3, timeout=4)
        sources = [self.source(index) for index in range(3)]

        def run_volume(visual, *, progress_callback, **_):
            barrier.wait()
            progress_callback("服务器推理中：合成测试")
            return SimpleNamespace(series_uid=visual.series_uid)

        client = SimpleNamespace(run_volume=run_volume)
        with (patch("app.measurement_panel.SpinodyneWorker", SpinodyneWorker),
              patch.object(SpinodyneWorker, "_prepare_volume", lambda worker: SimpleNamespace(**worker._source))):
            self.assertEqual(self.panel.enqueue_ai_batch(sources, client=client), 3)
            base._wait(lambda: self.panel.ai_queue_counts() == (0, 0))
        self.assertCountEqual(self.ended, [("finished", source["series_uid"]) for source in sources])


if __name__ == "__main__":
    unittest.main(verbosity=2)
