"""Bulk queue from real tree selections, without contacting a service."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

from test_ai_marker_offscreen import FakeCache, FakeWorker
import test_gui_offscreen as base
import test_reader_features_offscreen as features

from PySide6.QtCore import Qt, Signal
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from app.main_window import MainWindow
from app.spinodyne_dialog import SpinodyneWorker


class BatchWorker(FakeWorker):
    skipped = Signal(str)
    started_sources = []

    def __init__(self, vol, *, source=None, skip_cached=False, cache=None, client=None, parent=None):
        super().__init__(vol, cache=cache, client=client, parent=parent)
        assert vol is None and skip_cached and client is not None
        self.source = source

    def start(self):
        self.started_sources.append(self.source["study_uid"])


def check_worker_source(study):
    source = {**study["sagittal"], "study_uid": study["study_uid"]}
    cache = FakeCache()
    uploads = []
    client = SimpleNamespace(run_volume=lambda vol, **_: uploads.append(vol.meta["series_uid"]) or object())

    def evaluate(candidate):
        worker = SpinodyneWorker(None, source=candidate, skip_cached=True, client=client, cache=cache)
        outcomes = []
        worker.finished_ok.connect(lambda _: outcomes.append("finished"))
        worker.failed.connect(lambda _: outcomes.append("failed"))
        worker.skipped.connect(lambda _: outcomes.append("skipped"))
        worker.run()
        return outcomes

    assert evaluate({**source, "study_uid": "1.2.3"}) == ["failed"] and not uploads
    assert evaluate(source) == ["finished"] and uploads == [source["series_uid"]]
    cache.results[source["series_dir"]] = object()
    assert evaluate(source) == ["skipped"] and uploads == [source["series_uid"]]


def main():
    app = QApplication.instance() or QApplication([])
    with TemporaryDirectory() as temp:
        root = Path(temp)
        studies = []
        for date, patient_id, name in (("20240101", "BATCH-A", "甲批次"),
                                       ("20240401", "BATCH-A", "甲批次"),
                                       ("20240202", "BATCH-B", "乙批次")):
            study = base._make_exam(root, date, False, patient_id=patient_id)
            features._name_exam(study, name, patient_id)
            studies.append(study)
        check_worker_source(studies[0])
        catalog = base.load_catalog_module().build_catalog(root)
        store = base.MeasurementStore(root=root / "records", legacy_root=root / "legacy")
        client = SimpleNamespace(base_url="http://127.0.0.1:25025")
        with (patch.dict("os.environ", {"LOCALAPPDATA": str(root / "settings")}),
              patch("spine_reader.spinodyne.SpinodyneClient", return_value=client),
              patch("app.measurement_panel.SpinodyneWorker", BatchWorker),
              patch("app.main_window.confirm_ai_batch", return_value=False) as review):
            window = MainWindow(data_root=root, autoload_catalog=False, measurement_store=store)
            panel = window.measurement_panel
            panel._ai_cache = FakeCache()
            window.show()
            window._on_catalog_done(catalog)
            assert not window.ai_batch_button.isEnabled()
            first, second = (features._patient_item(window, patient_id) for patient_id in ("BATCH-A", "BATCH-B"))

            def click(item, modifier=Qt.NoModifier):
                window.tree.scrollToItem(item)
                app.processEvents()
                QTest.mouseClick(window.tree.viewport(), Qt.LeftButton, modifier,
                                 window.tree.visualItemRect(item).center())

            click(first)
            click(second, Qt.ControlModifier)
            assert window.ai_batch_button.isEnabled() and window._exam is None
            QTest.mouseClick(window.ai_batch_button, Qt.LeftButton)
            assert panel.ai_queue_counts() == (0, 0) and len(review.call_args.args[1]) == 3
            click(first)
            click(second, Qt.ShiftModifier)
            review.return_value = True
            QTest.mouseClick(window.ai_batch_button, Qt.LeftButton)
            queued = review.call_args.args[1]
            expected = [job["study_uid"] for job in queued]
            assert set(expected) == {study["study_uid"] for study in studies}
            assert review.call_args.kwargs["destination"] == "127.0.0.1:25025"
            assert panel.ai_queue_counts() == (3, 0) and len(window._ai_jobs) == 3
            assert BatchWorker.started_sources == expected and window._exam is None
            assert "3/3" in window.ai_queue_label.text()
            assert all(panel.has_ai_job(job) for job in queued)
            assert window._selected_ai_sources()[2] == 3

            ended = []
            panel.ai_job_ended.connect(lambda state, job: ended.append(state))
            first_worker, running, third_worker = panel._ai_workers
            running.progress.emit("服务器排队中：等待服务器开始处理")
            assert window._ai_jobs[1]["phase"] == "server_queued"
            running.skipped.emit("已有本地 AI 结果")
            running.finished.emit()
            assert BatchWorker.started_sources == expected and panel.ai_queue_counts() == (2, 0)
            running = third_worker
            running.failed.emit("合成样本几何无效")
            running.finished.emit()
            assert BatchWorker.started_sources == expected and panel.ai_queue_counts() == (1, 0)
            running = first_worker
            running.finished_ok.emit(SimpleNamespace())
            running.finished.emit()
            assert ended == ["skipped", "failed", "finished"]
            assert window.ai_queue_label.text() == "队列空闲" and not window._ai_jobs

            first.setExpanded(True)
            click(first.child(1))
            selected, missing, duplicate = window._selected_ai_sources()
            assert [job["study_uid"] for job in selected] == [studies[1]["study_uid"]]
            assert (missing, duplicate) == (0, 0)
            window.close()
            base._wait(lambda: not window.isVisible())
    print("AI batch: Ctrl/Shift, cancel, selection scope, three active jobs, cache and failure handling passed.")


if __name__ == "__main__":
    main()
