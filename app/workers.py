# -*- coding: utf-8 -*-
"""后台线程：目录索引构建、序列像素加载与派生冠状位重采样（避免冻结 UI）。"""
from __future__ import annotations

from PySide6.QtCore import QThread, Signal


class CatalogWorker(QThread):
    progress = Signal(int, int, str)   # current, total, name
    finished_ok = Signal(dict)
    failed = Signal(str)

    def __init__(self, root: str, force: bool = False, parent=None):
        super().__init__(parent)
        self._root = root
        self._force = force

    def run(self):
        try:
            from spine_reader.catalog import load_catalog_module
            from spine_reader.exam_import import get_catalog_with_exam_folder_snapshot
            from spine_reader.patient_groups import has_mr_series, mri_exam_summary
            def report_progress(i, n, name):
                if self.isInterruptionRequested():
                    raise InterruptedError
                self.progress.emit(i, n, name)

            data = get_catalog_with_exam_folder_snapshot(
                self._root, force=self._force,
                progress_callback=report_progress)
            dhv = load_catalog_module()
            for patient in data.get("patients", ()):
                if self.isInterruptionRequested():
                    return
                count, first_date = mri_exam_summary(patient, lambda exam: has_mr_series(dhv, exam))
                patient["reader_mri_count"] = count
                patient["reader_first_mri_date"] = first_date
            if not self.isInterruptionRequested():
                self.finished_ok.emit(data)
        except Exception as exc:  # noqa: BLE001 - 线程内统一上报
            if not self.isInterruptionRequested():
                self.failed.emit(f"{type(exc).__name__}: {exc}")


class LoadWorker(QThread):
    finished_ok = Signal(int, str, object)   # request, role, SeriesVolume
    failed = Signal(int, str, str)

    def __init__(self, series_dir: str, request: int, role: str, parent=None):
        super().__init__(parent)
        self._series_dir = series_dir
        self._request = request
        self._role = role

    def run(self):
        try:
            from spine_reader import load_series
            vol = load_series(self._series_dir)
            if not self.isInterruptionRequested():
                self.finished_ok.emit(self._request, self._role, vol)
        except Exception as exc:  # noqa: BLE001
            if not self.isInterruptionRequested():
                self.failed.emit(self._request, self._role, f"{type(exc).__name__}: {exc}")


class DeriveWorker(QThread):
    finished_ok = Signal(int, object)   # request, 派生冠状位 SeriesVolume
    failed = Signal(int, str)

    def __init__(self, volume, request: int, parent=None):
        super().__init__(parent)
        self._volume = volume
        self._request = request

    def run(self):
        try:
            from spine_reader.derived import derive_coronal
            derived = derive_coronal(self._volume)
            if not self.isInterruptionRequested():
                self.finished_ok.emit(self._request, derived)
        except Exception as exc:  # noqa: BLE001
            if not self.isInterruptionRequested():
                self.failed.emit(self._request, f"{type(exc).__name__}: {exc}")


class ExamWorker(QThread):
    finished_ok = Signal(int, object)   # request, discovered series
    failed = Signal(int, str, str)

    def __init__(self, exam: dict, request: int, parent=None):
        super().__init__(parent)
        self._exam = exam
        self._request = request

    def run(self):
        try:
            from spine_reader.exam_series import discover_exam_series
            discovered = discover_exam_series(self._exam)
            if not self.isInterruptionRequested():
                self.finished_ok.emit(self._request, discovered)
        except Exception as exc:  # noqa: BLE001
            if not self.isInterruptionRequested():
                self.failed.emit(self._request, "exam", f"{type(exc).__name__}: {exc}")
