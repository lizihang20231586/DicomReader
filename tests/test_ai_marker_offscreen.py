# -*- coding: utf-8 -*-
"""后台 AI 测量的病人列表标记、完成提示和本地排队。推理线程用替身代替，不连接服务器。

影像、窗口和基础操作复用 test_reader_features_offscreen 的合成数据与辅助函数。
"""
from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from PySide6.QtCore import QObject, QTimer, Qt, Signal
from PySide6.QtWidgets import QApplication, QMessageBox

sys.path.insert(0, str(Path(__file__).resolve().parent))

import test_gui_offscreen as base
import test_reader_features_offscreen as features
from app.main_window import MainWindow
from spine_reader import patient_groups as groups

FIRST_ID, SECOND_ID = features.FIRST_ID, features.SECOND_ID
FIRST_NAME, SECOND_NAME = features.FIRST_NAME, features.SECOND_NAME
THIRD_ID, THIRD_NAME = "DEMO-C", "测试丙"
RUNNING = "AI 测量进行中（服务器推理）"
QUEUED = "AI 排队中（还没发给服务器）"
DONE = "AI 标注已完成（点击查看）"
UNREACHABLE = "无法连接 Spinodyne 服务 (http://127.0.0.1:25025)：连接被拒绝。"


class FakeWorker(QObject):
    """代替 SpinodyneWorker：不上传也不推理，由测试决定何时完成、失败或取消。"""

    progress = Signal(str)
    finished_ok = Signal(object)
    failed = Signal(str)
    finished = Signal()

    def __init__(self, vol, *, cache=None, client=None, parent=None):
        super().__init__(parent)
        self.vol = vol
        self.interrupted = False

    def start(self):
        pass

    def requestInterruption(self):
        self.interrupted = True

    def wait(self, msecs=30000):
        return True


class FakeCache:
    """只为登记过的序列返回 AI 结果，其他序列一律视为没有缓存。"""

    def __init__(self):
        self.results = {}

    def get(self, vol):
        return self.results.get(getattr(vol, "series_dir", None))


def fake_result(vol, level="L4/5"):
    """一份最小的 AI 结果：中间层有一小块突出物掩膜。"""
    layers, rows, cols = vol.array.shape
    ldh = np.zeros((layers, rows, cols), dtype=bool)
    ldh[layers // 2, 14:20, 12:18] = True
    return SimpleNamespace(
        detected_levels=[level],
        meta={},
        primary_level=level,
        load_overlay=lambda volume: {"ldh_mask": ldh, "step2_labels": None, "detected_levels": [level]},
    )


def start_ai(window):
    """在当前检查上启动 AI 任务，返回替身线程。"""
    with patch("app.measurement_panel.SpinodyneWorker", FakeWorker):
        window.measurement_panel.ai_run_button.click()
    worker = next(iter(window.measurement_panel._ai_workers), None)
    assert isinstance(worker, FakeWorker), "AI 任务没有启动"
    return worker


def enqueue(window):
    """在当前检查上把 AI 任务加入本地队列，返回「已有缓存，是否重跑」对话框弹出的次数。

    排队的任务不应该立刻发给服务器，所以这里不能新建推理线程。
    """
    with patch("app.measurement_panel.SpinodyneWorker") as worker_class, \
            patch("app.measurement_panel.QMessageBox.question", return_value=QMessageBox.Yes) as question:
        window.measurement_panel.ai_run_button.click()
    assert worker_class.call_count == 0, "排队的任务不应该立刻发给服务器"
    return question.call_count


def end_job(worker, result=None, error=None):
    """让任务结束。前一个结束后队列会自动启动下一个，所以整个过程都在替身线程的环境里进行，
    否则会起一个真的推理线程。"""
    with patch("app.measurement_panel.SpinodyneWorker", FakeWorker):
        if error is not None:
            worker.failed.emit(error)
        else:
            worker.finished_ok.emit(result)
        worker.finished.emit()
    QApplication.processEvents()


def marked(item):
    return not item.icon(0).isNull()


def button_texts(box):
    return [button.text() for button in box.buttons()]


def check_marker_follows_the_right_patient(window, catalog):
    panel = window.measurement_panel
    exam_a = features._exam_item(window, FIRST_ID)
    exam_b = features._exam_item(window, SECOND_ID)
    features._open(window, exam_a)
    sag = window._canvases["sagittal"]
    series_a = sag._vol.series_dir
    result_a = fake_result(sag._vol)
    patient_a = features._patient_item(window, FIRST_ID)
    patient_b = features._patient_item(window, SECOND_ID)

    # 没有任务时没有标记，计时器不运行。
    assert not (marked(patient_a) or marked(exam_a) or marked(patient_b) or marked(exam_b))
    assert not window._ai_marker_timer.isActive()

    # 启动：病人行和对应的检查行出现标记，其余病人不受影响。
    worker = start_ai(window)
    worker.progress.emit("服务器推理中：测试")
    assert window._ai_marker_timer.isActive() and len(window._ai_jobs) == 1
    assert marked(patient_a) and marked(exam_a)
    assert not marked(patient_b) and not marked(exam_b)
    assert patient_a.toolTip(0).endswith(RUNNING) and FIRST_NAME in patient_a.toolTip(0)
    assert exam_a.toolTip(0) == RUNNING
    assert window._ai_jobs[0]["series_dir"] == series_a

    # 运行期间 12 帧余弦渐变呼吸闪烁。
    bright = patient_a.icon(0).cacheKey()
    window._blink_ai_markers()
    assert patient_a.icon(0).cacheKey() != bright and exam_a.icon(0).cacheKey() != bright
    for _ in range(11):
        window._blink_ai_markers()
    assert patient_a.icon(0).cacheKey() == bright and exam_a.icon(0).cacheKey() == bright

    # 切到另一位患者：任务继续，标记留在原来那位患者上。
    features._open(window, exam_b)
    assert list(panel._ai_workers) == [worker]
    assert marked(patient_a) and marked(exam_a) and not marked(patient_b) and not marked(exam_b)
    # 另一位患者没有任务：按钮照常可以给她提交，提示里说明新任务会排在后面。
    assert panel.ai_run_button.text() == "服务器 AI 预勾画" and panel.ai_run_button.isEnabled()
    assert "目前还有 1 个 AI 任务" in panel.ai_run_button.toolTip()
    assert "另有 1 个 AI 任务在排队或运行" in panel.ai_status_label.text()

    # 切换目录视图、重新载入目录之后，标记仍然在。
    window.patient_view.setCurrentIndex(window.patient_view.findData(groups.MRI))
    assert marked(patient_a) and marked(exam_a)
    window.patient_view.setCurrentIndex(window.patient_view.findData(groups.ALL))
    window._on_catalog_done(catalog)
    patient_a = features._patient_item(window, FIRST_ID)
    exam_a = features._exam_item(window, FIRST_ID)
    patient_b = features._patient_item(window, SECOND_ID)
    exam_b = features._exam_item(window, SECOND_ID)
    assert marked(patient_a) and marked(exam_a) and not marked(patient_b) and not marked(exam_b)

    # 在另一位患者身上时完成：左下角跳出自动渐隐浮窗（非传统弹窗），且患者姓名列继续保留渐变闪烁红点！
    panel._ai_cache.results[series_a] = result_a
    end_job(worker, result_a)
    assert marked(patient_a) and marked(exam_a)
    assert patient_a.toolTip(0).endswith(DONE) and FIRST_NAME in patient_a.toolTip(0)
    assert exam_a.toolTip(0) == DONE
    assert window._ai_marker_timer.isActive() and window._ai_jobs == []
    assert len(window._ai_unread_done) == 1
    assert not panel._ai_workers
    assert panel.ai_run_button.text() == "服务器 AI 预勾画"
    assert panel.ai_run_button.toolTip() == panel._ai_run_tip
    box = window._ai_done_box
    assert box is not None and box.isVisible() and not isinstance(box, QMessageBox)
    assert box.x() <= 30                                 # 锚定在主窗口左下角
    assert box.testAttribute(Qt.WA_ShowWithoutActivating)
    assert box.text() == f"{FIRST_NAME}（{exam_a.text(0)}）的 AI 测量已完成。", box.text()
    assert SECOND_NAME not in box.text()
    assert button_texts(box) == ["查看", "×"]

    # 模拟过段时间左下角浮窗自动消失：浮窗隐藏后，患者姓名列的渐变闪烁红点依然保留！
    box._fading_out = True
    box._on_fade_finished()
    assert not box.isVisible()
    assert marked(patient_a) and marked(exam_a) and window._ai_marker_timer.isActive()

    # 点开那次检查（或通过浮窗「查看」跳转）：未读红点清除，并自动打开 AI 标注叠加显示。
    window._canvases["sagittal"].set_ai_overlay_visible(False)
    assert not window.ai_overlay_button.isChecked()
    features._open(window, exam_a)
    assert not (marked(patient_a) or marked(exam_a))
    assert not window._ai_marker_timer.isActive()
    assert window._volumes["sagittal"].series_dir == series_a
    assert window.ai_overlay_button.isChecked() and sag._ai_overlay_visible
    assert window._ai_reveal is None


def check_staying_on_the_same_patient(window):
    """一直停在原患者身上：左下角跳出轻提示（无「查看」按钮），渐变红点在确认操作后清除。"""
    panel = window.measurement_panel
    exam_a = features._exam_item(window, FIRST_ID)
    features._open(window, exam_a)
    sag = window._canvases["sagittal"]
    result = fake_result(sag._vol)
    with patch("app.measurement_panel.QMessageBox.question", return_value=QMessageBox.Yes) as question:
        worker = start_ai(window)
        # 这位患者已有缓存结果，所以先问是否重新推理。
        assert question.call_count == 1
        window._ai_done_box.close()
        end_job(worker, result)
    assert window._ai_done_box.isVisible() and FIRST_NAME in window._ai_done_box.text()
    assert button_texts(window._ai_done_box) == ["×"]
    assert window.ai_overlay_button.isChecked() and sag._ai_overlay_visible
    assert panel.ai_run_button.toolTip() == panel._ai_run_tip
    patient_item = features._patient_item(window, FIRST_ID)
    assert marked(patient_item)
    window._acknowledge_current_ai_unread()
    assert not marked(patient_item) and not window._ai_marker_timer.isActive()


def check_failure_and_cancel(window):
    """失败时说明是哪位患者的任务；用户取消时不打扰。"""
    panel = window.measurement_panel
    exam_b = features._exam_item(window, SECOND_ID)
    exam_a = features._exam_item(window, FIRST_ID)
    features._open(window, exam_b)
    patient_b = features._patient_item(window, SECOND_ID)
    worker = start_ai(window)
    features._open(window, exam_a)
    # 关掉上一段留下的完成弹窗；失败和取消都不应该再出现完成弹窗。
    box_before = window._ai_done_box
    box_before.close()
    with patch("app.measurement_panel.QMessageBox.warning", return_value=QMessageBox.Ok) as warning:
        end_job(worker, error="服务器连接超时")
    assert warning.call_count == 1
    message = warning.call_args[0][2]
    assert message.startswith(f"{SECOND_NAME} 的 AI 推理未完成。") and "服务器连接超时" in message, message
    assert not marked(patient_b) and not window._ai_marker_timer.isActive()
    assert window._ai_done_box is box_before and not box_before.isVisible()

    # 停在同一位患者身上失败：弹窗只写错误本身，不重复患者姓名。
    features._open(window, exam_b)
    worker = start_ai(window)
    with patch("app.measurement_panel.QMessageBox.warning", return_value=QMessageBox.Ok) as warning:
        end_job(worker, error="服务器连接超时")
    assert warning.call_args[0][2] == "服务器连接超时"
    assert not window._ai_marker_timer.isActive()

    # 取消：没有弹窗，标记清除。
    states = []
    panel.ai_job_ended.connect(lambda state, job: states.append(state))
    worker = start_ai(window)
    assert marked(patient_b)
    with patch("app.measurement_panel.QMessageBox.warning", return_value=QMessageBox.Ok) as warning:
        end_job(worker, error="已取消")
    assert warning.call_count == 0
    assert not marked(patient_b) and not window._ai_marker_timer.isActive()
    assert not box_before.isVisible()

    # 请求发出后被取消：线程直接结束，既没有结果也没有报错，同样按取消处理。
    worker = start_ai(window)
    assert marked(patient_b)
    worker.finished.emit()
    QApplication.processEvents()
    assert states[-1] == "cancelled"
    assert not marked(patient_b) and not window._ai_marker_timer.isActive()
    assert not box_before.isVisible() and not panel._ai_workers


def check_returning_during_a_job(window):
    """任务运行中离开再回到同一位患者：影像会重新加载，按钮仍然认得这个任务。"""
    panel = window.measurement_panel
    exam_a = features._exam_item(window, FIRST_ID)
    exam_b = features._exam_item(window, SECOND_ID)
    features._open(window, exam_a)
    sag = window._canvases["sagittal"]
    series_a = sag._vol.series_dir
    first_volume = sag._vol
    with patch("app.measurement_panel.QMessageBox.question", return_value=QMessageBox.Yes):
        worker = start_ai(window)                     # A 已有缓存结果，先确认是否重跑
    features._open(window, exam_b)
    features._open(window, exam_a)
    assert sag._vol is not first_volume              # 回到同一位患者时影像是重新加载的
    assert list(panel._ai_workers) == [worker]       # 任务一直在跑，没有被打断，也没有重复提交
    assert panel.ai_run_button.text() == "取消 AI 推理" and len(panel._ai_queue) == 0
    assert len(window._ai_jobs) == 1 and marked(features._patient_item(window, FIRST_ID))
    if window._ai_done_box is not None:
        window._ai_done_box.close()
    result = fake_result(sag._vol)
    panel._ai_cache.results[series_a] = result
    end_job(worker, result)
    # 完成时正停在这位患者上：照常自动显示 AI 标注，左下角提示不需要「查看」按钮。
    assert window.ai_overlay_button.isChecked() and sag._ai_overlay_visible
    assert FIRST_NAME in window._ai_done_box.text() and button_texts(window._ai_done_box) == ["×"]
    assert marked(features._patient_item(window, FIRST_ID))
    window._acknowledge_current_ai_unread()
    assert not marked(features._patient_item(window, FIRST_ID))


def check_anonymized_display(window):
    """匿名显示时，标记的提示和弹窗都不出现患者姓名。"""
    panel = window.measurement_panel
    exam_b = features._exam_item(window, SECOND_ID)
    exam_a = features._exam_item(window, FIRST_ID)
    features._open(window, exam_b)
    series_b = window._canvases["sagittal"]._vol.series_dir
    result = fake_result(window._canvases["sagittal"]._vol)
    window._ai_done_box.close()
    worker = start_ai(window)
    worker.progress.emit("服务器推理中：测试")
    features._open(window, exam_a)
    patient_b = features._patient_item(window, SECOND_ID)
    exam_b = features._exam_item(window, SECOND_ID)

    window.anon_button.click()
    assert marked(patient_b) and marked(exam_b)
    assert patient_b.toolTip(0).startswith("匿名患者") and patient_b.toolTip(0).endswith(RUNNING)
    assert SECOND_NAME not in patient_b.toolTip(0)
    panel._ai_cache.results[series_b] = result
    end_job(worker, result)
    box = window._ai_done_box
    assert box.isVisible()
    assert box.text() == f"匿名患者（{exam_b.text(0)}）的 AI 测量已完成。", box.text()
    assert SECOND_NAME not in box.text() and SECOND_ID not in box.informativeText()

    # 弹窗还开着时关闭匿名显示：改回真实姓名，且点「查看」后清除未读红点。
    window.anon_button.click()
    assert SECOND_NAME in box.text() and "匿名患者" not in box.text()
    next(button for button in box.buttons() if button.text() == "查看").click()
    base._wait(lambda: window._exam_item is exam_b and not window._load_requests)
    assert not marked(patient_b)


def check_closing_stops_the_marker(window):
    exam_a = features._exam_item(window, FIRST_ID)
    features._open(window, exam_a)
    with patch("app.measurement_panel.QMessageBox.question", return_value=QMessageBox.Yes):
        worker = start_ai(window)
    QTimer.singleShot(0, worker.finished.emit)
    features._close(window)
    assert worker.interrupted
    assert not window._ai_marker_timer.isActive()
    assert not window._ai_done_box.isVisible()


def check_local_queue(window):
    """以单槽验证本地等待、取消与自动补位。"""
    panel = window.measurement_panel
    panel.AI_MAX_ACTIVE = 1
    sag = window._canvases["sagittal"]
    exam_a = features._exam_item(window, FIRST_ID)
    exam_b = features._exam_item(window, SECOND_ID)
    exam_c = features._exam_item(window, THIRD_ID)
    patient_a = features._patient_item(window, FIRST_ID)
    patient_b = features._patient_item(window, SECOND_ID)
    patient_c = features._patient_item(window, THIRD_ID)
    yes = patch("app.measurement_panel.QMessageBox.question", return_value=QMessageBox.Yes)
    warn = patch("app.measurement_panel.QMessageBox.warning", return_value=QMessageBox.Ok)
    # 从「谁都没有缓存结果」开始，下面每一步是否询问都可以确定。
    # 面板里当前序列的缓存结果是打开检查时读进来的，清空后要让它重新读一次。
    panel._ai_cache.results.clear()
    panel._refresh_ai_cache()
    assert panel._ai_cached is None
    if window._ai_done_box is not None:
        window._ai_done_box.close()
    popup = window._ai_done_box          # 取消排队不应该产生新的完成提示

    # A 正在推理时给 B、C 点按钮：都进本地队列，服务器只收到 A 这一个任务。
    features._open(window, exam_a)
    worker_a = start_ai(window)
    worker_a.progress.emit("服务器推理中：测试")
    vol_a = sag._vol
    features._open(window, exam_b)
    assert enqueue(window) == 0                       # B 没有缓存结果，不询问
    series_b = sag._vol.series_dir
    assert list(panel._ai_workers) == [worker_a] and [job["series_dir"] for job in panel._ai_queue] == [series_b]
    assert panel.ai_run_button.text() == "取消排队" and "没有发给服务器" in panel.ai_run_button.toolTip()
    assert "已加入 AI 队列，前面还有 1 个任务" in panel.ai_status_label.text()
    assert patient_a.toolTip(0).endswith(RUNNING) and patient_b.toolTip(0).endswith(QUEUED)
    assert exam_b.toolTip(0) == QUEUED and not marked(patient_c)
    features._open(window, exam_c)
    assert enqueue(window) == 0
    vol_c = sag._vol
    series_c = vol_c.series_dir
    assert [job["series_dir"] for job in panel._ai_queue] == [series_b, series_c]
    assert "已加入 AI 队列，前面还有 2 个任务" in panel.ai_status_label.text()
    assert patient_c.toolTip(0).endswith(QUEUED) and exam_c.toolTip(0) == QUEUED
    assert len(window._ai_jobs) == 3 and window._ai_marker_timer.isActive()

    # 回到 B 再点一次：取消 B 的排队，不影响正在运行的 A，C 仍在队列里。
    features._open(window, exam_b)
    assert panel.ai_run_button.text() == "取消排队"
    assert enqueue(window) == 0                       # 取消排队不经过「是否重跑」的询问
    assert not worker_a.interrupted
    assert [job["series_dir"] for job in panel._ai_queue] == [series_c]
    assert not marked(patient_b) and exam_b.icon(0).isNull()
    assert marked(patient_a) and marked(patient_c)
    assert len(window._ai_jobs) == 2
    assert panel.ai_run_button.text() == "服务器 AI 预勾画"
    assert "目前还有 2 个 AI 任务" in panel.ai_run_button.toolTip()
    assert "另有 2 个 AI 任务在排队或运行" in panel.ai_status_label.text()
    assert window._ai_done_box is popup and (popup is None or not popup.isVisible())

    # A 完成：左下角浮窗说明是 A，A 保留未读渐变红点；C 这时才发给服务器，标记从「排队」变成「进行中」。
    result_a = fake_result(vol_a)
    panel._ai_cache.results[vol_a.series_dir] = result_a
    end_job(worker_a, result_a)
    assert window._ai_done_box.isVisible() and FIRST_NAME in window._ai_done_box.text()
    assert button_texts(window._ai_done_box) == ["查看", "×"]
    worker_c = next(iter(panel._ai_workers), None)
    assert isinstance(worker_c, FakeWorker) and worker_c is not worker_a
    worker_c.progress.emit("服务器推理中：测试")
    assert worker_c.vol.series_dir == series_c and panel._ai_queue == []
    assert marked(patient_a) and patient_a.toolTip(0).endswith(DONE)
    assert patient_c.toolTip(0).endswith(RUNNING)
    assert exam_c.toolTip(0) == RUNNING
    assert len(window._ai_jobs) == 1 and window._ai_marker_timer.isActive()

    # C 完成：左下角浮窗切换为 C，A 和 C 在被点开查看前继续保留渐变呼吸红点；点开查看后清除。
    result_c = fake_result(vol_c)
    panel._ai_cache.results[series_c] = result_c
    end_job(worker_c, result_c)
    assert THIRD_NAME in window._ai_done_box.text()
    assert not panel._ai_workers and window._ai_jobs == []
    assert marked(patient_a) and marked(patient_c) and window._ai_marker_timer.isActive()
    features._open(window, exam_a)
    assert not marked(patient_a) and marked(patient_c)
    features._open(window, exam_c)
    assert not (marked(patient_a) or marked(patient_b) or marked(patient_c))
    assert not window._ai_marker_timer.isActive()

    # 因单个任务自身的原因失败（例如超时）：队列照常继续，下一位自动开始。
    window._ai_done_box.close()
    features._open(window, exam_a)
    with yes:
        worker_a = start_ai(window)                   # A 已有缓存结果，先确认是否重跑
    features._open(window, exam_b)
    assert enqueue(window) == 0                       # B 还没有缓存结果，不询问
    with warn as warning:
        end_job(worker_a, error="等待服务器推理超时（>900s）")
    message = warning.call_args[0][2]
    assert message.startswith(f"{FIRST_NAME} 的 AI 推理未完成。"), message
    assert "排队中的另外" not in message
    worker_b = next(iter(panel._ai_workers), None)
    assert isinstance(worker_b, FakeWorker) and worker_b.vol.series_dir == series_b
    worker_b.progress.emit("服务器推理中：测试")
    assert marked(patient_b) and patient_b.toolTip(0).endswith(RUNNING)

    # 连不上服务器，但队列里已经没有别的任务：提示里不提排队。
    with warn as warning:
        end_job(worker_b, error=UNREACHABLE)
    assert "排队中的另外" not in warning.call_args[0][2]
    assert not window._ai_done_box.isVisible() and not window._ai_marker_timer.isActive()

    # 连不上服务器且后面还有排队的任务：其余任务一并取消，没有发给服务器，只提示一次。
    features._open(window, exam_a)
    with yes:
        worker_a = start_ai(window)
    features._open(window, exam_b)
    assert enqueue(window) == 0
    features._open(window, exam_c)
    assert enqueue(window) == 1                       # C 已经有缓存结果，先确认是否重跑
    assert len(panel._ai_queue) == 2
    with warn as warning:
        end_job(worker_a, error=UNREACHABLE)
    assert warning.call_count == 1
    message = warning.call_args[0][2]
    assert message.startswith(f"{FIRST_NAME} 的 AI 推理未完成。"), message
    assert "排队中的另外 2 个任务已取消" in message, message
    assert panel._ai_queue == [] and not panel._ai_workers
    assert not (marked(patient_a) or marked(patient_b) or marked(patient_c))
    assert window._ai_jobs == [] and not window._ai_marker_timer.isActive()
    assert not window._ai_done_box.isVisible()

    # 关闭窗口：还在排队的任务直接放弃，不会再发给服务器。
    features._open(window, exam_a)
    with yes:
        worker_a = start_ai(window)
    features._open(window, exam_b)
    enqueue(window)
    QTimer.singleShot(0, worker_a.finished.emit)
    features._close(window)
    assert worker_a.interrupted and panel._ai_queue == []
    QApplication.processEvents()
    assert not panel._ai_workers and panel._ai_queue == []
    assert not window._ai_marker_timer.isActive()


def main():
    QApplication.instance() or QApplication(sys.argv)
    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp)
        # 患者分组和日志都写到临时目录，不碰本机的真实设置。
        os.environ["LOCALAPPDATA"] = str(root / "settings")
        first = base._make_exam(root, "20240121", True, patient_id=FIRST_ID)
        second = base._make_exam(root, "20241122", False, patient_id=SECOND_ID)
        third = base._make_exam(root, "20250115", False, patient_id=THIRD_ID)
        features._name_exam(first, FIRST_NAME, FIRST_ID)
        features._name_exam(second, SECOND_NAME, SECOND_ID)
        features._name_exam(third, THIRD_NAME, THIRD_ID)
        catalog = base.load_catalog_module().build_catalog(root)
        store = base.MeasurementStore(root=root / "records", legacy_root=root / "legacy")

        def new_window():
            window = MainWindow(data_root=root, autoload_catalog=False, measurement_store=store,
                                measurement_rater=base.SESSION_RATER)
            window.show()
            window._on_catalog_done(catalog)
            window.measurement_panel._ai_cache = FakeCache()
            return window

        window = new_window()
        check_marker_follows_the_right_patient(window, catalog)
        check_staying_on_the_same_patient(window)
        check_failure_and_cancel(window)
        check_returning_during_a_job(window)
        check_anonymized_display(window)
        check_closing_stops_the_marker(window)

        # 排队场景的最后一步会关闭窗口，所以放在另开的新窗口里验证。
        check_local_queue(new_window())
    print("AI marker passed: blinking marker on the right patient, completion popup with jump, "
          "local queue, failure, cancel, anonymised display and clean shutdown.")


if __name__ == "__main__":
    main()
