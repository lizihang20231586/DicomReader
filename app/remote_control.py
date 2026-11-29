# -*- coding: utf-8 -*-
"""Local TCP remote-control bridge for live MainWindow interaction."""
from __future__ import annotations

import json
import logging
import os
import time
from pathlib import Path

from PySide6.QtCore import QByteArray, QItemSelectionModel, QObject, Qt, QTimer
from PySide6.QtNetwork import QHostAddress, QTcpServer

from spine_reader.config import READER_DIR

log = logging.getLogger("dicom-reader.app")

OUTPUT_ROOT = READER_DIR / "outputs"

ROLE_SERIES_DIR = Qt.UserRole + 1
ROLE_KIND = Qt.UserRole + 3
ROLE_DATA = Qt.UserRole + 4
PLANES = ("sagittal", "axial", "coronal")

DEFAULT_PORT = int(os.environ.get("DICOM_READER_PORT", "18765"))
STATE_FILE = OUTPUT_ROOT / "gui_remote.json"


class GuiRemoteServer(QObject):
    """Non-blocking localhost JSON-RPC style server running on the Qt main thread."""

    def __init__(self, window):
        super().__init__(window)
        self.window = window
        self.server = QTcpServer(self)
        self.port = None
        self._buffers = {}
        self.server.newConnection.connect(self._on_new_connection)

    def start(self, base_port: int = DEFAULT_PORT) -> int | None:
        if os.environ.get("QT_QPA_PLATFORM") == "offscreen":
            return None
        for port in range(base_port, base_port + 15):
            if self.server.listen(QHostAddress.LocalHost, port):
                self.port = port
                self._write_state_file()
                return port
        return None

    def stop(self):
        if self.server.isListening():
            self.server.close()
        try:
            if STATE_FILE.is_file():
                data = json.loads(STATE_FILE.read_text(encoding="utf-8"))
                if data.get("pid") == os.getpid():
                    STATE_FILE.unlink(missing_ok=True)
        except Exception:
            pass

    def _write_state_file(self):
        try:
            STATE_FILE.parent.mkdir(parents=True, exist_ok=True)
            STATE_FILE.write_text(
                json.dumps(
                    {
                        "host": "127.0.0.1",
                        "port": self.port,
                        "pid": os.getpid(),
                        "started_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
                    },
                    ensure_ascii=False,
                    indent=2,
                ),
                encoding="utf-8",
            )
        except Exception:
            pass

    def _on_new_connection(self):
        while self.server.hasPendingConnections():
            sock = self.server.nextPendingConnection()
            self._buffers[sock] = b""
            sock.readyRead.connect(lambda s=sock: self._on_ready_read(s))
            sock.disconnected.connect(lambda s=sock: self._on_disconnected(s))

    def _on_disconnected(self, sock):
        self._buffers.pop(sock, None)
        sock.deleteLater()

    def _on_ready_read(self, sock):
        if sock not in self._buffers:
            return
        self._buffers[sock] += bytes(sock.readAll())
        while b"\n" in self._buffers[sock]:
            line, self._buffers[sock] = self._buffers[sock].split(b"\n", 1)
            line = line.strip()
            if not line:
                continue
            try:
                req = json.loads(line.decode("utf-8"))
            except Exception as exc:
                self._send_json(sock, {"ok": False, "error": f"Invalid JSON: {exc}"})
                continue
            self._handle_request(sock, req)

    def _send_json(self, sock, payload: dict):
        try:
            if getattr(self.window, "_anonymized", False):
                from app.privacy import anonymous_payload
                payload = anonymous_payload(payload)
            raw = (json.dumps(payload, ensure_ascii=False) + "\n").encode("utf-8")
            sock.write(QByteArray(raw))
            sock.flush()
        except Exception:
            pass

    def _is_busy(self) -> bool:
        w = self.window
        if w._catalog_worker is not None:
            return True
        if w._exam is not None and (not w._ready or bool(w._load_requests)):
            return True
        return bool(getattr(w, "_derive_pending", False))

    def _wait_until_idle(self, callback, timeout_ms: int = 15000):
        deadline = time.monotonic() + (timeout_ms / 1000.0)

        def poll():
            if not self._is_busy() or time.monotonic() >= deadline:
                callback()
            else:
                QTimer.singleShot(40, poll)

        QTimer.singleShot(20, poll)

    def _derived_status(self) -> dict:
        window = getattr(self.window, "_derived_window", None)
        if window is None or not window.isVisible():
            return {"open": False, "loaded": False, "n_slices": 0, "slice_number": None}
        volume = window.volume
        return {
            "open": True,
            "loaded": volume is not None,
            "n_slices": int(volume.array.shape[0]) if volume is not None else 0,
            "slice_number": window.canvas.current_slice() + 1 if volume is not None else None,
        }

    def _handle_request(self, sock, req: dict):
        action = str(req.get("action") or "status").strip().lower()
        timeout_ms = int(req.get("timeout_ms") or 15000)

        def execute_when_catalog_ready():
            try:
                self._dispatch_action(sock, action, req, timeout_ms)
            except Exception as exc:  # noqa: BLE001 - 回给调用方并记入日志
                log.error("远程操作失败：%s：%s: %s", action, type(exc).__name__, exc)
                self._send_json(
                    sock,
                    {
                        "ok": False,
                        "action": action,
                        "error": f"{type(exc).__name__}: {exc}",
                        "status": self.collect_status(),
                    },
                )

        if self.window._catalog_worker is not None and action != "ping":
            self._wait_until_idle(execute_when_catalog_ready, timeout_ms=timeout_ms)
        else:
            execute_when_catalog_ready()

    def _dispatch_action(self, sock, action: str, req: dict, timeout_ms: int):
        w = self.window
        if action in ("ping", "status"):
            self._send_json(sock, {"ok": True, "action": action, "status": self.collect_status()})
            return

        if action == "bring_to_front":
            self._bring_to_front()
            self._send_json(sock, {"ok": True, "action": action, "status": self.collect_status()})
            return

        if action == "open_exam":
            query = str(req.get("query") or "").strip()
            study_date = str(req.get("study_date") or "").strip().replace("-", "")
            exam_index = int(req.get("exam_index", 0))
            if not query:
                self._send_json(sock, {"ok": False, "action": action, "error": "Missing 'query' parameter"})
                return
            exam_item = self._find_exam_item(query, study_date, exam_index)
            if exam_item is None:
                self._send_json(
                    sock,
                    {"ok": False, "action": action, "error": f"未找到匹配的检查: query={query!r}, study_date={study_date!r}"},
                )
                return
            if req.get("bring_to_front", True):
                self._bring_to_front()
            w._expand_patient_path(exam_item)
            exam_item.setExpanded(True)
            w.tree.setCurrentItem(exam_item, 0, QItemSelectionModel.ClearAndSelect)
            w.tree.scrollToItem(exam_item)
            self._wait_until_idle(
                lambda: self._send_json(sock, {"ok": True, "action": action, "status": self.collect_status()}),
                timeout_ms=timeout_ms,
            )
            return

        if action == "search_patient":
            w.search_edit.setText(str(req.get("text") or ""))
            w._search_timer.stop()
            w._apply_patient_filter()
            hits = [
                {"exam_folder": (it.data(0, ROLE_DATA) or {}).get("exam_folder"),
                 "study_date_display": (it.data(0, ROLE_DATA) or {}).get("study_date_display"),
                 "patient": (it.parent().data(0, ROLE_DATA) or {}).get("display_name")}
                for it in getattr(w, "_search_hits", [])[:50]
            ]
            self._send_json(sock, {"ok": True, "action": action, "summary": w.search_info.text(),
                                   "hits": hits, "status": self.collect_status()})
            return

        if action == "set_roi":
            role = str(req.get("role") or w._active_role or "sagittal").strip().lower()
            canvas = w._canvases.get(role)
            points = req.get("points") or []
            if canvas is None or w._volumes.get(role) is None or len(points) < 3:
                self._send_json(sock, {"ok": False, "action": action, "error": "需要已加载窗格与 ≥3 个 (i,j) 顶点"})
                return
            w._set_active(role)
            w.roi_button.setChecked(True)
            canvas.set_roi_points(points)
            self._send_json(sock, {"ok": True, "action": action, "status": self.collect_status()})
            return

        if action in ("roi_stats", "measure"):
            role = req.get("role")
            if role:
                w._set_active(str(role).strip().lower())
            record, error = w._measure_context()
            if record is None:
                self._send_json(sock, {"ok": False, "action": action, "error": error})
                return
            if req.get("record") or action == "measure":
                w._add_result(record)
            if req.get("show_histogram"):
                w._show_histogram()
            out = {
                k: v
                for k, v in record.items()
                if k not in ("histogram", "bin_edges", "raw", "norm255", "display255")
            }
            self._send_json(sock, {"ok": True, "action": action, "stats": out, "status": self.collect_status()})
            return

        if action == "clear_roi":
            for canvas in w._canvases.values():
                canvas.clear_roi()
            self._send_json(sock, {"ok": True, "action": action, "status": self.collect_status()})
            return

        if action == "switch_phase":
            phase = str(req.get("phase") or req.get("role") or "t2").strip().lower()
            w._switch_phase(phase)
            self._wait_until_idle(
                lambda: self._send_json(sock, {"ok": True, "action": action, "status": self.collect_status()}),
                timeout_ms=timeout_ms,
            )
            return

        if action == "select_series":
            if w._exam_item is None:
                self._send_json(sock, {"ok": False, "action": action, "error": "当前未打开任何检查"})
                return
            role = str(req.get("role") or "").strip().lower()
            series_q = str(req.get("series") or "").strip().lower()
            if role in ("t2", "t2_fs", "t1", "ce") and not series_q:
                w._switch_phase(role)
                self._wait_until_idle(
                    lambda: self._send_json(sock, {"ok": True, "action": action, "status": self.collect_status()}),
                    timeout_ms=timeout_ms,
                )
                return
            target_item = None
            if role in ("default", "exam", ""):
                if not series_q:
                    target_item = w._exam_item
            if target_item is None and role in PLANES:
                planned_dir = w._planned.get(role)
                if planned_dir:
                    target_item = self._find_series_item_in_exam(w._exam_item, planned_dir)
            if target_item is None and role in ("sagittal_t2_fs", "sagittal_t1", "sagittal_t1_fs", "ce_sagittal", "ce_axial", "ce_coronal"):
                disc_row = (w._discovered or {}).get(role)
                if disc_row and disc_row.get("series_dir"):
                    target_item = self._find_series_item_in_exam(w._exam_item, str(disc_row["series_dir"]))
            if target_item is None and series_q:
                target_item = self._find_series_item_in_exam(w._exam_item, series_q)
            if target_item is None:
                self._send_json(
                    sock,
                    {"ok": False, "action": action, "error": f"当前检查下未找到匹配序列: role={role!r}, series={series_q!r}"},
                )
                return
            w.tree.setCurrentItem(target_item, 0, QItemSelectionModel.ClearAndSelect)
            w.tree.scrollToItem(target_item)
            self._wait_until_idle(
                lambda: self._send_json(sock, {"ok": True, "action": action, "status": self.collect_status()}),
                timeout_ms=timeout_ms,
            )
            return

        if action == "set_layout":
            mode = str(req.get("mode") or "horizontal").strip().lower()
            if mode not in ("single", "horizontal", "vertical", "three"):
                self._send_json(sock, {"ok": False, "action": action, "error": f"不支持的布局模式: {mode}"})
                return
            w._set_layout_mode(mode)
            ok = (w._layout_mode == mode)
            msg = "" if ok else "切换未生效（如当前检查无原始冠状位则无法开启三窗）"
            self._send_json(
                sock,
                {"ok": ok, "action": action, "message": msg, "status": self.collect_status()},
            )
            return

        if action == "set_sync":
            enabled = bool(req.get("enabled", True))
            w.sync_button.setChecked(enabled)
            self._send_json(sock, {"ok": True, "action": action, "status": self.collect_status()})
            return

        if action == "goto_slice":
            role = str(req.get("role") or w._active_role or "sagittal").strip().lower()
            canvas = w._canvases.get(role)
            vol = w._volumes.get(role)
            if canvas is None or vol is None or vol.array is None:
                self._send_json(sock, {"ok": False, "action": action, "error": f"窗格 {role} 尚未加载序列"})
                return
            n_slices = int(vol.array.shape[0])
            if "slice_number" in req and req["slice_number"] is not None:
                k = int(req["slice_number"]) - 1
            elif "slice_index" in req and req["slice_index"] is not None:
                k = int(req["slice_index"])
            elif "delta" in req and req["delta"] is not None:
                k = canvas.current_slice() + int(req["delta"])
            else:
                pos = str(req.get("position") or "middle").strip().lower()
                if pos == "first":
                    k = 0
                elif pos == "last":
                    k = n_slices - 1
                else:
                    k = n_slices // 2
            k = max(0, min(n_slices - 1, k))
            w._set_active(role)
            canvas.goto_slice(k)
            self._send_json(sock, {"ok": True, "action": action, "status": self.collect_status()})
            return

        if action == "locate_axial":
            sag_canvas = w._canvases["sagittal"]
            sag_geom = sag_canvas.current_geometry()
            if sag_geom is None:
                self._send_json(sock, {"ok": False, "action": action, "error": "矢状位尚未加载"})
                return
            i = float(req.get("i", sag_geom.cols / 2.0))
            j = float(req.get("j", sag_geom.rows / 2.0))
            w._locate_axial(i, j)
            self._send_json(
                sock,
                {"ok": True, "action": action, "clicked_pixel": [i, j], "status": self.collect_status()},
            )
            return

        if action == "set_window":
            role = str(req.get("role") or "all").strip().lower()
            mode = str(req.get("mode") or "auto").strip().lower()
            targets = (
                [r for r in (*PLANES, "other") if not w._canvases[r].isHidden() and w._volumes.get(r) is not None]
                if role == "all"
                else ([role] if role in w._canvases and w._volumes.get(role) is not None else [])
            )
            if not targets:
                self._send_json(sock, {"ok": False, "action": action, "error": f"没有可调节的已加载窗格: role={role}"})
                return
            for r in targets:
                c = w._canvases[r]
                if mode == "auto":
                    c.auto_window_percentile()
                elif mode == "default":
                    c._auto_window_from_dicom_or_pixels()
                    c.update()
                elif mode == "custom" and "ww" in req and "wc" in req:
                    c._ww = max(1.0, float(req["ww"]))
                    c._wc = float(req["wc"])
                    c.update()
                if req.get("reset_view"):
                    from PySide6.QtCore import QPointF
                    c._zoom = 1.0
                    c._pan = QPointF()
                    c.update()
            self._send_json(sock, {"ok": True, "action": action, "status": self.collect_status()})
            return

        if action == "screenshot":
            from app.screenshots import capture_screenshot
            out_path = Path(req.get("out_path") or (OUTPUT_ROOT / "gui_live_screenshot.png"))
            target = str(req.get("target") or "window").strip().lower()
            if target not in {"window", "review", "active", *w._canvases}:
                target = "window"  # Preserve the legacy default for unknown targets.
            try:
                captured = capture_screenshot(w, out_path, target=target)
            except (OSError, ValueError, RuntimeError) as exc:
                self._send_json(sock, {"ok": False, "action": action, "error": str(exc)})
                return
            self._send_json(
                sock,
                {
                    "ok": True,
                    "action": action,
                    **captured,
                    "status": self.collect_status(),
                },
            )
            return

        # ---- 以下为后加的动作；上方原有动作的参数与返回保持不变 ----
        if action == "set_measure_tool":
            from spine_reader.measure_geometry import MIN_POINTS
            tool = req.get("tool")
            tool = None if tool in (None, "", "none", "off") else str(tool).strip().lower()
            if tool is not None and tool not in MIN_POINTS:
                self._send_json(sock, {"ok": False, "action": action,
                                       "error": "tool 须为 none 或 " + "、".join(MIN_POINTS)})
                return
            w._set_measure_tool(tool)
            self._send_json(sock, {"ok": True, "action": action, "measure_tool": tool,
                                   "status": self.collect_status()})
            return

        if action == "clear_measurements":
            for canvas in w._canvases.values():
                canvas.clear_measurements(all_slices=True)
            self._send_json(sock, {"ok": True, "action": action, "status": self.collect_status()})
            return

        if action == "add_measurement":
            role = str(req.get("role") or w._active_role or "sagittal").strip().lower()
            kind = str(req.get("kind") or "line").strip().lower()
            try:
                points = [(float(point[0]), float(point[1])) for point in (req.get("points") or [])]
                if role not in w._canvases or w._volumes.get(role) is None:
                    raise ValueError(f"窗格 {role} 尚未加载序列")
                if w._canvases[role].measurement_spacing() is None:
                    raise ValueError("当前层缺少有效像素间距")
                w._set_active(role)
                w._canvases[role].add_measurement(kind, points)
            except (TypeError, ValueError, IndexError) as exc:
                self._send_json(sock, {"ok": False, "action": action, "error": str(exc)})
                return
            record = w._measurement_record()
            if req.get("record"):
                w._add_result(record)
            self._send_json(sock, {"ok": True, "action": action, "measurement": record,
                                   "status": self.collect_status()})
            return

        if action == "set_anonymize":
            enabled = bool(req.get("enabled", True))
            w._set_anonymized(enabled)
            self._send_json(sock, {"ok": True, "action": action, "anonymized": enabled,
                                   "status": self.collect_status()})
            return

        if action == "derived_coronal":
            if req.get("open", True):
                if w._derived_window is None or not w._derived_window.isVisible():
                    w._toggle_derived_coronal()
            elif w._derived_window is not None:
                w._derived_window.close()
            self._wait_until_idle(
                lambda: self._send_json(sock, {"ok": True, "action": action,
                                               "derived_coronal": self._derived_status(),
                                               "status": self.collect_status()}),
                timeout_ms=timeout_ms,
            )
            return

        if action == "locate":
            origin = str(req.get("from") or "axial").strip().lower()
            if origin == "derived":
                source = w._derived_window.canvas if w._derived_window is not None else None
                check_frame = False
            elif origin in w._canvases:
                source, check_frame = w._canvases[origin], True
            else:
                self._send_json(sock, {"ok": False, "action": action,
                                       "error": "from 须为 sagittal、axial、coronal 或 derived"})
                return
            frame = source.current_geometry() if source is not None else None
            if frame is None:
                self._send_json(sock, {"ok": False, "action": action, "error": f"{origin} 窗格尚未加载序列"})
                return
            i = float(req.get("i", frame.cols / 2.0))
            j = float(req.get("j", frame.rows / 2.0))
            w._locate_point(frame, i, j, skip=origin, check_frame=check_frame)
            self._send_json(sock, {"ok": True, "action": action, "from": origin,
                                   "clicked_pixel": [i, j], "status": self.collect_status()})
            return

        self._send_json(sock, {"ok": False, "action": action, "error": f"未知操作: {action}"})

    def _bring_to_front(self):
        w = self.window
        if w.isMinimized():
            w.showNormal()
        w.raise_()
        w.activateWindow()

    def _find_exam_item(self, query: str, study_date: str, exam_index: int):
        w = self.window
        q = query.lower()
        matched_exams = []
        for p_item in w._patient_items:
            p_data = p_item.data(0, ROLE_DATA) or {}
            p_text = " ".join(
                [
                    str(p_data.get("patient_name") or ""),
                    str(p_data.get("display_name") or ""),
                    str(p_data.get("patient_id") or ""),
                    " ".join(str(x) for x in (p_data.get("patient_ids") or [])),
                ]
            ).lower()
            for j in range(p_item.childCount()):
                e_item = p_item.child(j)
                e_data = e_item.data(0, ROLE_DATA) or {}
                folder = str(e_data.get("exam_folder") or "").lower()
                supp_folder = str(e_data.get("supplement_exam_folder") or "").lower()
                e_date = str(e_data.get("study_date") or "").replace("-", "")
                supp_date = str(e_data.get("supplement_study_date") or "").replace("-", "")
                if q == folder or (supp_folder and q == supp_folder):
                    return e_item
                if q in folder or (supp_folder and q in supp_folder) or q in p_text:
                    if (
                        not study_date
                        or study_date in e_date
                        or study_date in folder
                        or (supp_date and study_date in supp_date)
                        or (supp_folder and study_date in supp_folder)
                    ):
                        matched_exams.append(e_item)
        if not matched_exams:
            return None
        idx = max(-len(matched_exams), min(len(matched_exams) - 1, exam_index))
        return matched_exams[idx]

    def _find_series_item_in_exam(self, exam_item, query: str):
        q = query.lower()
        for i in range(exam_item.childCount()):
            child = exam_item.child(i)
            sdir = str(child.data(0, ROLE_SERIES_DIR) or "")
            if sdir and (q == sdir.lower() or q in sdir.lower() or q in child.text(0).lower()):
                return child
            if child.data(0, ROLE_KIND) == "all":
                for j in range(child.childCount()):
                    sub = child.child(j)
                    sub_dir = str(sub.data(0, ROLE_SERIES_DIR) or "")
                    if sub_dir and (q == sub_dir.lower() or q in sub_dir.lower() or q in sub.text(0).lower()):
                        child.setExpanded(True)
                        return sub
        return None

    def collect_status(self) -> dict:
        w = self.window
        panes = {}
        for role, canvas in w._canvases.items():
            vol = w._volumes.get(role)
            vis = not canvas.isHidden()
            if not vis and vol is None:
                continue
            panes[role] = {
                "visible": vis,
                "loaded": vol is not None,
                "dicom_patient_name": vol.meta.get("patient_name", "") if vol else "",
                "dicom_patient_id": vol.meta.get("patient_id", "") if vol else "",
                "series_dir": vol.series_dir if vol else w._planned.get(role),
                "series_description": vol.meta.get("series_description", "") if vol else "",
                "series_uid": vol.meta.get("series_uid", "") if vol else "",
                "frame_uid": vol.meta.get("frame_uid", "") if vol else "",
                "slice_index": canvas.current_slice() if vol else None,
                "slice_number": (canvas.current_slice() + 1) if vol else None,
                "n_slices": int(vol.array.shape[0]) if (vol and vol.array is not None) else 0,
                "window_width": round(float(canvas._ww), 2) if vol else None,
                "window_center": round(float(canvas._wc), 2) if vol else None,
                "zoom": round(float(canvas._zoom), 3) if vol else None,
                "has_reference_line": canvas._reference is not None,
                "reference_line": [list(pt) for pt in canvas._reference] if canvas._reference is not None else None,
                "reference_status": canvas._reference_status,
            }
        hidden = bool(getattr(w, "_anonymized", False))
        patient_info = None
        if w._patient:
            patient_info = {
                "patient_name": "匿名患者" if hidden else w._patient.get("patient_name"),
                "patient_id": "" if hidden else w._patient.get("patient_id"),
                "display_name": "匿名患者" if hidden else w._patient.get("display_name"),
                "exam_count": w._patient.get("exam_count"),
            }
        exam_info = None
        if w._exam:
            exam_info = {
                "exam_folder": w._exam.get("exam_folder"),
                "study_date": w._exam.get("study_date"),
                "study_date_display": w._exam.get("study_date_display"),
                "study_uid": w._exam.get("study_uid"),
                "exam_dir": w._exam.get("exam_dir"),
            }
        result = {
            "port": self.port,
            "busy": self._is_busy(),
            "catalog_loaded": w._catalog is not None,
            "layout_mode": w._layout_mode,
            "sync_enabled": w.sync_button.isChecked(),
            "active_role": w._active_role,
            "coronal_available": "coronal" in w._planned,
            "anonymized": bool(getattr(w, "_anonymized", False)),
            "measure_tool": w.canvas.measure_tool(),
            "derived_coronal": self._derived_status(),
            "status_bar": w.statusBar().currentMessage(),
            "patient": patient_info,
            "exam": exam_info,
            "panes": panes,
        }
        if hidden:
            from app.privacy import anonymous_payload
            return anonymous_payload(result)
        return result


def send_gui_command(payload: dict, timeout: float = 20.0) -> dict:
    """Client helper for CLI / MCP to send a command to the running GUI instance."""
    import socket

    host = "127.0.0.1"
    port = DEFAULT_PORT
    if STATE_FILE.is_file():
        try:
            info = json.loads(STATE_FILE.read_text(encoding="utf-8"))
            host = info.get("host") or host
            port = int(info.get("port") or port)
        except Exception:
            pass
    raw = (json.dumps(payload, ensure_ascii=False) + "\n").encode("utf-8")
    with socket.create_connection((host, port), timeout=timeout) as sock:
        sock.settimeout(timeout)
        sock.sendall(raw)
        buf = b""
        while b"\n" not in buf:
            chunk = sock.recv(65536)
            if not chunk:
                break
            buf += chunk
    line = buf.split(b"\n", 1)[0].strip()
    if not line:
        raise RuntimeError("GUI 未返回响应数据")
    return json.loads(line.decode("utf-8"))
