# -*- coding: utf-8 -*-
"""Exercise the complete final-visit workflow with synthetic DICOM exams."""
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic

import numpy as np

from test_gui_offscreen import _make_exam

from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QApplication, QDialogButtonBox, QMessageBox

from app.measurement_panel import MeasurementPanel, PriorEvidenceDialog
from spine_reader.load import load_series
from spine_reader.measurements import MeasurementStore


def check_zero(app, root: Path, with_positive: bool):
    previous = _make_exam(root, "20250107", with_coronal=False)
    current = _make_exam(root, "20260218", with_coronal=False)
    before = load_series(previous["sagittal"]["series_dir"])
    after = load_series(current["sagittal"]["series_dir"])
    store = MeasurementStore(root / "records", legacy_root=None)
    saved = None
    if with_positive:
        mask = np.zeros(before.array.shape, dtype=bool)
        mask[1:3, 10:13, 12:14] = True
        saved = store.save(before, mask, "L4/5", "Earlier examiner", current_k=2)

    panel = MeasurementPanel(store=store, rater="Final examiner")
    patient = {"exams": [previous, current]}
    panel.set_context(after, current, patient)
    assert "未测量" in panel.info.text()
    assert panel.level.currentData() == ""
    panel.set_slice(3)
    panel.show()

    facts = {}
    expires = monotonic() + 12

    def drive():
        modal = QApplication.activeModalWidget()
        if isinstance(modal, QMessageBox):
            facts["error"] = modal.text()
            modal.reject()
            return
        if monotonic() > expires:
            facts["error"] = "未等到既往核对窗口"
            if modal:
                modal.reject()
            return
        if not isinstance(modal, PriorEvidenceDialog) or modal._worker:
            QTimer.singleShot(20, drive)
            return
        if modal.volume is None:
            if modal.open_source.isEnabled():
                facts["hint"] = modal.source.currentText()
                facts["open_hint"] = modal.action_hint.text()
                modal.open_source.click()
            else:
                facts["error"] = modal.note.text()
                modal.reject()
                return
            QTimer.singleShot(20, drive)
            return
        confirm = modal.buttons.button(QDialogButtonBox.Ok)
        facts["initially_blocked"] = not confirm.isEnabled()
        if with_positive:
            facts["suggested_level"] = modal.level
            facts["missing_checks"] = modal.action_hint.text()
            prior_layer = modal.canvas.current_slice()
            modal.canvas.goto_slice(0)
            facts["off_target_slice"] = modal.action_hint.text()
            modal.canvas.goto_slice(prior_layer)
        else:
            facts["missing_level"] = modal.action_hint.text()
            modal.level_picker.setCurrentIndex(modal.level_picker.findData("L4/5"))
        chosen = modal.records.currentData()
        facts["earlier_revision"] = chosen.record["revision_id"] if chosen else None
        for box in (modal.same_level, modal.same_patient, modal.is_final, modal.resorption):
            box.setChecked(True)
        if not with_positive:
            modal.canvas.goto_slice(4)
            facts["new_slice_needs_confirmation"] = (not confirm.isEnabled()
                                                    and "早期证据切片" in modal.action_hint.text())
            modal.same_level.setChecked(True)
        facts["sop"] = modal.volume.slices[modal.canvas.current_slice()].sop_uid
        if not confirm.isEnabled():
            facts["error"] = "核对依据后仍无法保存"
            modal.reject()
            return
        facts["can_save"] = modal.action_hint.text()
        # Keep the driver active in case the subsequent save shows an error.
        QTimer.singleShot(20, check_save_message)
        confirm.click()

    def check_save_message():
        dialog = QApplication.activeModalWidget()
        if isinstance(dialog, QMessageBox):
            facts["error"] = dialog.text()
            dialog.reject()

    QTimer.singleShot(0, drive)
    panel.zero_button.click()
    app.processEvents()
    assert "error" not in facts, facts
    assert facts["initially_blocked"]
    assert "打开早期影像" in facts["open_hint"]
    assert "可以保存 0 mm³" in facts["can_save"]
    assert facts["earlier_revision"] == (saved.record["revision_id"] if saved else None)
    if with_positive:
        assert "既往 L4/5" in facts["hint"]
        assert facts["suggested_level"] == "L4/5"
        assert all(text in facts["missing_checks"] for text in
                   ("同一患者", "早期证据切片", "研究末访", "完全重吸收"))
        assert "没有该节段的勾画" in facts["off_target_slice"]
    else:
        assert facts["new_slice_needs_confirmation"]
        assert "请选择曾有突出的节段" in facts["missing_level"]
    result = store.open(after)
    assert result.record["kind"] == "zero" and result.record["volume_mm3"] == 0
    assert result.record["rater"] == "Final examiner"
    assert not result.mask.any()
    assert result.record["current_sop_uid"] == after.slices[3].sop_uid
    evidence = result.record["zero_evidence"]
    assert evidence["earlier_sop_uid"] == facts["sop"]
    assert evidence["earlier_study_uid"] == before.meta["study_uid"]
    assert evidence["earlier_series_uid"] == before.meta["series_uid"]
    assert evidence["earlier_level"] == "L4/5"
    panel.set_context(None, None, None)
    panel.set_context(after, current, patient)
    assert "已确认完全重吸收" in panel.info.text()
    panel.close()
    panel.deleteLater()
    app.processEvents()


def main():
    app = QApplication([])
    with TemporaryDirectory(prefix="dicomreader-zero-") as temp:
        root = Path(temp)
        check_zero(app, root / "positive", with_positive=True)
        check_zero(app, root / "manual", with_positive=False)
    print("Final-visit GUI passed: verified historical evidence and direct review of earlier images.")


if __name__ == "__main__":
    main()
