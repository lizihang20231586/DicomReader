# -*- coding: utf-8 -*-
"""Regression scenarios for completed geometric-measurement undo and redo."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from spine_reader.measure_history import MeasurementHistory


def measurement(kind="line", k=2, offset=0):
    points = [(1 + offset, 2), (4 + offset, 6)]
    if kind in ("angle", "polyline"):
        points.append((7 + offset, 1))
    return {"kind": kind, "points": points, "slice_index": k, "sop_uid": f"1.2.3.{k}"}


class MeasurementHistoryTest(unittest.TestCase):
    def test_draw_delete_and_clear_are_reversible_complete_actions(self):
        history = MeasurementHistory()
        line = measurement()
        angle = measurement("angle")
        polyline = measurement("polyline")
        history.record(2, [], [line])
        history.record(2, [line], [line, angle])
        history.record(2, [line, angle], [line, angle, polyline])
        # Delete the selected middle measurement, keeping the others in order.
        history.record(2, [line, angle, polyline], [line, polyline])
        # Clearing several measurements is one reversible operation.
        history.record(2, [line, polyline], [])
        self.assertEqual(history.undo(2), [line, polyline])
        self.assertEqual(history.undo(2), [line, angle, polyline])
        self.assertEqual(history.redo(2), [line, polyline])
        self.assertEqual(history.redo(2), [])
        self.assertFalse(history.can_redo(2))
        self.assertIsNone(history.redo(2))

    def test_undo_drawing_returns_previous_records_without_deleting_selected_item(self):
        history = MeasurementHistory()
        line = measurement()
        angle = measurement("angle")
        history.record(2, [], [line])
        history.record(2, [line], [line, angle])
        self.assertEqual(history.undo(2), [line])
        self.assertEqual(history.undo(2), [])
        self.assertIsNone(history.undo(2))
        self.assertEqual(history.redo(2), [line])
        self.assertEqual(history.redo(2), [line, angle])

    def test_slice_branches_are_independent(self):
        history = MeasurementHistory()
        first = measurement(k=2)
        other = measurement(k=5)
        new = measurement("angle", k=2)
        history.record(2, [], [first])
        history.record(5, [], [other])
        self.assertEqual(history.undo(2), [])
        self.assertEqual(history.undo(5), [])
        history.record(2, [], [new])
        self.assertFalse(history.can_redo(2))
        self.assertTrue(history.can_redo(5))
        self.assertEqual(history.redo(5), [other])
        self.assertEqual(history.undo(2), [])
        self.assertFalse(history.can_undo(2))
        self.assertTrue(history.can_undo(5))
        self.assertFalse(history.can_undo(99))
        self.assertIsNone(history.undo(99))

    def test_no_op_keeps_redo_and_does_not_consume_an_action(self):
        history = MeasurementHistory(limit=1)
        item = measurement()
        self.assertFalse(history.record(2, [], []))
        self.assertFalse(history.can_undo(2))
        history.record(2, [], [item])
        self.assertEqual(history.undo(2), [])
        self.assertFalse(history.record(2, [], []))
        self.assertTrue(history.can_redo(2))
        self.assertEqual(history.redo(2), [item])
        self.assertFalse(history.record(2, [item], [item]))
        self.assertEqual(history.undo(2), [])

    def test_snapshots_cannot_be_mutated_through_input_or_returned_records(self):
        history = MeasurementHistory()
        original = measurement()
        expected = measurement()
        source = [original]
        history.record(2, [], source)
        source.append(measurement("angle"))
        original["points"][0] = (999, 999)
        original["kind"] = "polyline"
        self.assertEqual(history.undo(2), [])
        result = history.redo(2)
        self.assertEqual(result, [expected])
        result[0]["points"].append((100, 100))
        result[0]["sop_uid"] = "wrong-source"
        result.clear()
        self.assertEqual(history.undo(2), [])
        self.assertEqual(history.redo(2), [expected])

    def test_bounded_history_and_volume_reset(self):
        history = MeasurementHistory(limit=2)
        a, b, c = (measurement(offset=n) for n in range(3))
        other = measurement(k=5)
        history.record(2, [], [a])
        history.record(2, [a], [a, b])
        history.record(2, [a, b], [a, b, c])
        history.record(5, [], [other])
        self.assertEqual(history.undo(2), [a, b])
        self.assertEqual(history.undo(2), [a])
        self.assertIsNone(history.undo(2))
        history.clear()
        for k in (2, 5):
            self.assertFalse(history.can_undo(k))
            self.assertFalse(history.can_redo(k))
            self.assertIsNone(history.undo(k))
            self.assertIsNone(history.redo(k))
        separate_canvas = MeasurementHistory()
        history.record(2, [], [a])
        self.assertFalse(separate_canvas.can_undo(2))
        self.assertTrue(history.can_undo(2))

    def test_mixed_slice_record_rejected_without_damaging_history(self):
        history = MeasurementHistory()
        item = measurement(k=2)
        history.record(2, [], [item])
        history.undo(2)
        with self.assertRaisesRegex(ValueError, "当前切片"):
            history.record(2, [], [measurement(k=5)])
        self.assertTrue(history.can_redo(2))
        self.assertEqual(history.redo(2), [item])
        with self.assertRaises(ValueError):
            MeasurementHistory(limit=0)
        with self.assertRaises(ValueError):
            history.record(-1, [], [])


if __name__ == "__main__":
    unittest.main(verbosity=2)
