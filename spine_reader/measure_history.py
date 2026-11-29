# -*- coding: utf-8 -*-
"""Undo/redo snapshots for completed geometric measurements, isolated by slice.

The viewer supplies only the records on the edited slice before and after an
action. Undo/redo returns independent mutable copies for replacing those records.
One history belongs to one canvas/source. Call clear() when changing its volume.
Draft vertices, ROI editing, and segmentation masks use their own histories.
"""
from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from operator import index


@dataclass(frozen=True)
class _Measurement:
    kind: str
    points: tuple[tuple[float, float], ...]
    slice_index: int
    sop_uid: str

    def to_record(self) -> dict:
        return {
            "kind": self.kind, "points": list(self.points),
            "slice_index": self.slice_index, "sop_uid": self.sop_uid,
        }


def _slice_index(value) -> int:
    number = index(value)
    if number < 0:
        raise ValueError("测量历史的切片序号不能为负数")
    return number


def _snapshot(slice_index: int, records: Iterable[Mapping]) -> tuple[_Measurement, ...]:
    measurements = []
    for record in records:
        if _slice_index(record["slice_index"]) != slice_index:
            raise ValueError("一次测量操作只能包含当前切片的记录")
        measurements.append(_Measurement(
            kind=str(record["kind"]),
            points=tuple((float(i), float(j)) for i, j in record["points"]),
            slice_index=slice_index, sop_uid=str(record.get("sop_uid") or ""),
        ))
    return tuple(measurements)


@dataclass(frozen=True)
class _Change:
    before: tuple[_Measurement, ...]
    after: tuple[_Measurement, ...]


class MeasurementHistory:
    """At most limit complete actions per slice, with independent redo branches."""

    def __init__(self, limit: int = 100):
        self._limit = index(limit)
        if self._limit < 1:
            raise ValueError("测量历史至少保留一次操作")
        self._undo: dict[int, list[_Change]] = {}
        self._redo: dict[int, list[_Change]] = {}

    def record(self, slice_index: int, before_records: Iterable[Mapping],
               after_records: Iterable[Mapping]) -> bool:
        """Remember one draw, delete, or clear. Exact no-ops retain existing redo."""
        k = _slice_index(slice_index)
        change = _Change(_snapshot(k, before_records), _snapshot(k, after_records))
        if change.before == change.after:
            return False
        actions = self._undo.setdefault(k, [])
        actions.append(change)
        del actions[:-self._limit]
        self._redo.pop(k, None)
        return True

    def can_undo(self, slice_index: int) -> bool:
        return bool(self._undo.get(_slice_index(slice_index)))

    def can_redo(self, slice_index: int) -> bool:
        return bool(self._redo.get(_slice_index(slice_index)))

    def undo(self, slice_index: int) -> list[dict] | None:
        """Return the previous slice records, or None when that slice has no undo."""
        k = _slice_index(slice_index)
        actions = self._undo.get(k)
        if not actions:
            return None
        change = actions.pop()
        self._redo.setdefault(k, []).append(change)
        return [measurement.to_record() for measurement in change.before]

    def redo(self, slice_index: int) -> list[dict] | None:
        """Return the next slice records, or None when that slice has no redo."""
        k = _slice_index(slice_index)
        actions = self._redo.get(k)
        if not actions:
            return None
        change = actions.pop()
        self._undo.setdefault(k, []).append(change)
        return [measurement.to_record() for measurement in change.after]

    def clear(self) -> None:
        """Discard every slice's history when the canvas switches source volumes."""
        self._undo.clear()
        self._redo.clear()
