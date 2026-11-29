# -*- coding: utf-8 -*-
"""Build the Excel measurement log from the saved revisions in one directory."""
from __future__ import annotations

from contextlib import contextmanager
from datetime import date, datetime, time
import hashlib
import json
import os
from pathlib import Path
import re
from tempfile import TemporaryDirectory
from xml.etree import ElementTree
from zipfile import BadZipFile, ZipFile


SUMMARY_FILENAME = "测量记录总表.xlsx"
_WORKBOOK_ID = "DicomReader.MeasurementSummary"
_IDENTIFIER_TAG = "{http://purl.org/dc/elements/1.1/}identifier"
_SERIES_HASH = re.compile(r"[0-9a-f]{32}")
_REVISION_ID_PATTERN = r"[0-9]{8}T[0-9]{12}-[0-9a-f]{8}"
_REVISION_ID = re.compile(_REVISION_ID_PATTERN)
_NAMED_REVISION = re.compile(rf"--([0-9a-f]{{16}})--({_REVISION_ID_PATTERN})$")
_STATUS = {"measured": "已测量", "pending": "待核对", "confirmed_zero": "确认完全重吸收"}
_COLUMNS = (
    ("测量时间", 22), ("患者姓名", 21), ("患者编号", 21), ("突出节段", 13),
    ("检查时间", 22), ("总体积 (mm³)", 19), ("勾画层数", 13), ("逐层面积合计 (mm²)", 24),
    ("层中心距 (mm)", 19), ("测量者", 17), ("记录状态", 24), ("记录文件夹", 23),
)
_DATE = "yyyy-mm-dd"
_DATETIME = _DATE + " hh:mm:ss"


@contextmanager
def measurement_root_lock(root: Path):
    # Serialize record changes and workbook publication across reader processes.
    with (root / ".measurement-summary.lock").open("a+b") as stream:
        if os.name == "nt":
            import msvcrt

            stream.seek(0)
            msvcrt.locking(stream.fileno(), msvcrt.LK_LOCK, 1)
            try:
                yield
            finally:
                msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl

            fcntl.flock(stream, fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(stream, fcntl.LOCK_UN)


def _manifests(root: Path):
    for folder in root.iterdir():
        if folder.name.startswith(".") or not folder.is_dir():
            continue
        named = _NAMED_REVISION.search(folder.name)
        if named:
            series_hash, revision_id = named.groups()
            yield folder / "measurement.json", series_hash, revision_id
        elif _SERIES_HASH.fullmatch(folder.name):
            for revision in folder.iterdir():
                if _REVISION_ID.fullmatch(revision.name) and revision.is_dir():
                    yield revision / "measurement.json", folder.name, revision.name


def measurement_records(root: Path):
    """Yield the manifests whose identifiers match a native record directory."""
    for path, series_hash, revision_id in _manifests(root):
        try:
            record = json.loads(path.read_text(encoding="utf-8-sig"))
        except (FileNotFoundError, UnicodeError, json.JSONDecodeError):
            continue
        if not isinstance(record, dict) or record.get("schema_version") != 1:
            continue
        source = record.get("source")
        if not isinstance(source, dict):
            continue
        study_uid, series_uid = source.get("study_uid"), source.get("series_uid")
        if not all(isinstance(value, str) and value for value in (study_uid, series_uid, record.get("level"))):
            continue
        expected_hash = hashlib.sha256(f"{study_uid}\n{series_uid}".encode("utf-8")).hexdigest()
        status = record.get("status")
        if (record.get("revision_id") != revision_id or not expected_hash.startswith(series_hash)
                or not isinstance(status, str) or status not in _STATUS):
            continue
        yield path, record


def measurement_key(record: dict) -> tuple[str, str]:
    return record["source"]["study_uid"], record["level"]


def first_revision_id(record: dict) -> str:
    current = record["revision_id"]
    first = record.get("first_revision_id")
    return first if isinstance(first, str) and _REVISION_ID.fullmatch(first) and first <= current else current


def _records(root: Path):
    records = sorted(measurement_records(root),
                     key=lambda item: (item[1]["revision_id"], item[0].parent.parent == root))
    latest = {}
    first = {}
    for path, record in records:
        key = measurement_key(record)
        latest[key] = (path, record)
        initial = first_revision_id(record)
        first[key] = min(first.get(key, initial), initial)
    return [latest[key] for key in sorted(latest, key=first.__getitem__)]


def _study_time(source: dict):
    try:
        day = date.fromisoformat(source.get("study_date") or "")
    except (TypeError, ValueError):
        return None
    clock = re.fullmatch(r"([0-9]{2}(?:[0-9]{2}){0,2})(?:\.[0-9]+)?", str(source.get("study_time") or ""))
    if clock:
        digits = clock[1].ljust(6, "0")
        try:
            return datetime.combine(day, time(int(digits[:2]), int(digits[2:4]), int(digits[4:6])))
        except ValueError:
            pass
    return day


def _saved_time(record: dict):
    try:
        return datetime.fromisoformat(record.get("saved_at") or "").replace(tzinfo=None)
    except (TypeError, ValueError):
        return None


def _write_workbook(staged: Path, records) -> None:
    try:
        from openpyxl import Workbook
        from openpyxl.cell.cell import ILLEGAL_CHARACTERS_RE
        from openpyxl.styles import Alignment, Font, PatternFill
        from openpyxl.utils import get_column_letter
    except ImportError as exc:
        raise RuntimeError("缺少 Excel 总表所需的 openpyxl，请安装阅片器的 requirements.txt。") from exc

    book = Workbook()
    book.properties.title = "测量记录总表"
    book.properties.identifier = _WORKBOOK_ID
    sheet = book.active
    sheet.title = "测量记录"
    sheet.freeze_panes = "A2"
    sheet.sheet_view.showGridLines = False
    sheet.sheet_properties.tabColor = "203B56"
    sheet.row_dimensions[1].height = 23
    for col, (label, width) in enumerate(_COLUMNS, 1):
        cell = sheet.cell(1, col, label)
        cell.fill = PatternFill(fill_type="solid", fgColor="203B56")
        cell.font = Font(bold=True, color="FFFFFF")
        cell.alignment = Alignment(vertical="center", horizontal="center")
        sheet.column_dimensions[get_column_letter(col)].width = width

    band = PatternFill(fill_type="solid", fgColor="F1F5FA")
    for row, (path, record) in enumerate(records, 2):
        source = record["source"]
        values = (
            _saved_time(record), source.get("patient_name"), source.get("patient_id"), record["level"],
            _study_time(source), record.get("volume_mm3"), record.get("n_slices"),
            record.get("sum_area_mm2"), record.get("t_plus_g_mm"), record.get("rater"),
            _STATUS[record["status"]], "打开记录文件夹",
        )
        for col, value in enumerate(values, 1):
            cell = sheet.cell(row, col)
            if isinstance(value, str):
                cell.value = ILLEGAL_CHARACTERS_RE.sub("", value)
                cell.data_type = "s"
            else:
                cell.value = value
            if isinstance(value, datetime):
                cell.number_format = _DATETIME
            elif isinstance(value, date):
                cell.number_format = _DATE
            if row % 2 == 0:
                cell.fill = band
        for col in (6, 8, 9):
            sheet.cell(row, col).number_format = "#,##0.00"
        link = sheet.cell(row, len(values))
        link.hyperlink = path.parent.resolve().as_uri()
        link.font = Font(color="226299", underline="single")

    sheet.auto_filter.ref = sheet.dimensions
    book.save(staged)


def _verify_destination(destination: Path) -> None:
    try:
        with ZipFile(destination) as workbook:
            properties = ElementTree.fromstring(workbook.read("docProps/core.xml"))
    except FileNotFoundError:
        return
    except (BadZipFile, KeyError, ElementTree.ParseError):
        properties = None
    if properties is None or properties.findtext(_IDENTIFIER_TAG) != _WORKBOOK_ID:
        raise FileExistsError(f"目录中已有同名文件「{SUMMARY_FILENAME}」。请先移走该文件。")


def refresh_measurement_summary(root: str | Path) -> Path:
    """Atomically replace the workbook with the latest revision for each exam and level."""
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    destination = root / SUMMARY_FILENAME
    with measurement_root_lock(root), TemporaryDirectory(prefix=".summary-", dir=root) as temporary:
        staged = Path(temporary) / SUMMARY_FILENAME
        _write_workbook(staged, _records(root))
        try:
            _verify_destination(destination)
            staged.replace(destination)
        except PermissionError as exc:
            raise PermissionError("Excel 总表无法更新。请关闭已打开的总表，或确认目录可以写入。") from exc
    return destination
