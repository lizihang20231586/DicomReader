# -*- coding: utf-8 -*-
"""运行日志：滚动文件、未捕获异常和 Qt 消息。

日志会长期留在本机，所以将绝对 Windows 路径、检查文件夹名中的姓名和明确的患者身份字段
替换为占位符。调用处也只记录数量、角色和状态。
"""
from __future__ import annotations

import logging
import os
import re
import sys
import traceback
from logging.handlers import RotatingFileHandler
from pathlib import Path

LOGGER_NAME = "dicom-reader"
LOG_FILE = "dicom-reader.log"
MAX_BYTES = 2_000_000
BACKUP_COUNT = 5
PATH_PLACEHOLDER = "<数据路径>"
# 「编号_姓名_日期」或「姓名_日期」形式的检查文件夹名：姓名换成占位符，编号和日期保留。
_EXAM_FOLDER = re.compile(
    r"(?<!\w)([A-Za-z]\d{4}_)[\u4e00-\u9fffA-Za-z][^\\/\r\n，。；]*?_(\d{8})(?!\w)"
    r"|(?<!\w)()[\u4e00-\u9fff](?:[\u4e00-\u9fff·]|[ \t](?=[\u4e00-\u9fff]))*_(\d{8})(?!\w)"
)
_ABSOLUTE_WINDOWS_PATH = re.compile(
    r"(?<!\w)(?:[A-Za-z]:[\\/]+|\\{2,}(?=[^\\/\r\n]))"
)
_IDENTITY_FIELD = re.compile(
    r"(?P<label>(?<!\w)['\"]?(?:PatientName|patient_name|PatientID|patient_id|"
    r"PatientBirthDate|patient_birth_date|患者姓名|患者编号|患者ID|姓名)['\"]?"
    r"\s*[:=：]\s*)(?:'[^'\r\n]*'|\"[^\"\r\n]*\"|[^,，;；}\]\r\n]+)",
    re.IGNORECASE,
)
_private_root_cache: list[str] | None = None
_message_handler = None


def log_directory() -> Path:
    """与患者分组同在本机应用数据目录下，不放进影像或测量目录。"""
    local = os.environ.get("LOCALAPPDATA") or Path.home() / ".local" / "share"
    return Path(local) / "DicomReader" / "logs"


def _private_roots() -> list[str]:
    """可能含患者身份的目录：影像、测量、导出目录及其共同的上一级，长的排在前面。"""
    global _private_root_cache
    if _private_root_cache is None:
        from spine_reader import config

        roots = []
        candidates = [getattr(config, name, None) for name in
                      ("DATA_ROOT", "MEASUREMENT_ROOT", "LEGACY_MEASUREMENT_ROOT", "EXPORT_ROOT")]
        active, history = config.measurement_locations()
        candidates.extend((active, *history))
        for root in candidates:
            if root is None:
                continue
            root = Path(root)
            for candidate in (root.parent, root):
                text = os.path.normcase(str(candidate))
                # 排除盘符根目录和过短的路径，避免把整段文字都当成路径。
                if len(text) > 6 and text not in roots:
                    roots.append(text)
        _private_root_cache = sorted(set(roots), key=len, reverse=True)
    return _private_root_cache


def _path_end(text: str, start: int, *, scan_start: int) -> int:
    """Consume spaces inside paths. An unquoted path may consume the diagnostic tail."""
    newline = text.find("\n", start)
    line_end = len(text) if newline < 0 else newline
    preceding = text[start - 1] if start else ""
    if preceding in ("'", '"'):
        # A Windows filename can itself contain an apostrophe. Keep the whole
        # quoted region private even if an exception did not escape it.
        quote_end = text.rfind(preceding, start, line_end)
        if quote_end >= start:
            return quote_end
    end = re.search(r'["\r\n:：，。；]', text[scan_start:line_end])
    return scan_start + end.start() if end else line_end


def scrub(text: str) -> str:
    """去掉文本里的患者身份：数据目录下的路径和检查文件夹名里的姓名。"""
    text = str(text)
    for root in _private_roots():
        # 根目录本身可能含空格，先整体替换，再吞掉后面延伸出来的子路径。
        while True:
            start = os.path.normcase(text).find(root)
            if start < 0:
                break
            end = _path_end(text, start, scan_start=start + len(root))
            text = f"{text[:start]}{PATH_PLACEHOLDER}{text[end:]}"
    # Users can browse a new data directory without changing config.json.
    # These paths and JSON/Python-escaped Windows paths need the same protection.
    match = _ABSOLUTE_WINDOWS_PATH.search(text)
    while match is not None:
        end = _path_end(text, match.start(), scan_start=match.end())
        text = text[:match.start()] + PATH_PLACEHOLDER + text[end:]
        match = _ABSOLUTE_WINDOWS_PATH.search(text, match.start() + len(PATH_PLACEHOLDER))
    text = _EXAM_FOLDER.sub(
        lambda match: f"{match[1] or match[3]}<患者>_{match[2] or match[4]}", text)
    return _IDENTITY_FIELD.sub(lambda match: match["label"] + "<患者信息>", text)


class PrivacyFormatter(logging.Formatter):
    """Also scrub exceptions and stack_info, which logging appends after filtering."""

    def format(self, record: logging.LogRecord) -> str:
        return scrub(super().format(record))


class IdentityScrubber(logging.Filter):
    """写入文件前替换掉记录里的患者身份。"""

    def filter(self, record: logging.LogRecord) -> bool:
        try:
            message = record.getMessage()
        except Exception:  # noqa: BLE001 - malformed logging arguments can contain identity
            record.msg, record.args = "日志消息格式无效", ()
            return True
        cleaned = scrub(message)
        if cleaned != message:
            record.msg, record.args = cleaned, ()
        return True


def _qt_message_handler(mode, _context, message):
    from PySide6.QtCore import QtMsgType

    logger = logging.getLogger(f"{LOGGER_NAME}.qt")
    level = {
        QtMsgType.QtDebugMsg: logging.DEBUG,
        QtMsgType.QtInfoMsg: logging.INFO,
        QtMsgType.QtWarningMsg: logging.WARNING,
        QtMsgType.QtCriticalMsg: logging.ERROR,
    }.get(mode, logging.ERROR)
    logger.log(level, "%s", message)


def setup_logging(level: int = logging.INFO) -> Path | None:
    """初始化日志。返回日志文件夹；无法创建时返回 None，程序照常运行。"""
    logger = logging.getLogger(LOGGER_NAME)
    if logger.handlers:
        return log_directory()
    directory = log_directory()
    try:
        directory.mkdir(parents=True, exist_ok=True)
        handler = RotatingFileHandler(
            directory / LOG_FILE, maxBytes=MAX_BYTES, backupCount=BACKUP_COUNT, encoding="utf-8")
    except OSError:
        return None
    handler.setFormatter(PrivacyFormatter("%(asctime)s %(levelname)-7s %(name)s: %(message)s"))
    handler.addFilter(IdentityScrubber())
    logger.addHandler(handler)
    logger.setLevel(level)
    logger.propagate = False

    previous_hook = sys.excepthook

    def excepthook(exc_type, exc_value, tb):
        # 将堆栈作为消息记录，格式化写入时一并脱敏。
        if issubclass(exc_type, KeyboardInterrupt):
            previous_hook(exc_type, exc_value, tb)
            return
        detail = "".join(traceback.format_exception(exc_type, exc_value, tb)).strip()
        logging.getLogger(f"{LOGGER_NAME}.app").error("未捕获的异常\n%s", detail)

    sys.excepthook = excepthook
    global _message_handler
    from PySide6.QtCore import qInstallMessageHandler
    _message_handler = qInstallMessageHandler(_qt_message_handler)
    logging.getLogger(f"{LOGGER_NAME}.app").info("日志已启用：%s", directory)
    return directory


def open_log_folder(widget) -> bool:
    """在系统文件管理器里打开日志文件夹；打不开时弹出路径供手动复制。"""
    from PySide6.QtCore import Qt
    from PySide6.QtGui import QDesktopServices, QUrl
    from PySide6.QtWidgets import QMessageBox

    directory = log_directory()
    try:
        directory.mkdir(parents=True, exist_ok=True)
        if QDesktopServices.openUrl(QUrl.fromLocalFile(str(directory.resolve()))):
            return True
    except OSError:
        pass
    box = QMessageBox(QMessageBox.Information, "日志文件夹",
                      f"没能自动打开。请手动打开这个文件夹：\n{directory}", QMessageBox.Ok, widget)
    box.setTextInteractionFlags(Qt.TextSelectableByMouse)
    box.exec()
    return False
