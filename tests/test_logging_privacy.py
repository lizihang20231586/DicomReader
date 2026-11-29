# -*- coding: utf-8 -*-
"""Run-log privacy regression checks using synthetic names and temporary files."""
from __future__ import annotations

import json
import logging
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from PySide6.QtCore import qInstallMessageHandler, qWarning

from app import logging_setup
from spine_reader import config


class LoggingPrivacyTest(unittest.TestCase):
    def setUp(self):
        self.temporary = self.enterContext(TemporaryDirectory(prefix="dicomreader-log-test-"))
        self.root = Path(self.temporary)
        self.private = self.root / "Synthetic Data Root"
        self.log_dir = self.root / "logs"
        self.logger = logging.getLogger(logging_setup.LOGGER_NAME)
        self.old_handlers = self.logger.handlers[:]
        self.old_level = self.logger.level
        self.old_propagate = self.logger.propagate
        self.logger.handlers = []
        self.old_hook = sys.excepthook
        self.old_qt_handler = qInstallMessageHandler(None)
        self.enterContext(patch.object(logging_setup, "log_directory", return_value=self.log_dir))
        self.enterContext(patch.object(logging_setup, "_private_root_cache", None))
        self.enterContext(patch.object(config, "DATA_ROOT", self.private / "dicoms"))
        self.enterContext(patch.object(config, "MEASUREMENT_ROOT", self.private / "measurements"))
        self.enterContext(patch.object(config, "LEGACY_MEASUREMENT_ROOT", self.private / "legacy"))
        self.enterContext(patch.object(config, "EXPORT_ROOT", self.private / "exports"))
        self.enterContext(patch.object(config, "measurement_locations", return_value=(
            self.private / "Selected Save Root",
            (self.private / "Earlier Save Root",),
        )))

    def tearDown(self):
        sys.excepthook = self.old_hook
        qInstallMessageHandler(self.old_qt_handler)
        for handler in self.logger.handlers:
            handler.close()
        self.logger.handlers = self.old_handlers
        self.logger.setLevel(self.old_level)
        self.logger.propagate = self.old_propagate

    def _text(self):
        for handler in self.logger.handlers:
            handler.flush()
        return (self.log_dir / logging_setup.LOG_FILE).read_text(encoding="utf-8")

    def test_paths_with_spaces_names_and_path_representations(self):
        path = self.private / "dicoms" / "R0001_合成 姓名_20250102" / "Series With Spaces" / "test scan.dcm"
        path_text = str(path)
        variants = (
            f"读取失败 {path}: 文件被截断",
            f"读取失败 '{path}': 文件被截断",
            f'读取失败 "{path}": 文件被截断',
            f"读取失败 {path_text.upper()}: 文件被截断",
            f"读取失败 {path_text.replace(chr(92), '/')}: 文件被截断",
            repr(path),
            json.dumps({"file": path_text}, ensure_ascii=False),
            json.dumps({"file": path_text}, ensure_ascii=True),
            r"读取失败 Z:\New Data Folder\R0002_Alice Synthetic_20250103\Scan With Space.dcm: 截断",
            r"读取失败 \\Synthetic Server\Data Share\合成 姓名\test scan.dcm: 截断",
            "跳过 R0003_合成 名字_20250104；合成样例 case_20240101 保留",
            "跳过 R0004_Alice Synthetic_20250104；合成样例 case_20240101 保留",
            "跳过 R0005_Alice_Synthetic_20250104；合成样例 case_20240101 保留",
        )
        for message in variants:
            with self.subTest(message=message):
                cleaned = logging_setup.scrub(message)
                for secret in ("合成 姓名", "合成 名字", "Alice Synthetic", "Alice_Synthetic", "Series With Spaces",
                               "Synthetic Server", "Data Share", "Scan With Space", r"\u5408\u6210"):
                    self.assertNotIn(secret, cleaned)
                self.assertNotIn(str(self.private), cleaned)
                self.assertTrue("<患者>" in cleaned or logging_setup.PATH_PLACEHOLDER in cleaned)
        self.assertEqual(
            logging_setup.scrub(f"读取失败 {path}: 文件被截断"),
            "读取失败 <数据路径>: 文件被截断",
        )
        self.assertIn("case_20240101", logging_setup.scrub(variants[-1]))

    def test_dynamic_external_paths_and_identity_fields(self):
        # Cache the initial configured roots before a runtime path change.
        logging_setup.scrub(str(self.private / "dicoms"))
        current = self.root / "New Save Directory" / "Synthetic Patient" / "measurement.json"
        with patch.object(config, "measurement_locations", return_value=(current.parent, ())):
            self.assertNotIn("Synthetic Patient", logging_setup.scrub(f"保存失败 {current}: 拒绝访问"))
        messages = (
            "PatientName='Synthetic Alice' PatientID='SYN-123'",
            "{'patient_name': '合成姓名', 'patient_id': 'SYN-123'}",
            'PatientBirthDate="19750101", 姓名=合成姓名',
        )
        for message in messages:
            cleaned = logging_setup.scrub(message)
            for secret in ("Synthetic Alice", "合成姓名", "SYN-123", "19750101"):
                self.assertNotIn(secret, cleaned)
        self.assertEqual(logging_setup.scrub("已加载矢状位：6 层，修复 0 层"),
                         "已加载矢状位：6 层，修复 0 层")

    def test_file_log_exception_hook_standard_exception_and_qt(self):
        self.assertEqual(logging_setup.setup_logging(), self.log_dir)
        self.assertEqual(logging_setup.setup_logging(), self.log_dir)
        self.assertEqual(len(self.logger.handlers), 1)
        log = logging.getLogger(logging_setup.LOGGER_NAME + ".app")
        private = self.private / "dicoms" / "R0001_合成 姓名_20250102" / "scan file.dcm"
        log.info("目录索引完成：2 位患者 / 2 次检查")
        log.info("匿名显示开启")
        log.error("读取失败 %s: 文件被截断", private)
        try:
            raise RuntimeError(f"打不开 '{private}'")
        except RuntimeError:
            log.exception("标准异常日志")
            sys.excepthook(*sys.exc_info())
        qWarning(f"Qt 无法读取 {private}: 截断")
        filename = str(self.private / "dicoms" / "合成 Source Name.py")
        code = compile(
            "import logging\nlogging.getLogger('dicom-reader.app').warning('stack sample', stack_info=True)",
            filename, "exec",
        )
        exec(code, {})
        # Bad %-formatting must not send the original sensitive args to stderr.
        with patch("sys.stderr") as stderr:
            log.error("格式错误 %d", str(private))
            stderr.write.assert_not_called()
        output = self._text()
        for expected in ("目录索引完成：2 位患者 / 2 次检查", "匿名显示开启",
                         "读取失败 <数据路径>: 文件被截断", "标准异常日志",
                         "未捕获的异常", "RuntimeError", "Qt 无法读取",
                         "Stack (most recent call last)", "日志消息格式无效"):
            self.assertIn(expected, output)
        for secret in (str(self.private), "合成 姓名", "合成 Source Name", "scan file.dcm"):
            self.assertNotIn(secret, output)

    def test_rotated_files_are_scrubbed(self):
        with patch.object(logging_setup, "MAX_BYTES", 400), patch.object(logging_setup, "BACKUP_COUNT", 2):
            logging_setup.setup_logging()
        log = logging.getLogger(logging_setup.LOGGER_NAME + ".app")
        for number in range(25):
            log.warning("读取 %02d 失败 '%s': 截断", number,
                        self.private / "dicoms" / "Synthetic Patient" / "scan file.dcm")
        self._text()
        files = list(self.log_dir.glob(logging_setup.LOG_FILE + "*"))
        self.assertGreater(len(files), 1)
        self.assertLessEqual(len(files), 3)
        for path in files:
            output = path.read_text(encoding="utf-8")
            self.assertIn(logging_setup.PATH_PLACEHOLDER, output)
            for secret in ("Synthetic Patient", "scan file.dcm", str(self.private)):
                self.assertNotIn(secret, output)

    def test_unavailable_log_directory_keeps_startup_working(self):
        self.log_dir.write_text("synthetic obstacle", encoding="utf-8")
        self.assertIsNone(logging_setup.setup_logging())
        self.assertFalse(self.logger.handlers)
        self.assertIs(sys.excepthook, self.old_hook)


if __name__ == "__main__":
    unittest.main()
