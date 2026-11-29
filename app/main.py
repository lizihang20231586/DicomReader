# -*- coding: utf-8 -*-
"""GUI 入口。"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def main():
    from PySide6.QtCore import Qt
    from PySide6.QtWidgets import QApplication

    QApplication.setHighDpiScaleFactorRoundingPolicy(
        Qt.HighDpiScaleFactorRoundingPolicy.PassThrough)
    app = QApplication(sys.argv)
    # 运行日志：无法创建时返回 None，程序照常运行。
    from app.logging_setup import setup_logging
    setup_logging()
    from app.theme import apply_theme
    apply_theme(app)

    from PySide6.QtGui import QIcon
    icon_path = Path(__file__).resolve().parent.parent / "阅片器.ico"
    if icon_path.is_file():
        app.setWindowIcon(QIcon(str(icon_path)))

    from app.main_window import MainWindow
    from app.measurement_panel import prompt_measurement_rater

    window = MainWindow(measurement_rater=prompt_measurement_rater())
    window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
