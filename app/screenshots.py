"""Capture the exact review widgets with checked PNG saving."""
from pathlib import Path

from app.privacy import NOTICE


def capture_screenshot(window, path, *, target="active", anonymized=None):
    if target == "window":
        widget = window
    elif target == "review":
        widget = window.review
    elif target == "active":
        widget = window.canvas
    elif target in window._canvases:
        widget = window._canvases[target]
    else:
        raise ValueError("截图范围无效")
    if target != "window" and target != "review" and not widget._has_pixels():
        raise ValueError("当前截图窗格没有影像")
    previous = window._anonymized
    hidden = previous if anonymized is None else bool(anonymized)
    previous_status = window.statusBar().currentMessage()
    path = Path(path)
    try:
        if hidden != previous:
            window._set_anonymized(hidden, notify=False)
        pixmap = widget.grab()
        if pixmap.isNull():
            raise RuntimeError("未能取得截图")
        path.parent.mkdir(parents=True, exist_ok=True)
        if not pixmap.save(str(path), "PNG"):
            raise OSError("PNG 保存失败，请检查文件夹和写入权限")
    finally:
        if hidden != previous:
            window._set_anonymized(previous, notify=False)
        window.statusBar().showMessage(previous_status)
    return {"screenshot_path": str(path), "anonymized": hidden, "privacy_notice": NOTICE}
