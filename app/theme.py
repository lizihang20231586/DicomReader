"""Modern clinical workstation theme with high-contrast, touch-friendly controls."""

from PySide6.QtCore import QEvent, QObject, Qt
from PySide6.QtGui import QColor, QFont, QPalette
from PySide6.QtWidgets import QPushButton, QToolButton


class _ButtonKeyboardFocus(QObject):
    def eventFilter(self, widget, event):
        if not isinstance(widget, (QPushButton, QToolButton)):
            return False
        if event.type() == QEvent.FocusIn:
            focused = event.reason() in (Qt.TabFocusReason, Qt.BacktabFocusReason, Qt.ShortcutFocusReason)
        elif event.type() in (QEvent.FocusOut, QEvent.MouseButtonPress):
            focused = False
        else:
            return False
        if focused != bool(widget.property("keyboardFocus")):
            widget.setProperty("keyboardFocus", focused)
            widget.style().unpolish(widget)
            widget.style().polish(widget)
            widget.update()
        return False


def apply_theme(app):
    app.setStyle("Fusion")
    font = QFont(app.font())
    font.setFamilies(["Microsoft YaHei UI", "Noto Sans SC", "Segoe UI"])
    font.setPointSize(10)
    font.setStyleStrategy(QFont.PreferAntialias)
    app.setFont(font)

    palette = QPalette()
    colors = {
        QPalette.Window: "#F3F6FA",
        QPalette.WindowText: "#172033",
        QPalette.Base: "#FFFFFF",
        QPalette.AlternateBase: "#F7FAFC",
        QPalette.Text: "#172033",
        QPalette.Button: "#FFFFFF",
        QPalette.ButtonText: "#24324A",
        QPalette.Light: "#FFFFFF",
        QPalette.Midlight: "#EAF0F6",
        QPalette.Mid: "#CBD6E2",
        QPalette.Dark: "#94A3B8",
        QPalette.Shadow: "#64748B",
        QPalette.PlaceholderText: "#94A3B8",
        QPalette.Highlight: "#D7EFED",
        QPalette.HighlightedText: "#0B5E60",
        QPalette.Link: "#0F7C7E",
        QPalette.ToolTipBase: "#172033",
        QPalette.ToolTipText: "#F8FAFC",
    }
    for role, color in colors.items():
        palette.setColor(role, QColor(color))
    for role in (QPalette.WindowText, QPalette.Text, QPalette.ButtonText):
        palette.setColor(QPalette.Disabled, role, QColor("#A5B0BF"))
    app.setPalette(palette)
    app.setStyleSheet(_STYLESHEET)
    if not hasattr(app, "_button_keyboard_focus"):
        app._button_keyboard_focus = _ButtonKeyboardFocus(app)
        app.installEventFilter(app._button_keyboard_focus)


_STYLESHEET = """
QMainWindow#readerWindow, QDialog {
    background: #F3F6FA;
    color: #172033;
    font-family: "Microsoft YaHei UI", "Noto Sans SC", "Segoe UI";
}
QScrollArea { background: transparent; border: 0; }

QToolBar#dataToolbar {
    background: #FFFFFF;
    border: 0;
    border-bottom: 1px solid #DCE4ED;
    padding: 8px 12px;
    spacing: 8px;
}
QToolBar#reviewToolbar {
    background: #F8FAFC;
    border: 0;
    border-bottom: 1px solid #DCE4ED;
    padding: 8px 12px;
    spacing: 7px;
}
QToolBar::separator {
    width: 1px;
    background: #D6E0EA;
    margin: 7px 5px;
}
QStatusBar {
    background: #FFFFFF;
    color: #526177;
    border-top: 1px solid #DCE4ED;
    padding: 4px 12px;
    font-size: 12px;
}
QStatusBar::item { border: 0; }

QWidget#patientPanel, QWidget#measurementPanel, QWidget#metadataPanel {
    background: #F7FAFC;
}
QWidget#patientPanel {
    border: 1px solid #DCE4ED;
    border-radius: 10px;
}
QFrame[card="true"] {
    background: #FFFFFF;
    border: 1px solid #DFE7EF;
    border-radius: 10px;
}
QFrame#geometryToolsPanel {
    background: #EDF6F7;
    border: 1px solid #BCD9DA;
    border-radius: 10px;
}
QLabel#geometryToolsTitle { color: #184455; font-size: 14px; font-weight: 700; }
QLabel#geometryToolsHint { color: #42596D; font-size: 12px; }
QToolButton[role="geometryTool"] {
    min-height: 44px;
    padding: 3px 5px;
    border: 2px solid #CFDEE5;
    font-size: 12px;
}
QToolButton[role="geometryTool"]:checked { background: #C6EAE6; border-color: #138789; }
QToolButton[role="geometryTool"][keyboardFocus="true"]:focus { border-color: #0B646B; }
QToolButton[role="geometryTool"]:disabled { background: #F5F8FA; border-color: #DCE6EC; color: #7C8B9B; }
QFrame#geometryToolsPanel QPushButton { padding: 2px 6px; min-height: 25px; font-size: 12px; }
QFrame#loginCard {
    background: #FFFFFF;
    border: 1px solid #D8E3ED;
    border-radius: 14px;
}
QFrame#loginDivider, QFrame[divider="true"] {
    background: #E4EBF2;
    max-height: 1px;
    min-height: 1px;
    border: 0;
}
QSplitter::handle { background: transparent; border-radius: 3px; }
QSplitter::handle:hover { background: #79C9C5; }
QSplitter::handle:pressed { background: #0F8587; }

QLabel#readerBrand {
    color: #13243A;
    font-size: 18px;
    font-weight: 700;
}
QLabel#brandPill {
    background: #E4F5F3;
    color: #0B6B6D;
    border: 1px solid #B8E1DD;
    border-radius: 11px;
    font-size: 11px;
    font-weight: 600;
    padding: 3px 10px;
}
QLabel#panelCountPill {
    background: #EAF0F6;
    color: #526177;
    border: 1px solid #D8E2EC;
    border-radius: 10px;
    font-size: 11px;
    font-weight: 600;
    padding: 2px 9px;
}
QLabel[tone="muted"], QLabel#loginHint { color: #68778C; }
QLabel[role="section"] {
    color: #53647A;
    font-size: 11px;
    font-weight: 700;
}
QLabel#panelHeader {
    color: #1B2B41;
    font-size: 13px;
    font-weight: 700;
}
QLabel#loginTitle {
    color: #14243A;
    font-size: 23px;
    font-weight: 700;
}
QLabel#loginBrandSub {
    color: #0F7C7E;
    font-size: 12px;
    font-weight: 600;
}
QLabel#loginShortcutHint {
    background: #F4F8FB;
    color: #5C6D82;
    border: 1px solid #DFE8F0;
    border-radius: 8px;
    font-size: 11px;
    padding: 8px 11px;
}
QDialog#measurementLogin { background: #EDF3F8; }
QDialog#measurementLogin QLineEdit {
    min-height: 40px;
    font-size: 14px;
    padding: 5px 12px;
    background: #FFFFFF;
    color: #172033;
    border: 1px solid #C9D6E3;
    border-radius: 8px;
}
QDialog#measurementLogin QLineEdit:focus { border: 2px solid #159193; }

QLabel#measurementInfo {
    background: #EAF7F5;
    color: #124F52;
    border: 1px solid #C3E5E1;
    border-left: 4px solid #159193;
    border-radius: 9px;
    padding: 12px;
}

QPushButton, QToolButton {
    background: #FFFFFF;
    color: #26364C;
    border: 1px solid #CAD6E2;
    border-radius: 7px;
    outline: 0;
    min-height: 30px;
    padding: 5px 12px;
    font-weight: 600;
}
QPushButton:hover, QToolButton:hover {
    background: #EAF7F6;
    color: #0B6567;
}
QPushButton[keyboardFocus="true"]:focus, QToolButton[keyboardFocus="true"]:focus {
    border: 2px solid #249C9D;
}
QPushButton[role="searchArrow"] { padding: 5px; }
QPushButton:pressed, QToolButton:pressed {
    background: #D5EFEC;
    border-color: #4BA9A6;
}
QPushButton:checked, QToolButton:checked {
    background: #D7F1EE;
    color: #075F61;
    border: 2px solid #159193;
    font-weight: 700;
}
QPushButton:checked:hover, QToolButton:checked:hover {
    background: #C6EAE6;
    border-color: #0D797B;
}

QPushButton[group="phase"] {
    background: #FFFFFF;
    color: #40516A;
    border: 1px solid #C7D4E1;
    border-radius: 7px;
    padding: 5px 13px;
}
QPushButton[group="phase"]:hover {
    background: #EAF2FF;
    color: #1D4F91;
    border-color: #86AEE0;
}
QPushButton[group="phase"]:checked {
    background: #167E80;
    color: #FFFFFF;
    border: 2px solid #0B6365;
    font-weight: 700;
}
QPushButton[group="phase"]:checked:hover { background: #116F71; }
QPushButton[group="phase"]:disabled {
    background: #F1F4F7;
    color: #A4AFBD;
    border: 1px solid #E0E6EC;
}

QPushButton[role="primary"] {
    background: qlineargradient(x1:0, y1:0, x2:0, y2:1, stop:0 #17999B, stop:1 #0F787A);
    color: #FFFFFF;
    border: 1px solid #0C6C6E;
    font-weight: 700;
}
QPushButton[role="primary"]:hover {
    background: qlineargradient(x1:0, y1:0, x2:0, y2:1, stop:0 #20AAAC, stop:1 #12888A);
    border-color: #085E60;
}
QPushButton[role="primary"]:pressed { background: #0A6264; }
QPushButton[role="primary"][keyboardFocus="true"]:focus { border: 2px solid #064D4F; }
QPushButton[role="accent"] {
    background: #EAF2FF;
    color: #17558F;
    border: 1px solid #A9C6E9;
    font-weight: 700;
}
QPushButton[role="accent"]:hover {
    background: #DCEBFF;
    border-color: #6D9FD5;
}
QPushButton[role="quiet"], QToolButton[role="quiet"] {
    background: transparent;
    color: #617188;
    border-color: transparent;
    padding: 5px 8px;
}
QPushButton[role="quiet"]:hover, QToolButton[role="quiet"]:hover {
    background: #E8EEF4;
    color: #26364C;
    border-color: #D6E0E9;
}
QPushButton[role="danger"] { color: #A44242; }
QPushButton[role="danger"]:hover {
    background: #FDF0F0;
    color: #922F2F;
    border-color: #DFA3A3;
}
QPushButton:disabled, QToolButton:disabled,
QPushButton[role="primary"]:disabled, QPushButton[role="quiet"]:disabled,
QPushButton[role="accent"]:disabled, QToolButton[role="quiet"]:disabled {
    background: #EDF1F5;
    color: #A3AEBC;
    border: 1px solid #DFE5EB;
}

QLineEdit, QComboBox, QAbstractSpinBox {
    background: #FFFFFF;
    color: #1D2B40;
    border: 1px solid #CBD7E3;
    border-radius: 7px;
    min-height: 30px;
    padding: 4px 9px;
    selection-background-color: #C9E8E5;
    selection-color: #0C5557;
}
QLineEdit:hover, QComboBox:hover, QAbstractSpinBox:hover { border-color: #91A8BC; }
QLineEdit:focus, QComboBox:focus, QAbstractSpinBox:focus { border: 2px solid #218F91; }
QLineEdit:disabled, QComboBox:disabled, QAbstractSpinBox:disabled {
    background: #F0F3F6;
    color: #9CA8B6;
    border-color: #E0E6EC;
}
QComboBox QAbstractItemView {
    background: #FFFFFF;
    color: #1D2B40;
    border: 1px solid #C6D3E0;
    border-radius: 6px;
    padding: 4px;
    selection-background-color: #D7EFED;
    selection-color: #0B5E60;
    outline: 0;
}
QCheckBox { color: #2B3B50; spacing: 7px; min-height: 24px; }

QTreeView, QTableView {
    background: #FFFFFF;
    alternate-background-color: #F7FAFC;
    color: #24344A;
    border: 1px solid #DCE5EE;
    border-radius: 7px;
    gridline-color: #EAF0F5;
    selection-background-color: #D7EFED;
    selection-color: #0B5E60;
    outline: 0;
}
QTreeWidget#patientTree::item, QTableWidget#metadataTable::item {
    padding: 6px 5px;
    border-bottom: 1px solid #F0F3F6;
}
QTreeWidget#patientTree::item:hover:!selected { background: #EDF6F5; }
QTreeWidget#patientTree::item:selected, QTableWidget#metadataTable::item:selected {
    background: #D7EFED;
    color: #0B5E60;
}
QHeaderView::section {
    background: #F0F4F8;
    color: #53647A;
    font-weight: 700;
    font-size: 11px;
    border: 0;
    border-right: 1px solid #DFE7EF;
    border-bottom: 1px solid #D4DFE9;
    padding: 7px 6px;
}
QTableCornerButton::section { background: #F0F4F8; border: 1px solid #DFE7EF; }

QTabWidget#mainSidebar { background: #F7FAFC; }
QTabWidget#mainSidebar::pane {
    background: #F7FAFC;
    border: 1px solid #DCE4ED;
    border-radius: 9px;
    border-top-left-radius: 0;
}
QTabBar::tab {
    background: #EAF0F5;
    color: #5D6E83;
    border: 1px solid #D6E0E9;
    border-bottom: 0;
    border-top-left-radius: 8px;
    border-top-right-radius: 8px;
    padding: 9px 14px;
    margin-right: 3px;
    font-weight: 600;
}
QTabBar::tab:selected {
    background: #FFFFFF;
    color: #0B6B6D;
    font-weight: 700;
    border-top: 3px solid #159193;
}
QTabBar::tab:hover:!selected { color: #203149; background: #F4F8FB; }
QTabBar::tab:disabled { background: #EDF1F5; color: #A3AEBC; }

QScrollBar:vertical {
    background: #F1F5F8;
    width: 10px;
    margin: 2px;
    border-radius: 5px;
}
QScrollBar::handle:vertical {
    background: #B7C5D2;
    min-height: 32px;
    border-radius: 5px;
}
QScrollBar::handle:vertical:hover { background: #7FA5AD; }
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical,
QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical {
    height: 0;
    background: transparent;
}
QScrollBar:horizontal {
    background: #F1F5F8;
    height: 10px;
    margin: 2px;
    border-radius: 5px;
}
QScrollBar::handle:horizontal {
    background: #B7C5D2;
    min-width: 32px;
    border-radius: 5px;
}
QScrollBar::handle:horizontal:hover { background: #7FA5AD; }
QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal,
QScrollBar::add-page:horizontal, QScrollBar::sub-page:horizontal {
    width: 0;
    background: transparent;
}

QMenu {
    background: #FFFFFF;
    color: #24344A;
    border: 1px solid #C8D5E1;
    border-radius: 8px;
    padding: 5px;
}
QMenu::item {
    background: transparent;
    border-radius: 5px;
    padding: 8px 24px 8px 28px;
}
QMenu::item:selected { background: #DDF1EF; color: #0B5E60; }
QMenu::item:disabled { color: #A3AEBC; }
QMenu::separator { height: 1px; background: #E3EAF1; margin: 5px 7px; }
QToolTip {
    background: #172033;
    color: #F8FAFC;
    border: 1px solid #172033;
    border-radius: 6px;
    padding: 7px 10px;
    font-size: 12px;
}
"""
