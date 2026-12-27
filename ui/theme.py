"""Clean Premiere-inspired dark theme for FaceSwapPro."""

DARK_QSS = """
QMainWindow, QDialog, QWidget {
    background-color: #1c1d21;
    color: #e6e8ec;
    font-family: "Segoe UI", Arial, sans-serif;
    font-size: 12px;
}
QGroupBox {
    background-color: #23252b;
    border: 1px solid #323640;
    border-radius: 6px;
    margin-top: 12px;
    padding: 10px 8px 8px 8px;
    font-weight: bold;
    color: #cfd5df;
}
QGroupBox::title {
    subcontrol-origin: margin;
    left: 10px;
    padding: 0 5px;
    color: #8ab4f8;
}
QLabel {
    background: transparent;
}
QPushButton {
    background-color: #2e323b;
    border: 1px solid #414756;
    border-radius: 5px;
    padding: 5px 10px;
    color: #e6e8ec;
}
QPushButton:hover {
    background-color: #3a3f4b;
    border-color: #555e73;
}
QPushButton:pressed {
    background-color: #252931;
}
QPushButton:disabled {
    background-color: #23252b;
    color: #6b7280;
    border-color: #2f333d;
}
QPushButton#primaryBtn {
    background-color: #2f7df6;
    border: none;
    color: #ffffff;
    font-weight: bold;
    padding: 8px 14px;
    font-size: 13px;
}
QPushButton#primaryBtn:hover {
    background-color: #468df7;
}
QPushButton#primaryBtn:disabled {
    background-color: #333a47;
    color: #7d8597;
}
QPushButton#dangerBtn {
    background-color: #4d2626;
    border: 1px solid #823c3c;
    color: #ffb8b8;
}
QPushButton#dangerBtn:hover {
    background-color: #663232;
}
QComboBox, QLineEdit, QSpinBox, QDoubleSpinBox {
    background-color: #16181c;
    border: 1px solid #393e4a;
    border-radius: 4px;
    padding: 4px 6px;
    color: #e6e8ec;
}
QComboBox:hover, QLineEdit:focus {
    border-color: #2f7df6;
}
QSlider::groove:horizontal {
    height: 6px;
    background: #14161a;
    border-radius: 3px;
}
QSlider::sub-page:horizontal {
    background: #2f7df6;
    border-radius: 3px;
}
QSlider::handle:horizontal {
    background: #e6e8ec;
    width: 14px;
    margin: -4px 0;
    border-radius: 7px;
}
QProgressBar {
    background-color: #14161a;
    border: 1px solid #323640;
    border-radius: 4px;
    height: 16px;
    text-align: center;
    color: #ffffff;
    font-size: 11px;
}
QProgressBar::chunk {
    background-color: #2f7df6;
    border-radius: 3px;
}
QScrollArea {
    border: none;
    background: transparent;
}
QCheckBox {
    spacing: 6px;
}
"""
