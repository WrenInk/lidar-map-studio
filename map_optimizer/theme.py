"""Unified Dark & Light theme palettes and QSS stylesheet builder."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import tempfile
from typing import Dict, Optional

from PyQt5.QtCore import QPointF, Qt
from PyQt5.QtGui import QColor, QImage, QPainter, QPen

_CHECKMARK_PNG_PATH: Optional[str] = None


def _checkmark_png_path() -> str:
    """Create (once) a crisp white checkmark PNG for QCheckBox::indicator:checked in QSS."""
    global _CHECKMARK_PNG_PATH
    if _CHECKMARK_PNG_PATH and Path(_CHECKMARK_PNG_PATH).is_file():
        return _CHECKMARK_PNG_PATH
    p = Path(tempfile.gettempdir()) / "nav2_map_editor_check_white.png"
    img = QImage(28, 28, QImage.Format_ARGB32_Premultiplied)
    img.fill(Qt.transparent)
    painter = QPainter(img)
    painter.setRenderHint(QPainter.Antialiasing, True)
    pen = QPen(QColor("#ffffff"), 3.4, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin)
    painter.setPen(pen)
    painter.drawLine(QPointF(6.5, 14.5), QPointF(11.8, 19.8))
    painter.drawLine(QPointF(11.8, 19.8), QPointF(21.5, 8.8))
    painter.end()
    img.save(str(p), "PNG")
    _CHECKMARK_PNG_PATH = p.as_posix()
    return _CHECKMARK_PNG_PATH


@dataclass(frozen=True)
class ThemePalette:
    name: str
    window_bg: str
    toolbar_bg: str
    sidebar_bg: str
    input_bg: str
    canvas_bg: str
    canvas_3d_bg: str
    border: str
    sep_line: str
    fg: str
    fg_muted: str
    icon_color: str
    btn_bg: str
    btn_hover: str
    btn_border: str
    btn_disabled_bg: str
    btn_disabled_fg: str
    btn_disabled_border: str
    accent: str
    accent_hover: str
    accent_border: str
    accent_fg: str
    header_bg: str
    header_fg: str
    teal_bg: str
    teal_hover: str
    teal_border: str
    compare_bg: str
    compare_hover: str
    compare_border: str
    compare_hold_bg: str
    compare_hold_border: str
    compare_fg: str
    range_accent: str
    range_groove: str
    range_handle_bg: str
    range_handle_border: str
    status_bg: str
    status_fg: str
    overlay_bg: str
    overlay_border: str


DARK_THEME = ThemePalette(
    name="dark",
    window_bg="#1b1f26",
    toolbar_bg="#232831",
    sidebar_bg="#20252e",
    input_bg="#14181f",
    canvas_bg="#262b33",
    canvas_3d_bg="#181c24",
    border="#3a4352",
    sep_line="#323a47",
    fg="#e6edf5",
    fg_muted="#94a3b8",
    icon_color="#e2e8f0",
    btn_bg="#2c3340",
    btn_hover="#374152",
    btn_border="#455063",
    btn_disabled_bg="#242933",
    btn_disabled_fg="#64748b",
    btn_disabled_border="#323946",
    accent="#2563eb",
    accent_hover="#3b82f6",
    accent_border="#60a5fa",
    accent_fg="#ffffff",
    header_bg="#1a2c44",
    header_fg="#38bdf8",
    teal_bg="#0f766e",
    teal_hover="#0d9488",
    teal_border="#14b8a6",
    compare_bg="#3b311d",
    compare_hover="#4d3f22",
    compare_border="#b45309",
    compare_hold_bg="#d97706",
    compare_hold_border="#fcd34d",
    compare_fg="#fde68a",
    range_accent="#f97316",
    range_groove="#363f4d",
    range_handle_bg="#1f2937",
    range_handle_border="#e2e8f0",
    status_bg="#232831",
    status_fg="#cbd5e1",
    overlay_bg="rgba(22, 26, 34, 215)",
    overlay_border="#3b4454",
)

LIGHT_THEME = ThemePalette(
    name="light",
    window_bg="#f1f5f9",
    toolbar_bg="#ffffff",
    sidebar_bg="#f8fafc",
    input_bg="#ffffff",
    canvas_bg="#e2e8f0",
    canvas_3d_bg="#eef2f6",
    border="#cbd5e1",
    sep_line="#dce3ec",
    fg="#0f172a",
    fg_muted="#475569",
    icon_color="#334155",
    btn_bg="#ffffff",
    btn_hover="#eff6ff",
    btn_border="#cbd5e1",
    btn_disabled_bg="#e2e8f0",
    btn_disabled_fg="#94a3b8",
    btn_disabled_border="#cbd5e1",
    accent="#2563eb",
    accent_hover="#1d4ed8",
    accent_border="#3b82f6",
    accent_fg="#ffffff",
    header_bg="#dbeafe",
    header_fg="#1d4ed8",
    teal_bg="#0f766e",
    teal_hover="#0d9488",
    teal_border="#14b8a6",
    compare_bg="#fef3c7",
    compare_hover="#fde68a",
    compare_border="#d97706",
    compare_hold_bg="#d97706",
    compare_hold_border="#b45309",
    compare_fg="#92400e",
    range_accent="#ea580c",
    range_groove="#cbd5e1",
    range_handle_bg="#ffffff",
    range_handle_border="#334155",
    status_bg="#ffffff",
    status_fg="#334155",
    overlay_bg="rgba(255, 255, 255, 232)",
    overlay_border="#cbd5e1",
)

THEMES: Dict[str, ThemePalette] = {
    "dark": DARK_THEME,
    "light": LIGHT_THEME,
}

# Distinct high-contrast colors for multi-layer Z slices (L1..L4) shared by slider, 3D PCD, and preview cards
LAYER_COLORS = (
    "#f97316",  # L1: Orange
    "#3b82f6",  # L2: Blue
    "#10b981",  # L3: Emerald
    "#a855f7",  # L4: Purple
)


def layer_color(index: int) -> str:
    return LAYER_COLORS[index % len(LAYER_COLORS)]


def build_stylesheet(t: ThemePalette) -> str:
    """Build complete application QSS with high contrast in enabled, checked, and disabled states."""
    check_url = _checkmark_png_path()
    chk_border = "#94a3b8" if t.name == "light" else "#64748b"
    return f"""
QMainWindow, QWidget {{
    background-color: {t.window_bg};
    color: {t.fg};
    font-size: 12.5px;
}}
QToolBar {{
    background-color: {t.toolbar_bg};
    border-bottom: 1px solid {t.border};
    spacing: 5px;
    padding: 4px 8px;
}}
QToolButton, QPushButton {{
    background-color: {t.btn_bg};
    border: 1px solid {t.btn_border};
    border-radius: 6px;
    padding: 3px 8px;
    color: {t.fg};
}}
QToolButton:hover, QPushButton:hover {{
    background-color: {t.btn_hover};
    border-color: {t.accent_border};
}}
QToolButton:disabled, QPushButton:disabled {{
    color: {t.btn_disabled_fg};
    background-color: {t.btn_disabled_bg};
    border-color: {t.btn_disabled_border};
}}
QToolButton:checked, QPushButton:checked {{
    background-color: {t.accent};
    border: 1.5px solid {t.accent_border};
    color: {t.accent_fg};
}}
QToolButton:checked:disabled, QPushButton:checked:disabled {{
    background-color: {t.btn_disabled_bg};
    border: 1.5px solid {t.btn_disabled_fg};
    color: {t.btn_disabled_fg};
}}
QPushButton#iconBtn {{
    padding: 3px;
}}
QPushButton#presetBtn {{
    padding: 2px 5px;
    font-size: 11.5px;
}}
QPushButton#primaryBtn {{
    background-color: {t.accent};
    border: 1px solid {t.accent_border};
    color: {t.accent_fg};
    font-weight: 600;
    padding: 4px 10px;
}}
QPushButton#primaryBtn:hover {{
    background-color: {t.accent_hover};
}}
QPushButton#primaryBtn:disabled {{
    background-color: {t.btn_disabled_bg};
    border-color: {t.btn_disabled_border};
    color: {t.btn_disabled_fg};
    font-weight: 500;
}}
QPushButton#tealBtn {{
    background-color: {t.teal_bg};
    border: 1px solid {t.teal_border};
    color: #ffffff;
    font-weight: 600;
    padding: 4px 10px;
}}
QPushButton#tealBtn:hover {{
    background-color: {t.teal_hover};
}}
QPushButton#tealBtn:disabled {{
    background-color: {t.btn_disabled_bg};
    border-color: {t.btn_disabled_border};
    color: {t.btn_disabled_fg};
    font-weight: 500;
}}
QPushButton#compareBtn {{
    background-color: {t.compare_bg};
    border: 1px solid {t.compare_border};
    color: {t.compare_fg};
    padding: 4px 8px;
}}
QPushButton#compareBtn:hover {{
    background-color: {t.compare_hover};
}}
QPushButton#compareBtn:pressed, QPushButton#compareBtn[holding="true"] {{
    background-color: {t.compare_hold_bg};
    border-color: {t.compare_hold_border};
    color: #ffffff;
}}
QPushButton#compareBtn:disabled {{
    background-color: {t.btn_disabled_bg};
    border-color: {t.btn_disabled_border};
    color: {t.btn_disabled_fg};
}}
QPushButton#stageBtn {{
    padding: 3px 10px;
    font-size: 12px;
}}
QPushButton#emptyOpenBtn {{
    background-color: {t.accent};
    border: 1px solid {t.accent_border};
    border-radius: 8px;
    padding: 8px 22px;
    font-size: 13.5px;
    font-weight: 600;
    color: {t.accent_fg};
}}
QPushButton#emptyOpenBtn:hover {{
    background-color: {t.accent_hover};
}}
QDoubleSpinBox, QSpinBox {{
    background-color: {t.input_bg};
    border: 1px solid {t.btn_border};
    border-radius: 4px;
    padding: 2px 5px;
    color: {t.fg};
    font-size: 12px;
    min-height: 22px;
}}
QDoubleSpinBox:disabled, QSpinBox:disabled {{
    background-color: {t.btn_disabled_bg};
    color: {t.btn_disabled_fg};
    border-color: {t.btn_disabled_border};
}}
QListWidget {{
    background-color: {t.input_bg};
    border: 1px solid {t.border};
    border-radius: 4px;
    color: {t.fg};
    font-size: 11.5px;
}}
QListWidget::item {{
    padding: 3px 5px;
}}
QListWidget::item:selected {{
    background-color: {t.accent};
    color: {t.accent_fg};
}}
QFrame#sepLine {{
    background-color: {t.sep_line};
    max-height: 1px;
    min-height: 1px;
}}
QWidget#transparentBox {{
    background-color: transparent;
}}
QWidget#sidebar {{
    background-color: {t.sidebar_bg};
    border-right: 1px solid {t.border};
}}
QWidget#sidebar QLabel,
QWidget#sidebar QCheckBox,
QWidget#sidebar QSlider,
QWidget#sidebar QStackedWidget,
QWidget#sidebar QStackedWidget > QWidget {{
    background-color: transparent;
}}
QCheckBox {{
    color: {t.fg};
    font-size: 11.5px;
    spacing: 6px;
}}
QCheckBox:disabled {{
    color: {t.btn_disabled_fg};
}}
QCheckBox::indicator {{
    width: 14px;
    height: 14px;
    border-radius: 3px;
    border: 1.5px solid {chk_border};
    background-color: {t.input_bg};
}}
QCheckBox::indicator:hover {{
    border-color: {t.accent};
}}
QCheckBox::indicator:checked {{
    background-color: {t.accent};
    border-color: {t.accent};
    image: url("{check_url}");
}}
QCheckBox::indicator:disabled {{
    background-color: {t.btn_disabled_bg};
    border-color: {t.btn_disabled_border};
}}
QCheckBox::indicator:checked:disabled {{
    background-color: {t.btn_disabled_fg};
    border-color: {t.btn_disabled_fg};
    image: url("{check_url}");
}}
QLabel#stageHeader {{
    background-color: {t.header_bg};
    color: {t.header_fg};
    font-size: 12px;
    font-weight: 600;
    padding: 4px 8px;
    border-radius: 5px;
}}
QLabel#sectionLabel {{
    color: {t.fg_muted};
    font-size: 11px;
    padding-left: 2px;
    margin-top: 2px;
}}
QLabel#mutedInfo {{
    color: {t.fg_muted};
    font-size: 11px;
    font-family: monospace;
}}
QLabel#rangeAccent {{
    color: {t.range_accent};
    font-size: 11.5px;
    font-family: monospace;
    font-weight: 600;
}}
QStackedWidget#modeStack, QStackedWidget#modeStack > QWidget {{
    background-color: transparent;
}}
QStatusBar {{
    background-color: {t.status_bg};
    border-top: 1px solid {t.border};
    color: {t.status_fg};
}}
"""
