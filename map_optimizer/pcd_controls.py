"""Compact vertical dual-handle Z-range colorbar and vertical opacity control for the left sidebar."""

from __future__ import annotations

from typing import Optional, Tuple

import cv2
import numpy as np
from PyQt5.QtCore import QPointF, QRectF, QSize, Qt, pyqtSignal
from PyQt5.QtGui import QColor, QImage, QPainter, QPen, QPixmap
from PyQt5.QtWidgets import (
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from .icons import make_icon
from .theme import DARK_THEME, ThemePalette


def make_turbo_lut_rgb() -> np.ndarray:
    """Return (256, 3) uint8 RGB lookup table matching cv2.COLORMAP_TURBO."""
    ramp = np.arange(256, dtype=np.uint8).reshape(256, 1)
    bgr = cv2.applyColorMap(ramp, cv2.COLORMAP_TURBO).reshape(256, 3)
    return np.ascontiguousarray(bgr[:, ::-1])


TURBO_RGB_LUT = make_turbo_lut_rgb()


class VerticalRangeSlider(QWidget):
    """Compact vertical dual-handle Turbo colorbar for 3D point cloud Z slicing."""

    rangeChanged = pyqtSignal(float, float)  # (low, high)

    HANDLE_H = 10
    PAD_TOP = 10
    PAD_BOT = 10

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setMinimumSize(46, 84)
        self.setMaximumHeight(148)
        self.setMouseTracking(True)

        self.full_min: float = -0.20
        self.full_max: float = 1.60
        self.low: float = -0.20
        self.high: float = 1.60

        self._drag_mode: Optional[str] = None  # "low" | "high" | "band"
        self._drag_start_y: float = 0.0
        self._drag_start_bounds: Tuple[float, float] = (self.low, self.high)
        self._hover_part: Optional[str] = None
        self._bar_pixmap: QPixmap = self._build_gradient_pixmap()

    def _build_gradient_pixmap(self) -> QPixmap:
        rgb = np.ascontiguousarray(TURBO_RGB_LUT[::-1, :].reshape(256, 1, 3))
        qimg = QImage(rgb.data, 1, 256, 3, QImage.Format_RGB888).copy()
        return QPixmap.fromImage(qimg)

    def set_bounds(self, full_min: float, full_max: float, reset_selection: bool = True) -> None:
        z0 = float(full_min)
        z1 = float(full_max)
        if z1 - z0 < 0.05:
            z1 = z0 + 0.05
        self.full_min = z0
        self.full_max = z1
        if reset_selection:
            self.low = z0
            self.high = z1
        else:
            self.low = max(z0, min(z1 - 0.02, self.low))
            self.high = max(self.low + 0.02, min(z1, self.high))
        self.update()

    def set_range(self, low: float, high: float, emit: bool = False) -> None:
        min_gap = max(0.01, (self.full_max - self.full_min) * 0.01)
        lo = max(self.full_min, min(self.full_max - min_gap, float(low)))
        hi = max(lo + min_gap, min(self.full_max, float(high)))
        changed = abs(lo - self.low) > 1e-6 or abs(hi - self.high) > 1e-6
        self.low = lo
        self.high = hi
        self.update()
        if emit and changed:
            self.rangeChanged.emit(self.low, self.high)

    def _track_rect(self) -> QRectF:
        track_w = 18.0
        x = (self.width() - track_w) * 0.5
        h = max(24.0, self.height() - self.PAD_TOP - self.PAD_BOT)
        return QRectF(x, self.PAD_TOP, track_w, h)

    def _val_to_y(self, val: float) -> float:
        tr = self._track_rect()
        span = max(1e-6, self.full_max - self.full_min)
        frac = max(0.0, min(1.0, (val - self.full_min) / span))
        return tr.bottom() - frac * tr.height()

    def _y_to_val(self, y: float) -> float:
        tr = self._track_rect()
        frac = max(0.0, min(1.0, (tr.bottom() - y) / max(1.0, tr.height())))
        return self.full_min + frac * (self.full_max - self.full_min)

    def _handle_rect(self, y_center: float) -> QRectF:
        tr = self._track_rect()
        hw = tr.width() + 12.0
        return QRectF(tr.center().x() - hw * 0.5, y_center - self.HANDLE_H * 0.5, hw, self.HANDLE_H)

    def _hit_test(self, pos: QPointF) -> Optional[str]:
        y_hi = self._val_to_y(self.high)
        y_lo = self._val_to_y(self.low)
        r_hi = self._handle_rect(y_hi).adjusted(-4, -4, 4, 4)
        r_lo = self._handle_rect(y_lo).adjusted(-4, -4, 4, 4)
        in_hi = r_hi.contains(pos)
        in_lo = r_lo.contains(pos)
        if in_hi and in_lo:
            return "high" if abs(pos.y() - y_hi) <= abs(pos.y() - y_lo) else "low"
        if in_hi:
            return "high"
        if in_lo:
            return "low"
        tr = self._track_rect().adjusted(-5, 0, 5, 0)
        if tr.contains(pos) and y_hi <= pos.y() <= y_lo:
            return "band"
        return None

    def paintEvent(self, event) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing, True)

        tr = self._track_rect()
        y_hi = self._val_to_y(self.high)
        y_lo = self._val_to_y(self.low)

        p.save()
        p.setClipRect(tr)
        p.drawPixmap(tr, self._bar_pixmap, QRectF(0, 0, 1, 256))
        dim = QColor(18, 22, 28, 195 if self.isEnabled() else 225)
        if y_hi > tr.top():
            p.fillRect(QRectF(tr.left(), tr.top(), tr.width(), y_hi - tr.top()), dim)
        if y_lo < tr.bottom():
            p.fillRect(QRectF(tr.left(), y_lo, tr.width(), tr.bottom() - y_lo), dim)
        p.restore()

        p.setPen(QPen(QColor(100, 116, 139), 1.2))
        p.setBrush(Qt.NoBrush)
        p.drawRoundedRect(tr, 3.5, 3.5)

        if self.isEnabled() and y_lo > y_hi:
            active_col = QColor(250, 204, 21) if self._hover_part == "band" or self._drag_mode == "band" else QColor(248, 250, 252, 220)
            p.setPen(QPen(active_col, 1.6))
            p.drawRect(QRectF(tr.left(), y_hi, tr.width(), y_lo - y_hi))

        for name, y_c in (("high", y_hi), ("low", y_lo)):
            hr = self._handle_rect(y_c)
            active = (self._drag_mode == name) or (self._hover_part == name)
            bg = QColor(59, 130, 246) if active else (QColor(226, 232, 240) if self.isEnabled() else QColor(100, 110, 120))
            border = QColor(147, 197, 253) if active else QColor(30, 41, 59)
            p.setBrush(bg)
            p.setPen(QPen(border, 1.3))
            p.drawRoundedRect(hr, 3.5, 3.5)
            p.setPen(QPen(QColor(30, 41, 59) if not active else QColor(255, 255, 255), 1.3))
            p.drawLine(QPointF(hr.left() + 6, y_c), QPointF(hr.right() - 6, y_c))

    def mousePressEvent(self, event) -> None:
        if not self.isEnabled() or event.button() != Qt.LeftButton:
            return
        pos = QPointF(event.pos())
        part = self._hit_test(pos)
        if part is not None:
            self._drag_mode = part
            self._drag_start_y = pos.y()
            self._drag_start_bounds = (self.low, self.high)
            self.update()
            return

        val = self._y_to_val(pos.y())
        if abs(val - self.high) <= abs(val - self.low):
            self._drag_mode = "high"
            self.set_range(self.low, val, emit=True)
        else:
            self._drag_mode = "low"
            self.set_range(val, self.high, emit=True)

    def mouseMoveEvent(self, event) -> None:
        pos = QPointF(event.pos())
        if self._drag_mode is None:
            part = self._hit_test(pos)
            if part != self._hover_part:
                self._hover_part = part
                if part in ("low", "high"):
                    self.setCursor(Qt.SizeVerCursor)
                elif part == "band":
                    self.setCursor(Qt.OpenHandCursor)
                else:
                    self.setCursor(Qt.ArrowCursor)
                self.update()
            return

        if self._drag_mode == "high":
            self.set_range(self.low, self._y_to_val(pos.y()), emit=True)
        elif self._drag_mode == "low":
            self.set_range(self._y_to_val(pos.y()), self.high, emit=True)
        elif self._drag_mode == "band":
            tr = self._track_rect()
            dy = self._drag_start_y - pos.y()
            delta_val = (dy / max(1.0, tr.height())) * (self.full_max - self.full_min)
            lo0, hi0 = self._drag_start_bounds
            width = hi0 - lo0
            new_lo = max(self.full_min, min(self.full_max - width, lo0 + delta_val))
            self.set_range(new_lo, new_lo + width, emit=True)

    def mouseReleaseEvent(self, event) -> None:
        if self._drag_mode is not None:
            self._drag_mode = None
            self.update()


class VerticalOpacityBar(QWidget):
    """Compact vertical opacity bar (10%..100%) placed beside the Z-range bar."""

    opacityChanged = pyqtSignal(float)

    PAD_TOP = 10
    PAD_BOT = 10
    HANDLE_H = 10

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setMinimumSize(36, 84)
        self.setMaximumHeight(148)
        self.setMouseTracking(True)
        self.opacity: float = 0.55
        self._dragging: bool = False

    def set_opacity(self, value: float, emit: bool = False) -> None:
        v = max(0.10, min(1.0, float(value)))
        changed = abs(v - self.opacity) > 1e-6
        self.opacity = v
        self.update()
        if emit and changed:
            self.opacityChanged.emit(self.opacity)

    def _track_rect(self) -> QRectF:
        track_w = 12.0
        x = (self.width() - track_w) * 0.5
        h = max(24.0, self.height() - self.PAD_TOP - self.PAD_BOT)
        return QRectF(x, self.PAD_TOP, track_w, h)

    def _val_to_y(self, val: float) -> float:
        tr = self._track_rect()
        frac = max(0.0, min(1.0, (val - 0.10) / 0.90))
        return tr.bottom() - frac * tr.height()

    def _y_to_val(self, y: float) -> float:
        tr = self._track_rect()
        frac = max(0.0, min(1.0, (tr.bottom() - y) / max(1.0, tr.height())))
        return 0.10 + frac * 0.90

    def paintEvent(self, event) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing, True)
        tr = self._track_rect()
        y_val = self._val_to_y(self.opacity)

        p.setBrush(QColor(24, 28, 36))
        p.setPen(QPen(QColor(82, 96, 114), 1.2))
        p.drawRoundedRect(tr, 3.5, 3.5)

        fill_rect = QRectF(tr.left() + 1.5, y_val, tr.width() - 3.0, tr.bottom() - y_val)
        fill_col = QColor(56, 189, 248, 210) if self.isEnabled() else QColor(90, 100, 112, 140)
        p.setPen(Qt.NoPen)
        p.setBrush(fill_col)
        p.drawRoundedRect(fill_rect, 2.5, 2.5)

        hw = tr.width() + 10.0
        hr = QRectF(tr.center().x() - hw * 0.5, y_val - self.HANDLE_H * 0.5, hw, self.HANDLE_H)
        p.setBrush(QColor(59, 130, 246) if self._dragging else (QColor(226, 232, 240) if self.isEnabled() else QColor(100, 110, 120)))
        p.setPen(QPen(QColor(30, 41, 59), 1.3))
        p.drawRoundedRect(hr, 3.5, 3.5)

    def mousePressEvent(self, event) -> None:
        if not self.isEnabled() or event.button() != Qt.LeftButton:
            return
        self._dragging = True
        self.set_opacity(self._y_to_val(event.pos().y()), emit=True)

    def mouseMoveEvent(self, event) -> None:
        if self._dragging:
            self.set_opacity(self._y_to_val(event.pos().y()), emit=True)
        else:
            self.setCursor(Qt.SizeVerCursor if self.isEnabled() else Qt.ArrowCursor)

    def mouseReleaseEvent(self, event) -> None:
        if self._dragging:
            self._dragging = False
            self.update()


class PcdCompactPanel(QWidget):
    """Compact left-sidebar widget with shrunken vertical Z-range bar, vertical opacity bar & icon buttons."""

    loadRequested = pyqtSignal()
    zRangeChanged = pyqtSignal(float, float)
    opacityChanged = pyqtSignal(float)
    presetAllRequested = pyqtSignal()
    presetObstaclesRequested = pyqtSignal()

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)

        lay = QVBoxLayout(self)
        lay.setContentsMargins(2, 2, 2, 2)
        lay.setSpacing(4)

        # Row of 3 compact icon buttons: Load PCD | Full Z | Remove Ground
        btn_row = QHBoxLayout()
        btn_row.setSpacing(5)
        self.btn_load = self._icon_btn("pcd_load", "加载 3D 参考点云 (.pcd，只读)")
        self.btn_all = self._icon_btn("pcd_full", "恢复全高度范围")
        self.btn_obs = self._icon_btn("pcd_noground", "去地面（滤掉最低 0.20m，突出墙体与斜坡）")
        self.btn_load.clicked.connect(self.loadRequested.emit)
        self.btn_all.clicked.connect(self.presetAllRequested.emit)
        self.btn_obs.clicked.connect(self.presetObstaclesRequested.emit)
        btn_row.addWidget(self.btn_load)
        btn_row.addWidget(self.btn_all)
        btn_row.addWidget(self.btn_obs)
        lay.addLayout(btn_row)

        # Top numeric readouts (Z high + Opacity %)
        top_vals = QHBoxLayout()
        top_vals.setSpacing(4)
        self.lbl_z_high = QLabel("—")
        self.lbl_z_high.setAlignment(Qt.AlignCenter)
        self.lbl_z_high.setStyleSheet("color: #fbbf24; font-family: monospace; font-size: 11px;")
        self.lbl_op_val = QLabel("55%")
        self.lbl_op_val.setAlignment(Qt.AlignCenter)
        self.lbl_op_val.setStyleSheet("color: #38bdf8; font-family: monospace; font-size: 11px;")
        top_vals.addWidget(self.lbl_z_high, 3)
        top_vals.addWidget(self.lbl_op_val, 2)
        lay.addLayout(top_vals)

        # Compact side-by-side vertical bars (Z height slice + opacity)
        bars_row = QHBoxLayout()
        bars_row.setSpacing(6)
        self.z_slider = VerticalRangeSlider(self)
        self.z_slider.setToolTip("3D 点云高度切层：拖动上下滑块设置上下限，拖动中间高亮段整体上下平移")
        self.op_bar = VerticalOpacityBar(self)
        self.op_bar.setToolTip("3D 点云透明度 (10% ~ 100%)")
        bars_row.addWidget(self.z_slider, 3)
        bars_row.addWidget(self.op_bar, 2)
        lay.addLayout(bars_row)

        # Bottom numeric readouts (Z low + opacity label)
        bot_vals = QHBoxLayout()
        bot_vals.setSpacing(4)
        self.lbl_z_low = QLabel("—")
        self.lbl_z_low.setAlignment(Qt.AlignCenter)
        self.lbl_z_low.setStyleSheet("color: #fbbf24; font-family: monospace; font-size: 11px;")
        self.lbl_op = QLabel("α")
        self.lbl_op.setAlignment(Qt.AlignCenter)
        self.lbl_op.setStyleSheet("color: #94a3b8; font-size: 11px;")
        bot_vals.addWidget(self.lbl_z_low, 3)
        bot_vals.addWidget(self.lbl_op, 2)
        lay.addLayout(bot_vals)

        self.z_slider.rangeChanged.connect(self._on_z_changed)
        self.op_bar.opacityChanged.connect(self._on_op_changed)
        self.set_loaded(False)

    def apply_theme(self, theme: ThemePalette) -> None:
        col = theme.icon_color
        self.btn_load.setIcon(make_icon("pcd_load", color=col, size=18))
        self.btn_all.setIcon(make_icon("pcd_full", color=col, size=18))
        self.btn_obs.setIcon(make_icon("pcd_noground", color=col, size=18))
        is_light = theme.name == "light"
        z_fg = "#d97706" if is_light else "#fbbf24"
        op_fg = "#0284c7" if is_light else "#38bdf8"
        self.lbl_z_high.setStyleSheet(f"color: {z_fg}; font-family: monospace; font-size: 11px; font-weight: 600;")
        self.lbl_z_low.setStyleSheet(f"color: {z_fg}; font-family: monospace; font-size: 11px; font-weight: 600;")
        self.lbl_op_val.setStyleSheet(f"color: {op_fg}; font-family: monospace; font-size: 11px; font-weight: 600;")
        self.lbl_op.setStyleSheet(f"color: {theme.fg_muted}; font-size: 11px;")
        self.z_slider.update()
        self.op_bar.update()

    @staticmethod
    def _icon_btn(icon_name: str, tooltip: str) -> QPushButton:
        btn = QPushButton()
        btn.setObjectName("iconBtn")
        btn.setIcon(make_icon(icon_name, size=18))
        btn.setIconSize(QSize(18, 18))
        btn.setFixedHeight(28)
        btn.setToolTip(tooltip)
        return btn

    def set_loaded(
        self,
        loaded: bool,
        filename: str = "",
        point_count: int = 0,
        full_min: float = -0.20,
        full_max: float = 1.60,
    ) -> None:
        self.z_slider.setEnabled(loaded)
        self.op_bar.setEnabled(loaded)
        self.btn_all.setEnabled(loaded)
        self.btn_obs.setEnabled(loaded)
        if not loaded:
            self.lbl_z_high.setText("—")
            self.lbl_z_low.setText("—")
            self.btn_load.setToolTip("加载 3D 参考点云 (.pcd，只读)")
            return

        cnt_txt = f"{point_count / 10000:.1f}万点" if point_count >= 10000 else f"{point_count}点"
        self.btn_load.setToolTip(f"已加载只读点云: {filename} ({cnt_txt})，点击可切换其他 .pcd")
        self.z_slider.set_bounds(full_min, full_max, reset_selection=True)
        self._update_z_labels(self.z_slider.low, self.z_slider.high)

    def set_z_range(self, low: float, high: float, emit: bool = False) -> None:
        self.z_slider.set_range(low, high, emit=emit)
        self._update_z_labels(self.z_slider.low, self.z_slider.high)

    def set_opacity(self, value: float, emit: bool = False) -> None:
        self.op_bar.set_opacity(value, emit=emit)
        self.lbl_op_val.setText(f"{int(round(self.op_bar.opacity * 100))}%")

    def _update_z_labels(self, low: float, high: float) -> None:
        self.lbl_z_high.setText(f"{high:+.2f}m")
        self.lbl_z_low.setText(f"{low:+.2f}m")

    def _on_z_changed(self, low: float, high: float) -> None:
        self._update_z_labels(low, high)
        self.zRangeChanged.emit(low, high)

    def _on_op_changed(self, value: float) -> None:
        self.lbl_op_val.setText(f"{int(round(value * 100))}%")
        self.opacityChanged.emit(value)
