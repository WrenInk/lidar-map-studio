"""Lightweight 3D point cloud inspection canvas with top-right live 2D/2.5D/multi-layer grid preview cards."""

from __future__ import annotations

import math
from typing import List, Optional, Tuple

import cv2
import numpy as np
from PyQt5.QtCore import QPoint, QPointF, QRectF, QSize, Qt, pyqtSignal
from PyQt5.QtGui import QColor, QFontMetrics, QImage, QPainter, QPen, QPixmap, QWheelEvent
from PyQt5.QtWidgets import QHBoxLayout, QLabel, QPushButton, QVBoxLayout, QWidget

from .icons import make_icon
from .map_model import CELL_FREE, CELL_OCCUPIED
from .pcd_model import PcdDocument
from .theme import DARK_THEME, ThemePalette


def _grid_to_preview_pixmap(
    grid: np.ndarray,
    max_w: int = 186,
    max_h: int = 128,
    elevation: Optional[np.ndarray] = None,
) -> QPixmap:
    """Render a trinary occupancy grid (optionally tinted by 2.5D elevation) into a crisp thumbnail QPixmap."""
    h, w = grid.shape
    rgb = np.empty((h, w, 3), dtype=np.uint8)
    rgb[:, :] = (135, 142, 152)                # gray: unknown
    rgb[grid == CELL_FREE] = (248, 250, 252)   # white: free
    rgb[grid == CELL_OCCUPIED] = (18, 20, 24)  # black: occupied

    # Subtle 2.5D elevation tint on traversable free cells so slopes/ramps are immediately visible
    if elevation is not None and elevation.shape == (h, w):
        free_valid = (grid == CELL_FREE) & np.isfinite(elevation)
        if np.any(free_valid):
            z_vals = elevation[free_valid]
            z0, z1 = float(z_vals.min()), float(z_vals.max())
            if z1 - z0 > 0.05:
                norm = np.zeros((h, w), dtype=np.uint8)
                norm[free_valid] = np.clip((z_vals - z0) / (z1 - z0) * 255.0, 0, 255).astype(np.uint8)
                bgr = cv2.applyColorMap(norm, cv2.COLORMAP_TURBO)
                turbo = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                rgb[free_valid] = np.clip(
                    rgb[free_valid].astype(np.float32) * 0.65 + turbo[free_valid].astype(np.float32) * 0.35,
                    0,
                    255,
                ).astype(np.uint8)

    rgb_c = np.ascontiguousarray(rgb)
    qimg = QImage(rgb_c.data, w, h, w * 3, QImage.Format_RGB888).copy()
    pix = QPixmap.fromImage(qimg)
    return pix.scaled(max_w, max_h, Qt.KeepAspectRatio, Qt.FastTransformation)


class _GridPreviewCard(QWidget):
    """Compact floating 2D/2.5D grid preview thumbnail card in the top-right corner."""

    clicked = pyqtSignal(int)

    def __init__(
        self,
        index: int,
        title: str,
        grid: np.ndarray,
        active: bool = False,
        compact: bool = False,
        elevation: Optional[np.ndarray] = None,
        accent_color: Optional[str] = None,
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self._index = index
        self.setCursor(Qt.PointingHandCursor)
        if accent_color:
            border = accent_color if active else "#465060"
            bg_hdr = accent_color if active else "#242a33"
            hdr_fg = "#ffffff" if active else accent_color
            border_w = "2px" if active else "1.5px"
        else:
            border = "#3b82f6" if active else "#465060"
            bg_hdr = "#1d3a63" if active else "#242a33"
            hdr_fg = "#e2e8f0"
            border_w = "1.5px"
        self.setStyleSheet(
            f"QWidget#previewCard {{ background-color: rgba(20, 24, 31, 228); "
            f"border: {border_w} solid {border}; border-radius: 6px; }}"
        )
        self.setObjectName("previewCard")
        self.setFixedWidth(198)

        lay = QVBoxLayout(self)
        lay.setContentsMargins(4, 4, 4, 4)
        lay.setSpacing(3)

        h, w = grid.shape
        hdr = QLabel(f"{title}  ({w}×{h})")
        hdr.setStyleSheet(
            f"background-color: {bg_hdr}; color: {hdr_fg}; font-size: 11px; "
            f"font-weight: 600; padding: 2px 5px; border-radius: 3px;"
        )
        lay.addWidget(hdr)

        img_h = 98 if compact else 142
        img_lbl = QLabel()
        img_lbl.setAlignment(Qt.AlignCenter)
        img_lbl.setFixedSize(188, img_h)
        img_lbl.setStyleSheet("background-color: #16191f; border-radius: 3px;")
        img_lbl.setPixmap(_grid_to_preview_pixmap(grid, max_w=186, max_h=img_h - 2, elevation=elevation))
        lay.addWidget(img_lbl)

    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.LeftButton:
            self.clicked.emit(self._index)
            event.accept()
            return
        super().mousePressEvent(event)


class Pcd3DCanvas(QWidget):
    """Pure 3D point cloud inspection canvas with top-right floating 2D/2.5D/multi-layer preview cards.

    Controls:
      - Left-drag or Middle-drag: 3D orbit rotate
      - Right-drag or Space+Left-drag: 3D pan
      - Wheel: 3D zoom
    """

    openPcdRequested = pyqtSignal()
    previewLayerClicked = pyqtSignal(int)

    MAX_DRAG_POINTS = 90_000
    MAX_STATIC_POINTS = 260_000

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.StrongFocus)
        self.setCursor(Qt.OpenHandCursor)
        self.setMinimumSize(400, 320)

        self.pcd_doc: Optional[PcdDocument] = None
        self.z_min: float = 0.10
        self.z_max: float = 1.20
        self.show_slice_planes: bool = True
        # Multi-layer Z bands: list of (name, z_min, z_max, hex_color)
        self._multi_layers: List[Tuple[str, float, float, str]] = []
        self._multi_active_idx: int = 0

        # 3D Orbit Camera (ROS world: Z up)
        self.target: np.ndarray = np.array([0.0, 0.0, 0.5], dtype=np.float64)
        self.yaw: float = math.radians(-45.0)
        self.pitch: float = math.radians(32.0)
        self.distance: float = 12.0
        self.fov_deg: float = 48.0

        self._mode_drag: Optional[str] = None  # "orbit" | "pan"
        self._last_pos: QPoint = QPoint()
        self._space_held: bool = False

        self._frame_pixmap: Optional[QPixmap] = None
        self._frame_dirty: bool = True
        self._preview_visible: bool = True
        self._preview_cards: List[_GridPreviewCard] = []
        self._theme: ThemePalette = DARK_THEME

        self._build_overlays()

    def apply_theme(self, theme: ThemePalette) -> None:
        self._theme = theme
        self._view_bar.setStyleSheet(
            f"QWidget {{ background-color: {theme.overlay_bg}; border: 1px solid {theme.overlay_border}; border-radius: 6px; }}"
            f"QPushButton {{ background-color: {theme.btn_bg}; border: 1px solid {theme.btn_border}; border-radius: 4px; "
            f"padding: 3px 7px; font-size: 11px; color: {theme.fg}; }}"
            f"QPushButton:hover {{ background-color: {theme.btn_hover}; border-color: {theme.accent_border}; }}"
            f"QPushButton:checked {{ background-color: {theme.accent}; border-color: {theme.accent_border}; color: {theme.accent_fg}; }}"
        )
        self.mark_dirty()

    def _build_overlays(self) -> None:
        root_lay = QVBoxLayout(self)
        root_lay.setContentsMargins(10, 10, 10, 10)
        root_lay.setSpacing(6)

        # Top row: right-aligned 3D camera quick presets + preview toggle
        top_row = QHBoxLayout()
        top_row.setSpacing(5)
        top_row.addStretch(1)
        self._view_bar = QWidget(self)
        self._view_bar.setStyleSheet(
            "QWidget { background-color: rgba(24, 28, 36, 205); border: 1px solid #39414d; border-radius: 6px; }"
            "QPushButton { background-color: #2b323d; border: 1px solid #465060; border-radius: 4px; "
            "padding: 3px 7px; font-size: 11px; color: #e2e8f0; }"
            "QPushButton:hover { background-color: #3b4452; border-color: #60a5fa; }"
            "QPushButton:checked { background-color: #2563eb; border-color: #93c5fd; color: #ffffff; }"
        )
        vb_lay = QHBoxLayout(self._view_bar)
        vb_lay.setContentsMargins(5, 4, 5, 4)
        vb_lay.setSpacing(4)
        for lbl, mode in [
            ("3D 等轴", "iso"),
            ("俯视", "top"),
            ("前视", "front"),
            ("侧视", "side"),
            ("居中", "fit"),
        ]:
            b = QPushButton(lbl)
            b.setCursor(Qt.PointingHandCursor)
            b.clicked.connect(lambda checked, m=mode: self.set_camera_preset(m))
            vb_lay.addWidget(b)

        self.btn_toggle_preview = QPushButton("栅格小窗")
        self.btn_toggle_preview.setCheckable(True)
        self.btn_toggle_preview.setChecked(True)
        self.btn_toggle_preview.setCursor(Qt.PointingHandCursor)
        self.btn_toggle_preview.setToolTip("显示/隐藏右上角实时栅格预览小窗")
        self.btn_toggle_preview.toggled.connect(self._on_toggle_preview)
        vb_lay.addWidget(self.btn_toggle_preview)

        top_row.addWidget(self._view_bar)
        root_lay.addLayout(top_row)

        # Middle row: right-aligned vertically stacked preview cards
        mid_row = QHBoxLayout()
        mid_row.setContentsMargins(0, 0, 0, 0)
        mid_row.addStretch(1)
        self._preview_container = QWidget(self)
        self._preview_container.setStyleSheet("background-color: transparent;")
        self._preview_lay = QVBoxLayout(self._preview_container)
        self._preview_lay.setContentsMargins(0, 0, 0, 0)
        self._preview_lay.setSpacing(6)
        self._preview_lay.setAlignment(Qt.AlignTop | Qt.AlignRight)
        mid_row.addWidget(self._preview_container, 0, Qt.AlignTop | Qt.AlignRight)
        root_lay.addLayout(mid_row)

        # Centered empty-state open button
        root_lay.addStretch(1)
        self._empty_box = QWidget(self)
        self._empty_box.setObjectName("transparentBox")
        eb_lay = QVBoxLayout(self._empty_box)
        eb_lay.setAlignment(Qt.AlignCenter)
        eb_lay.setSpacing(8)
        self.btn_open_empty = QPushButton("选择点云文件 (.pcd)")
        self.btn_open_empty.setObjectName("emptyOpenBtn")
        self.btn_open_empty.setIcon(make_icon("pcd_load", color="#ffffff", size=20))
        self.btn_open_empty.setIconSize(QSize(20, 20))
        self.btn_open_empty.setCursor(Qt.PointingHandCursor)
        self.btn_open_empty.setFixedHeight(42)
        self.btn_open_empty.clicked.connect(self.openPcdRequested.emit)
        eb_lay.addWidget(self.btn_open_empty)
        lbl_drop = QLabel("或直接将 .pcd 文件拖入窗口（左键旋转 · 右键平移 · 滚轮缩放）")
        lbl_drop.setObjectName("mutedInfo")
        lbl_drop.setAlignment(Qt.AlignCenter)
        eb_lay.addWidget(lbl_drop)
        root_lay.addWidget(self._empty_box, 0, Qt.AlignCenter)
        root_lay.addStretch(1)

        self._view_bar.setVisible(False)
        self._preview_container.setVisible(False)

    def _on_toggle_preview(self, checked: bool) -> None:
        self._preview_visible = bool(checked)
        self._preview_container.setVisible(self._preview_visible and bool(self._preview_cards))

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def set_pcd_document(self, pcd_doc: Optional[PcdDocument], fit: bool = True) -> None:
        self.pcd_doc = pcd_doc
        self._mode_drag = None
        has = pcd_doc is not None and pcd_doc.num_points > 0
        self._empty_box.setVisible(not has)
        self._view_bar.setVisible(has)
        if not has:
            self.set_grid_previews([])
        if fit and has:
            self.fit_to_view()
        self.mark_dirty()

    def set_z_range(self, z_min: float, z_max: float, show_planes: bool = True) -> None:
        self.z_min = float(z_min)
        self.z_max = float(z_max)
        self.show_slice_planes = bool(show_planes)
        self._multi_layers = []
        self._multi_active_idx = 0
        self.mark_dirty()

    def set_multi_layers(
        self,
        layers: List[Tuple[str, float, float, str]],
        active_index: int = 0,
    ) -> None:
        """Render multiple Z-slice layers simultaneously in their assigned colors."""
        self._multi_layers = [(str(n), float(z0), float(z1), str(c)) for n, z0, z1, c in layers]
        self._multi_active_idx = max(0, min(int(active_index), max(0, len(self._multi_layers) - 1)))
        self.show_slice_planes = True
        if self._multi_layers:
            _, z0, z1, _ = self._multi_layers[self._multi_active_idx]
            self.z_min, self.z_max = z0, z1
        self.mark_dirty()

    def set_grid_previews(
        self,
        items: List[Tuple],
        active_index: int = 0,
    ) -> None:
        """Update the top-right floating preview stack (1 card for 2D/2.5D, vertical stack for multi-layer)."""
        for card in self._preview_cards:
            self._preview_lay.removeWidget(card)
            card.deleteLater()
        self._preview_cards.clear()

        compact = len(items) > 1
        for idx, item in enumerate(items):
            title, grid, elev = item[0], item[1], item[2]
            accent = item[3] if len(item) >= 4 else None
            card = _GridPreviewCard(
                index=idx,
                title=title,
                grid=grid,
                active=(idx == active_index),
                compact=compact,
                elevation=elev,
                accent_color=accent,
                parent=self._preview_container,
            )
            card.clicked.connect(self.previewLayerClicked.emit)
            self._preview_lay.addWidget(card)
            self._preview_cards.append(card)

        self._preview_container.setVisible(self._preview_visible and bool(self._preview_cards))

    def set_camera_preset(self, mode: str) -> None:
        if mode == "iso":
            self.yaw = math.radians(-45.0)
            self.pitch = math.radians(32.0)
        elif mode == "top":
            self.yaw = math.radians(-90.0)
            self.pitch = math.radians(88.5)
        elif mode == "front":
            self.yaw = math.radians(0.0)
            self.pitch = math.radians(5.0)
        elif mode == "side":
            self.yaw = math.radians(-90.0)
            self.pitch = math.radians(5.0)
        elif mode == "fit":
            self.fit_to_view()
            return
        self.mark_dirty()

    def fit_to_view(self) -> None:
        if self.pcd_doc is None or self.pcd_doc.num_points == 0:
            return
        pts = self.pcd_doc.points
        mins = pts.min(axis=0).astype(np.float64)
        maxs = pts.max(axis=0).astype(np.float64)
        self.target = 0.5 * (mins + maxs)
        span = float(np.linalg.norm(maxs - mins))
        self.distance = max(1.5, span * 0.95)
        self.yaw = math.radians(-45.0)
        self.pitch = math.radians(32.0)
        self.mark_dirty()

    def mark_dirty(self) -> None:
        self._frame_dirty = True
        self.update()

    # ------------------------------------------------------------------
    # 3D Camera Math & Vectorized Projection
    # ------------------------------------------------------------------
    def _camera_basis(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        cy, sy = math.cos(self.yaw), math.sin(self.yaw)
        cp, sp = math.cos(self.pitch), math.sin(self.pitch)
        dir_to_cam = np.array([cp * cy, cp * sy, sp], dtype=np.float64)
        cam_pos = self.target + dir_to_cam * self.distance
        forward = -dir_to_cam
        world_up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        right = np.cross(forward, world_up)
        rn = float(np.linalg.norm(right))
        if rn < 1e-6:
            right = np.array([1.0, 0.0, 0.0], dtype=np.float64)
        else:
            right /= rn
        up = np.cross(right, forward)
        return cam_pos, right, up, forward

    def project_points(
        self,
        pts: np.ndarray,
        w: int,
        h: int,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        cam_pos, right, up, forward = self._camera_basis()
        rel = pts.astype(np.float64) - cam_pos
        x_c = rel @ right
        y_c = rel @ up
        z_c = rel @ forward

        focal = (0.5 * max(w, h)) / math.tan(math.radians(self.fov_deg * 0.5))
        valid = z_c > 0.05
        inv_z = np.zeros_like(z_c)
        inv_z[valid] = focal / z_c[valid]

        u = (w * 0.5) + x_c * inv_z
        v = (h * 0.5) - y_c * inv_z
        valid &= (u >= 0.0) & (u < w) & (v >= 0.0) & (v < h)
        return u, v, z_c, valid

    def _project_single(self, pt: np.ndarray, w: int, h: int) -> Optional[QPointF]:
        cam_pos, right, up, forward = self._camera_basis()
        rel = pt.astype(np.float64) - cam_pos
        z_c = float(np.dot(rel, forward))
        if z_c <= 0.05:
            return None
        focal = (0.5 * max(w, h)) / math.tan(math.radians(self.fov_deg * 0.5))
        u = (w * 0.5) + float(np.dot(rel, right)) * (focal / z_c)
        v = (h * 0.5) - float(np.dot(rel, up)) * (focal / z_c)
        return QPointF(u, v)

    def _render_cloud_frame(self, fast_drag: bool = False) -> Optional[QPixmap]:
        w, h = max(1, self.width()), max(1, self.height())
        if self.pcd_doc is None or self.pcd_doc.num_points == 0:
            return None

        pts = self.pcd_doc.points
        n = len(pts)
        limit = self.MAX_DRAG_POINTS if fast_drag else self.MAX_STATIC_POINTS
        if n > limit:
            pts = pts[:: max(1, n // limit)]

        u, v, depth, valid = self.project_points(pts, w, h)
        bg = QColor(self._theme.canvas_3d_bg)
        rgb = np.full((h, w, 3), (bg.red(), bg.green(), bg.blue()), dtype=np.uint8)

        if np.any(valid):
            ui = u[valid].astype(np.int32)
            vi = v[valid].astype(np.int32)
            zv = pts[valid, 2]
            dv = depth[valid]

            order = np.argsort(-dv)
            ui = ui[order]
            vi = vi[order]
            zv = zv[order]

            colors = np.empty((len(zv), 3), dtype=np.uint8)
            is_light = self._theme.name == "light"
            if self._multi_layers:
                # Base muted color for points outside all slice layers
                colors[:, :] = (165, 177, 194) if is_light else (72, 82, 98)
                obs_m = np.zeros(len(zv), dtype=bool)
                # Paint non-active layers first, active layer last so active wins on overlaps
                order_idx = [i for i in range(len(self._multi_layers)) if i != self._multi_active_idx] + [
                    self._multi_active_idx
                ]
                for i in order_idx:
                    _, lz0, lz1, col_hex = self._multi_layers[i]
                    lo_i, hi_i = sorted((lz0, lz1))
                    m = (zv >= lo_i) & (zv <= hi_i)
                    if not np.any(m):
                        continue
                    qc = QColor(col_hex)
                    base_rgb = np.array([qc.red(), qc.green(), qc.blue()], dtype=np.float32)
                    span = max(0.05, hi_i - lo_i)
                    t = np.clip((zv[m] - lo_i) / span, 0.0, 1.0).astype(np.float32)
                    # Subtle brightness shading by local Z height within the layer
                    shade = (0.76 + 0.24 * t)[:, None]
                    colors[m] = np.clip(base_rgb[None, :] * shade, 0, 255).astype(np.uint8)
                    obs_m |= m
            else:
                lo_z, hi_z = sorted((self.z_min, self.z_max))
                colors[:, :] = (148, 163, 184) if is_light else (78, 90, 108)   # high points
                floor_m = zv < lo_z
                colors[floor_m] = (100, 116, 139) if is_light else (175, 188, 202)  # floor
                obs_m = (zv >= lo_z) & (zv <= hi_z)
                if np.any(obs_m):
                    span = max(0.05, hi_z - lo_z)
                    t = np.clip((zv[obs_m] - lo_z) / span, 0.0, 1.0)
                    colors[obs_m, 0] = 234 if is_light else 250
                    colors[obs_m, 1] = (88.0 + 100.0 * t).astype(np.uint8) if is_light else (105.0 + 115.0 * t).astype(np.uint8)
                    colors[obs_m, 2] = (12.0 + 30.0 * (1.0 - t)).astype(np.uint8) if is_light else (30.0 + 40.0 * (1.0 - t)).astype(np.uint8)

            rgb[vi, ui] = colors
            obs_u, obs_v, obs_c = ui[obs_m], vi[obs_m], colors[obs_m]
            if len(obs_u) > 0:
                u1 = np.minimum(w - 1, obs_u + 1)
                v1 = np.minimum(h - 1, obs_v + 1)
                rgb[obs_v, u1] = obs_c
                rgb[v1, obs_u] = obs_c

        rgb_c = np.ascontiguousarray(rgb)
        qimg = QImage(rgb_c.data, w, h, w * 3, QImage.Format_RGB888).copy()
        return QPixmap.fromImage(qimg)

    # ------------------------------------------------------------------
    # Painting
    # ------------------------------------------------------------------
    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self._frame_dirty = True

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor(self._theme.canvas_3d_bg))

        if self.pcd_doc is None or self.pcd_doc.num_points == 0:
            return

        if self._frame_dirty or self._frame_pixmap is None:
            is_moving = self._mode_drag in ("orbit", "pan")
            self._frame_pixmap = self._render_cloud_frame(fast_drag=is_moving)
            self._frame_dirty = False

        if self._frame_pixmap is not None:
            painter.drawPixmap(0, 0, self._frame_pixmap)

        self._draw_3d_guides(painter, self.width(), self.height())

    def _draw_3d_line(self, painter: QPainter, a: np.ndarray, b: np.ndarray, w: int, h: int) -> None:
        p0 = self._project_single(a, w, h)
        p1 = self._project_single(b, w, h)
        if p0 is not None and p1 is not None:
            painter.drawLine(p0, p1)

    def _draw_3d_guides(self, painter: QPainter, w: int, h: int) -> None:
        if self.pcd_doc is None:
            return
        painter.save()
        painter.setRenderHint(QPainter.Antialiasing, True)

        min_x, max_x, min_y, max_y = self.pcd_doc.xy_bounds()
        lo_z, hi_z = sorted((self.z_min, self.z_max))

        if self._multi_layers:
            for idx, (_, lz0, lz1, col_hex) in enumerate(self._multi_layers):
                is_active = idx == self._multi_active_idx
                base_col = QColor(col_hex)
                base_col.setAlpha(195 if is_active else 115)
                pen_w = 1.6 if is_active else 1.1
                for z_val in sorted((lz0, lz1)):
                    painter.setPen(QPen(base_col, pen_w, Qt.DashLine))
                    c0 = np.array([min_x, min_y, z_val])
                    c1 = np.array([max_x, min_y, z_val])
                    c2 = np.array([max_x, max_y, z_val])
                    c3 = np.array([min_x, max_y, z_val])
                    self._draw_3d_line(painter, c0, c1, w, h)
                    self._draw_3d_line(painter, c1, c2, w, h)
                    self._draw_3d_line(painter, c2, c3, w, h)
                    self._draw_3d_line(painter, c3, c0, w, h)
        elif self.show_slice_planes:
            for z_val, col in ((lo_z, QColor(249, 115, 22, 145)), (hi_z, QColor(250, 204, 21, 120))):
                painter.setPen(QPen(col, 1.3, Qt.DashLine))
                c0 = np.array([min_x, min_y, z_val])
                c1 = np.array([max_x, min_y, z_val])
                c2 = np.array([max_x, max_y, z_val])
                c3 = np.array([min_x, max_y, z_val])
                self._draw_3d_line(painter, c0, c1, w, h)
                self._draw_3d_line(painter, c1, c2, w, h)
                self._draw_3d_line(painter, c2, c3, w, h)
                self._draw_3d_line(painter, c3, c0, w, h)

        axis_len = max(0.8, min(3.0, self.distance * 0.14))
        orig = np.array([0.0, 0.0, lo_z if self.show_slice_planes else 0.0])
        for vec, col in (
            (np.array([axis_len, 0.0, 0.0]), QColor(239, 68, 68, 220)),
            (np.array([0.0, axis_len, 0.0]), QColor(34, 197, 94, 220)),
            (np.array([0.0, 0.0, axis_len]), QColor(59, 130, 246, 220)),
        ):
            painter.setPen(QPen(col, 2.0))
            self._draw_3d_line(painter, orig, orig + vec, w, h)

        if self._multi_layers:
            parts = [f"{n}[{z0:+.1f}~{z1:+.1f}m]" for n, z0, z1, _ in self._multi_layers]
            legend = "3D 多层 | " + " · ".join(parts)
        elif self.show_slice_planes:
            legend = f"3D 检视 | 橙: 障碍 [{lo_z:+.2f}~{hi_z:+.2f}m] · 灰: 地面"
        else:
            legend = "3D 检视 | 2.5D 高程坡度模式"
        self._draw_pill(painter, QPointF(10, 10), legend)
        painter.restore()

    def _draw_pill(self, painter: QPainter, top_left: QPointF, text: str) -> None:
        fm = QFontMetrics(painter.font())
        rect = fm.boundingRect(text)
        box = QRectF(top_left.x(), top_left.y(), rect.width() + 14, rect.height() + 8)
        painter.setPen(Qt.NoPen)
        painter.setBrush(QColor(15, 23, 42, 205))
        painter.drawRoundedRect(box, 5, 5)
        painter.setPen(QColor(226, 232, 240))
        painter.drawText(box, Qt.AlignCenter, text)

    # ------------------------------------------------------------------
    # Mouse & Keyboard (Pure 3D Orbit / Pan / Zoom)
    # ------------------------------------------------------------------
    def wheelEvent(self, event: QWheelEvent) -> None:
        if self.pcd_doc is None:
            return
        delta = event.angleDelta().y()
        if delta == 0:
            return
        factor = 0.86 if delta > 0 else (1.0 / 0.86)
        self.distance = max(0.5, min(300.0, self.distance * factor))
        self.mark_dirty()

    def keyPressEvent(self, event) -> None:
        if event.key() == Qt.Key_Space:
            self._space_held = True
        else:
            super().keyPressEvent(event)

    def keyReleaseEvent(self, event) -> None:
        if event.key() == Qt.Key_Space:
            self._space_held = False
        else:
            super().keyReleaseEvent(event)

    def mousePressEvent(self, event) -> None:
        if self.pcd_doc is None:
            return
        self._last_pos = event.pos()
        if event.button() == Qt.RightButton or (event.button() == Qt.LeftButton and self._space_held):
            self._mode_drag = "pan"
            self.setCursor(Qt.ClosedHandCursor)
        elif event.button() in (Qt.LeftButton, Qt.MiddleButton):
            self._mode_drag = "orbit"
            self.setCursor(Qt.ClosedHandCursor)

    def mouseMoveEvent(self, event) -> None:
        if self.pcd_doc is None or self._mode_drag is None:
            return
        pos = event.pos()
        dx = pos.x() - self._last_pos.x()
        dy = pos.y() - self._last_pos.y()
        self._last_pos = pos

        if self._mode_drag == "orbit":
            self.yaw -= dx * 0.008
            self.pitch = max(math.radians(-85.0), min(math.radians(89.0), self.pitch + dy * 0.008))
            self.mark_dirty()
        elif self._mode_drag == "pan":
            _, right, up, _ = self._camera_basis()
            scale = self.distance * 0.0018
            self.target = self.target - right * (dx * scale) + up * (dy * scale)
            self.mark_dirty()

    def mouseReleaseEvent(self, event) -> None:
        if self._mode_drag is not None:
            self._mode_drag = None
            self.setCursor(Qt.OpenHandCursor)
            self.mark_dirty()
