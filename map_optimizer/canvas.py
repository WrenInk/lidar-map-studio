"""Crisp pixel-editing PyQt5 canvas with brush, rect, flood-fill, ruler, inflation & hold-compare."""

from __future__ import annotations

import math
from typing import Optional, Tuple

import cv2
import numpy as np
from PyQt5.QtCore import QPoint, QPointF, QRectF, Qt, pyqtSignal
from PyQt5.QtGui import QColor, QFontMetrics, QImage, QPainter, QPen, QPixmap, QWheelEvent
from PyQt5.QtWidgets import QWidget

from .map_model import (
    CELL_FREE,
    CELL_OCCUPIED,
    CELL_UNKNOWN,
    MapDocument,
    brush_offsets,
    compute_clearance_map,
    flood_fill,
    paint_brush,
    paint_rect,
    paint_stroke,
    project_pcd_to_grid,
)


class MapCanvas(QWidget):
    """Nearest-neighbor pixel canvas: left-click uses active tool, right/middle/space pans, wheel zooms."""

    documentChanged = pyqtSignal(str)
    # col, row, wx, wy, cell_value, pcd_z_min (nan if none), pcd_z_max (nan if none)
    cursorMoved = pyqtSignal(int, int, float, float, int, float, float)
    measureUpdated = pyqtSignal(str)

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.StrongFocus)
        self.setCursor(Qt.CrossCursor)
        self.setMinimumSize(400, 320)

        self.doc: Optional[MapDocument] = None
        self.zoom: float = 3.0
        self.pan_x: float = 20.0
        self.pan_y: float = 20.0

        # Active tool & brush settings
        self.tool: str = "brush"          # "brush" | "rect" | "fill" | "measure"
        self.paint_value: np.int8 = CELL_FREE
        self.brush_size: int = 3
        self.brush_shape: str = "square"  # "square" | "circle"

        # Preview overlays (non-destructive)
        self.show_original: bool = False
        self.show_inflation: bool = False
        self.robot_radius: float = 0.365
        self.inflation_radius: float = 0.60

        # Read-only 3D PCD reference overlay state (never modifies source .pcd)
        self._pcd_points: Optional[np.ndarray] = None
        self.show_pcd: bool = False
        self.pcd_full_z_min: float = -0.20
        self.pcd_full_z_max: float = 1.60
        self.pcd_z_min: float = -0.20
        self.pcd_z_max: float = 1.60
        self.pcd_opacity: float = 0.55
        self._pcd_mask: Optional[np.ndarray] = None
        self._pcd_rgb: Optional[np.ndarray] = None
        self._pcd_full_zmin: Optional[np.ndarray] = None
        self._pcd_full_zmax: Optional[np.ndarray] = None

        # Cached pixmaps so press-and-hold original compare swaps instantaneously (<1ms)
        self._pixmap_current: Optional[QPixmap] = None
        self._pixmap_original: Optional[QPixmap] = None

        # Interaction state
        self._is_panning: bool = False
        self._pan_start_pos: QPoint = QPoint()
        self._pan_start_offset: Tuple[float, float] = (0.0, 0.0)
        self._space_held: bool = False

        self._is_painting: bool = False
        self._stroke_before: Optional[np.ndarray] = None
        self._last_px: Optional[Tuple[int, int]] = None
        self._hover_px: Optional[Tuple[int, int]] = None

        self._drag_start_px: Optional[Tuple[int, int]] = None
        self._drag_cur_px: Optional[Tuple[int, int]] = None
        self._is_shift_line: bool = False
        # Keep the last ruler segment visible after mouse release for comfortable reading
        self._measure_line: Optional[Tuple[Tuple[int, int], Tuple[int, int]]] = None

    def set_document(self, doc: Optional[MapDocument], fit: bool = True) -> None:
        self.doc = doc
        self._is_painting = False
        self._stroke_before = None
        self._last_px = None
        self._drag_start_px = None
        self._drag_cur_px = None
        self._is_shift_line = False
        self._measure_line = None
        self._rebuild_pcd_projection(rebuild_full_bounds=True)
        self.refresh_pixmaps(rebuild_original=True)
        if fit and doc is not None:
            self.fit_to_view()
        self.update()

    def set_pcd_points(self, points: Optional[np.ndarray]) -> None:
        """Attach read-only 3D point cloud points for visual reference."""
        self._pcd_points = points
        if points is not None and len(points) > 0:
            z0 = float(points[:, 2].min())
            z1 = float(points[:, 2].max())
            if z1 - z0 < 0.05:
                z1 = z0 + 0.05
            self.pcd_full_z_min = z0
            self.pcd_full_z_max = z1
            self.pcd_z_min = z0
            self.pcd_z_max = z1
        self._rebuild_pcd_projection(rebuild_full_bounds=True)
        self.refresh_pixmaps(rebuild_original=True)
        self.update()

    def set_pcd_overlay(
        self,
        *,
        enabled: Optional[bool] = None,
        z_min: Optional[float] = None,
        z_max: Optional[float] = None,
        opacity: Optional[float] = None,
    ) -> None:
        reproject = False
        rerender = False
        if enabled is not None and bool(enabled) != self.show_pcd:
            self.show_pcd = bool(enabled)
            if self.show_pcd and self.show_inflation:
                self.show_inflation = False
            rerender = True
        if z_min is not None and abs(float(z_min) - self.pcd_z_min) > 1e-6:
            self.pcd_z_min = float(z_min)
            reproject = True
        if z_max is not None and abs(float(z_max) - self.pcd_z_max) > 1e-6:
            self.pcd_z_max = float(z_max)
            reproject = True
        if opacity is not None and abs(float(opacity) - self.pcd_opacity) > 1e-6:
            self.pcd_opacity = max(0.05, min(1.0, float(opacity)))
            rerender = True
        if reproject:
            self._rebuild_pcd_projection(rebuild_full_bounds=False)
            rerender = True
        if rerender:
            self.refresh_pixmaps(rebuild_original=True)
            self.update()

    def _rebuild_pcd_projection(self, rebuild_full_bounds: bool = False) -> None:
        if self.doc is None or self._pcd_points is None or len(self._pcd_points) == 0:
            self._pcd_mask = None
            self._pcd_rgb = None
            self._pcd_full_zmin = None
            self._pcd_full_zmax = None
            return

        h, w = self.doc.height, self.doc.width
        res = self.doc.metadata.resolution
        origin = self.doc.metadata.origin

        if rebuild_full_bounds or self._pcd_full_zmin is None:
            _, self._pcd_full_zmin, self._pcd_full_zmax = project_pcd_to_grid(
                self._pcd_points, h, w, res, origin
            )

        z0, z1 = min(self.pcd_z_min, self.pcd_z_max), max(self.pcd_z_min, self.pcd_z_max)
        mask, _, zmax = project_pcd_to_grid(
            self._pcd_points, h, w, res, origin, z_min=z0, z_max=z1
        )
        self._pcd_mask = mask
        if not np.any(mask):
            self._pcd_rgb = None
            return

        # Color by the full point-cloud [full_z_min, full_z_max] so every color on the 2D map
        # stays 1-to-1 matched to the vertical Turbo colorbar even while slicing [z0, z1].
        c_min = self.pcd_full_z_min
        c_span = max(0.05, self.pcd_full_z_max - self.pcd_full_z_min)
        norm = np.zeros((h, w), dtype=np.uint8)
        scaled = np.clip((zmax[mask] - c_min) / c_span, 0.0, 1.0)
        norm[mask] = (scaled * 255.0).astype(np.uint8)
        bgr = cv2.applyColorMap(norm, cv2.COLORMAP_TURBO)
        self._pcd_rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

    def set_tool(self, tool: str) -> None:
        self.tool = tool
        self._drag_start_px = None
        self._drag_cur_px = None
        self._is_shift_line = False
        if tool != "measure":
            self._measure_line = None
        self.update()

    def set_paint_value(self, value: np.int8) -> None:
        self.paint_value = np.int8(value)
        self.update()

    def set_brush_size(self, size: int) -> None:
        self.brush_size = max(1, min(31, int(size)))
        self.update()

    def set_brush_shape(self, shape: str) -> None:
        self.brush_shape = shape
        self.update()

    def set_show_original(self, show: bool) -> None:
        flag = bool(show)
        if flag != self.show_original:
            self.show_original = flag
            self.update()

    def set_inflation_preview(
        self,
        *,
        enabled: Optional[bool] = None,
        robot_radius: Optional[float] = None,
        inflation_radius: Optional[float] = None,
    ) -> None:
        changed = False
        if enabled is not None and bool(enabled) != self.show_inflation:
            self.show_inflation = bool(enabled)
            if self.show_inflation and self.show_pcd:
                self.show_pcd = False
            changed = True
        if robot_radius is not None and abs(float(robot_radius) - self.robot_radius) > 1e-6:
            self.robot_radius = float(robot_radius)
            changed = True
        if inflation_radius is not None and abs(float(inflation_radius) - self.inflation_radius) > 1e-6:
            self.inflation_radius = float(inflation_radius)
            changed = True
        if changed:
            self.refresh_pixmaps(rebuild_original=True)
            self.update()

    def fit_to_view(self) -> None:
        if self.doc is None:
            return
        margin = 24.0
        avail_w = max(80.0, self.width() - 2 * margin)
        avail_h = max(80.0, self.height() - 2 * margin)
        self.zoom = max(0.5, min(32.0, min(avail_w / self.doc.width, avail_h / self.doc.height)))
        self.pan_x = (self.width() - self.doc.width * self.zoom) * 0.5
        self.pan_y = (self.height() - self.doc.height * self.zoom) * 0.5
        self.update()

    def _render_grid_pixmap(self, grid: np.ndarray, fast_drag: bool = False) -> QPixmap:
        assert self.doc is not None
        h, w = grid.shape
        rgb = np.empty((h, w, 3), dtype=np.uint8)
        rgb[:, :] = (185, 185, 185)               # 灰：未探索
        rgb[grid == CELL_FREE] = (255, 255, 255)  # 白：可通行
        rgb[grid == CELL_OCCUPIED] = (20, 20, 20) # 黑：不可通行

        if self.show_inflation and not (fast_drag and h * w > 640_000):
            clr = compute_clearance_map(grid, self.doc.metadata.resolution)
            free_mask = grid == CELL_FREE
            lethal = free_mask & (clr < self.robot_radius)
            inflated = free_mask & (clr >= self.robot_radius) & (clr < self.inflation_radius)
            rgb[inflated] = (255, 232, 165)  # 柔和浅黄：膨胀代价区
            rgb[lethal] = (244, 152, 144)    # 浅珊瑚红：机器人半径禁入区

        if self.show_pcd and self._pcd_mask is not None and self._pcd_rgb is not None:
            m = self._pcd_mask
            alpha = self.pcd_opacity
            blended = (
                rgb[m].astype(np.float32) * (1.0 - alpha)
                + self._pcd_rgb[m].astype(np.float32) * alpha
            )
            rgb[m] = np.clip(blended, 0, 255).astype(np.uint8)

        rgb_c = np.ascontiguousarray(rgb)
        qimg = QImage(rgb_c.data, w, h, w * 3, QImage.Format_RGB888).copy()
        return QPixmap.fromImage(qimg)

    def refresh_pixmaps(self, rebuild_original: bool = False, fast_drag: bool = False) -> None:
        if self.doc is None:
            self._pixmap_current = None
            self._pixmap_original = None
            return
        self._pixmap_current = self._render_grid_pixmap(self.doc.grid, fast_drag=fast_drag)
        if rebuild_original or self._pixmap_original is None:
            self._pixmap_original = self._render_grid_pixmap(self.doc.original_grid, fast_drag=False)

    def widget_to_pixel(self, pos: QPointF) -> Tuple[int, int]:
        col = int(math.floor((pos.x() - self.pan_x) / self.zoom))
        row = int(math.floor((pos.y() - self.pan_y) / self.zoom))
        return col, row

    def pixel_to_widget(self, col: float, row: float) -> QPointF:
        return QPointF(self.pan_x + col * self.zoom, self.pan_y + row * self.zoom)

    # ------------------------------------------------------------------
    # Rendering
    # ------------------------------------------------------------------
    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor(42, 46, 54))

        pix = self._pixmap_original if self.show_original else self._pixmap_current
        if self.doc is None or pix is None:
            painter.setPen(QColor(175, 182, 192))
            painter.drawText(
                self.rect(),
                Qt.AlignCenter,
                "点击左上角“打开地图”导入 .yaml 或 .pgm 栅格图",
            )
            return

        target = QRectF(
            self.pan_x,
            self.pan_y,
            self.doc.width * self.zoom,
            self.doc.height * self.zoom,
        )
        painter.setRenderHint(QPainter.SmoothPixmapTransform, False)
        painter.drawPixmap(target, pix, QRectF(0, 0, self.doc.width, self.doc.height))

        # Distinct border around map image (amber when viewing original, sky-blue normally)
        border_col = QColor(251, 191, 36, 220) if self.show_original else QColor(96, 165, 250, 180)
        painter.setPen(QPen(border_col, 2.0 if self.show_original else 1.5))
        painter.drawRect(target)

        # Auto pixel grid when zoomed in enough for single-pixel tweaking
        if self.zoom >= 6.0:
            self._draw_pixel_grid(painter)

        # Tool previews (hidden while holding original compare so vision stays clean)
        if not self.show_original:
            self._draw_tool_previews(painter)
        else:
            self._draw_pill_label(painter, QPointF(16, 16), "正在对比原图（松开恢复当前）", QColor(217, 119, 6))

    def _draw_pixel_grid(self, painter: QPainter) -> None:
        assert self.doc is not None
        alpha = 45 if self.zoom < 12.0 else 75
        painter.setPen(QPen(QColor(100, 116, 139, alpha), 1))
        c0 = max(0, int(math.floor(-self.pan_x / self.zoom)))
        c1 = min(self.doc.width, int(math.ceil((self.width() - self.pan_x) / self.zoom)))
        r0 = max(0, int(math.floor(-self.pan_y / self.zoom)))
        r1 = min(self.doc.height, int(math.ceil((self.height() - self.pan_y) / self.zoom)))

        y_top = self.pan_y + r0 * self.zoom
        y_bot = self.pan_y + r1 * self.zoom
        for c in range(c0, c1 + 1):
            x = self.pan_x + c * self.zoom
            painter.drawLine(QPointF(x, y_top), QPointF(x, y_bot))

        x_left = self.pan_x + c0 * self.zoom
        x_right = self.pan_x + c1 * self.zoom
        for r in range(r0, r1 + 1):
            y = self.pan_y + r * self.zoom
            painter.drawLine(QPointF(x_left, y), QPointF(x_right, y))

    def _draw_pill_label(
        self,
        painter: QPainter,
        top_left: QPointF,
        text: str,
        bg_color: QColor = QColor(15, 23, 42, 215),
    ) -> None:
        fm = QFontMetrics(painter.font())
        rect = fm.boundingRect(text)
        pad_x, pad_y = 8, 4
        box = QRectF(
            top_left.x(),
            top_left.y(),
            rect.width() + 2 * pad_x,
            rect.height() + 2 * pad_y,
        )
        painter.setPen(Qt.NoPen)
        painter.setBrush(bg_color)
        painter.drawRoundedRect(box, 5, 5)
        painter.setPen(QColor(255, 255, 255))
        painter.drawText(box, Qt.AlignCenter, text)

    def _draw_tool_previews(self, painter: QPainter) -> None:
        assert self.doc is not None

        # Brush exact pixel footprint under cursor
        if self.tool == "brush" and self._hover_px is not None and not self._is_shift_line:
            self._draw_brush_preview(painter, *self._hover_px)

        # Shift + Brush straight-line live preview
        if self._is_shift_line and self._drag_start_px is not None and self._drag_cur_px is not None:
            c0, r0 = self._drag_start_px
            c1, r1 = self._drag_cur_px
            p0 = self.pixel_to_widget(c0 + 0.5, r0 + 0.5)
            p1 = self.pixel_to_widget(c1 + 0.5, r1 + 0.5)
            pen_w = max(2.0, self.brush_size * self.zoom)
            painter.setPen(QPen(QColor(56, 189, 248, 120), pen_w, Qt.SolidLine, Qt.FlatCap))
            painter.drawLine(p0, p1)
            painter.setPen(QPen(QColor(56, 189, 248), 1.8, Qt.DashLine))
            painter.drawLine(p0, p1)
            dist_px = math.hypot(c1 - c0, r1 - r0)
            dist_m = dist_px * self.doc.metadata.resolution
            mid = QPointF((p0.x() + p1.x()) * 0.5 + 8.0, (p0.y() + p1.y()) * 0.5 - 24.0)
            self._draw_pill_label(painter, mid, f"直线 {dist_m:.2f}m ({dist_px:.0f}px)")

        # Single-cell highlight for flood fill target
        if self.tool == "fill" and self._hover_px is not None:
            hc, hr = self._hover_px
            if 0 <= hc < self.doc.width and 0 <= hr < self.doc.height:
                painter.setBrush(Qt.NoBrush)
                painter.setPen(QPen(QColor(56, 189, 248), 2.0))
                painter.drawRect(
                    QRectF(self.pan_x + hc * self.zoom, self.pan_y + hr * self.zoom, self.zoom, self.zoom)
                )

        # Rectangle drag preview
        if self.tool == "rect" and self._drag_start_px is not None and self._drag_cur_px is not None:
            c0, r0 = self._drag_start_px
            c1, r1 = self._drag_cur_px
            x0, x1 = sorted((c0, c1))
            y0, y1 = sorted((r0, r1))
            x0c, x1c = max(0, x0), min(self.doc.width - 1, x1)
            y0c, y1c = max(0, y0), min(self.doc.height - 1, y1)
            if x0c <= x1c and y0c <= y1c:
                rect = QRectF(
                    self.pixel_to_widget(x0c, y0c),
                    self.pixel_to_widget(x1c + 1, y1c + 1),
                )
                painter.setBrush(QColor(56, 189, 248, 55))
                painter.setPen(QPen(QColor(56, 189, 248), 2.0, Qt.DashLine))
                painter.drawRect(rect)
                w_px, h_px = x1c - x0c + 1, y1c - y0c + 1
                res = self.doc.metadata.resolution
                self._draw_pill_label(
                    painter,
                    QPointF(rect.left(), max(8.0, rect.top() - 28.0)),
                    f"{w_px}×{h_px} px ({w_px * res:.2f}×{h_px * res:.2f} m)",
                )

        # Ruler measurement line (live during drag OR persistent after release)
        seg = None
        if self.tool == "measure":
            if self._drag_start_px is not None and self._drag_cur_px is not None:
                seg = (self._drag_start_px, self._drag_cur_px)
            elif self._measure_line is not None:
                seg = self._measure_line

        if seg is not None:
            (c0, r0), (c1, r1) = seg
            p0 = self.pixel_to_widget(c0 + 0.5, r0 + 0.5)
            p1 = self.pixel_to_widget(c1 + 0.5, r1 + 0.5)
            painter.setPen(QPen(QColor(250, 204, 21), 2.2))
            painter.drawLine(p0, p1)
            painter.setBrush(QColor(250, 204, 21))
            painter.drawEllipse(p0, 4.0, 4.0)
            painter.drawEllipse(p1, 4.0, 4.0)
            dist_px = math.hypot(c1 - c0, r1 - r0)
            dist_m = dist_px * self.doc.metadata.resolution
            mid = QPointF((p0.x() + p1.x()) * 0.5 + 8.0, (p0.y() + p1.y()) * 0.5 - 26.0)
            self._draw_pill_label(painter, mid, f"{dist_m:.3f} m ({dist_px:.1f} px)")

    def _draw_brush_preview(self, painter: QPainter, col: int, row: int) -> None:
        assert self.doc is not None
        if not (0 <= col < self.doc.width and 0 <= row < self.doc.height):
            return
        pen_color = QColor(56, 189, 248)
        fill_color = {
            int(CELL_OCCUPIED): QColor(20, 20, 20, 110),
            int(CELL_UNKNOWN): QColor(185, 185, 185, 130),
            int(CELL_FREE): QColor(255, 255, 255, 130),
        }.get(int(self.paint_value), QColor(56, 189, 248, 80))

        dy, dx = brush_offsets(self.brush_size, self.brush_shape)
        if self.brush_size <= 9:
            painter.setPen(Qt.NoPen)
            painter.setBrush(fill_color)
            for oy, ox in zip(dy, dx):
                r, c = row + int(oy), col + int(ox)
                if 0 <= r < self.doc.height and 0 <= c < self.doc.width:
                    painter.drawRect(
                        QRectF(
                            self.pan_x + c * self.zoom,
                            self.pan_y + r * self.zoom,
                            self.zoom,
                            self.zoom,
                        )
                    )

        r_min = max(0, row + int(dy.min()))
        r_max = min(self.doc.height - 1, row + int(dy.max()))
        c_min = max(0, col + int(dx.min()))
        c_max = min(self.doc.width - 1, col + int(dx.max()))
        outline = QRectF(
            self.pan_x + c_min * self.zoom,
            self.pan_y + r_min * self.zoom,
            (c_max - c_min + 1) * self.zoom,
            (r_max - r_min + 1) * self.zoom,
        )
        painter.setBrush(Qt.NoBrush)
        painter.setPen(QPen(pen_color, 1.8))
        if self.brush_shape == "circle" and self.brush_size >= 3:
            painter.drawEllipse(outline)
        else:
            painter.drawRect(outline)

    # ------------------------------------------------------------------
    # Mouse & Keyboard Interaction
    # ------------------------------------------------------------------
    def wheelEvent(self, event: QWheelEvent) -> None:
        if self.doc is None:
            return
        delta = event.angleDelta().y()
        if delta == 0:
            return
        factor = 1.20 if delta > 0 else (1.0 / 1.20)
        new_zoom = max(0.5, min(40.0, self.zoom * factor))
        pos = event.pos()
        img_x = (pos.x() - self.pan_x) / self.zoom
        img_y = (pos.y() - self.pan_y) / self.zoom
        self.zoom = new_zoom
        self.pan_x = pos.x() - img_x * self.zoom
        self.pan_y = pos.y() - img_y * self.zoom
        self.update()

    def keyPressEvent(self, event) -> None:
        if event.key() == Qt.Key_Space:
            self._space_held = True
            self.setCursor(Qt.OpenHandCursor)
        elif event.key() == Qt.Key_Escape and self.tool == "measure":
            self._measure_line = None
            self.measureUpdated.emit("")
            self.update()
        else:
            super().keyPressEvent(event)

    def keyReleaseEvent(self, event) -> None:
        if event.key() == Qt.Key_Space:
            self._space_held = False
            if not self._is_panning:
                self.setCursor(Qt.CrossCursor)
        else:
            super().keyReleaseEvent(event)

    def mousePressEvent(self, event) -> None:
        if self.doc is None:
            return
        # Right button, Middle button, or Space + Left -> Pan
        if event.button() in (Qt.RightButton, Qt.MiddleButton) or (
            event.button() == Qt.LeftButton and self._space_held
        ):
            self._is_panning = True
            self._pan_start_pos = event.pos()
            self._pan_start_offset = (self.pan_x, self.pan_y)
            self.setCursor(Qt.ClosedHandCursor)
            return

        if event.button() != Qt.LeftButton or self.show_original:
            return

        c, r = self.widget_to_pixel(QPointF(event.pos()))

        if self.tool == "brush":
            if event.modifiers() & Qt.ShiftModifier:
                self._is_shift_line = True
                self._drag_start_px = (c, r)
                self._drag_cur_px = (c, r)
                self.update()
            else:
                self._is_painting = True
                self._stroke_before = self.doc.grid.copy()
                self._last_px = (c, r)
                paint_brush(self.doc.grid, c, r, self.brush_size, self.paint_value, shape=self.brush_shape)
                self.refresh_pixmaps(fast_drag=True)
                self.update()
        elif self.tool == "fill":
            before = self.doc.grid.copy()
            cnt = flood_fill(self.doc.grid, c, r, self.paint_value, connectivity=4)
            if cnt > 0 and self.doc.commit_change(before):
                self.refresh_pixmaps()
                self.update()
                self.documentChanged.emit(f"区域填充: 修改 {cnt} 像素")
        elif self.tool in ("rect", "measure"):
            self._drag_start_px = (c, r)
            self._drag_cur_px = (c, r)
            if self.tool == "measure":
                self._measure_line = None
            self.update()

    def mouseMoveEvent(self, event) -> None:
        if self.doc is None:
            return
        if self._is_panning:
            delta = event.pos() - self._pan_start_pos
            self.pan_x = self._pan_start_offset[0] + delta.x()
            self.pan_y = self._pan_start_offset[1] + delta.y()
            self.update()
            return

        c, r = self.widget_to_pixel(QPointF(event.pos()))
        self._hover_px = (c, r)

        if 0 <= c < self.doc.width and 0 <= r < self.doc.height:
            wx, wy = self.doc.pixel_to_world(c, r)
            grid_shown = self.doc.original_grid if self.show_original else self.doc.grid
            zmin_v = (
                float(self._pcd_full_zmin[r, c])
                if self._pcd_full_zmin is not None
                else float("nan")
            )
            zmax_v = (
                float(self._pcd_full_zmax[r, c])
                if self._pcd_full_zmax is not None
                else float("nan")
            )
            self.cursorMoved.emit(c, r, wx, wy, int(grid_shown[r, c]), zmin_v, zmax_v)

        if self._is_painting and self._last_px is not None:
            lc, lr = self._last_px
            paint_stroke(
                self.doc.grid,
                lc,
                lr,
                c,
                r,
                self.brush_size,
                self.paint_value,
                shape=self.brush_shape,
            )
            self._last_px = (c, r)
            self.refresh_pixmaps(fast_drag=True)
        elif self._drag_start_px is not None:
            self._drag_cur_px = (c, r)
            if self.tool == "measure":
                c0, r0 = self._drag_start_px
                dist_px = math.hypot(c - c0, r - r0)
                dist_m = dist_px * self.doc.metadata.resolution
                self.measureUpdated.emit(f"测距: {dist_m:.3f} m ({dist_px:.1f} px)")
        self.update()

    def mouseReleaseEvent(self, event) -> None:
        if self.doc is None:
            return
        if self._is_panning and event.button() in (Qt.RightButton, Qt.MiddleButton, Qt.LeftButton):
            self._is_panning = False
            self.setCursor(Qt.OpenHandCursor if self._space_held else Qt.CrossCursor)
            return

        if event.button() != Qt.LeftButton:
            return

        if self._is_painting:
            self._is_painting = False
            changed = self._stroke_before is not None and self.doc.commit_change(self._stroke_before)
            self._stroke_before = None
            self._last_px = None
            self.refresh_pixmaps(fast_drag=False)
            self.update()
            if changed:
                self.documentChanged.emit("画笔已修改（未保存）")
            return

        if self._drag_start_px is not None and self._drag_cur_px is not None:
            c0, r0 = self._drag_start_px
            c1, r1 = self._drag_cur_px
            was_shift_line = self._is_shift_line
            self._drag_start_px = None
            self._drag_cur_px = None
            self._is_shift_line = False

            if was_shift_line:
                before = self.doc.grid.copy()
                paint_stroke(
                    self.doc.grid,
                    c0,
                    r0,
                    c1,
                    r1,
                    self.brush_size,
                    self.paint_value,
                    shape=self.brush_shape,
                )
                if self.doc.commit_change(before):
                    self.refresh_pixmaps()
                    self.documentChanged.emit("画笔直线已绘制（未保存）")
            elif self.tool == "rect":
                before = self.doc.grid.copy()
                cnt = paint_rect(self.doc.grid, c0, r0, c1, r1, self.paint_value)
                if cnt > 0 and self.doc.commit_change(before):
                    self.refresh_pixmaps()
                    self.documentChanged.emit(f"矩形填充: 修改 {cnt} 像素")
            elif self.tool == "measure":
                self._measure_line = ((c0, r0), (c1, r1))
                dist_px = math.hypot(c1 - c0, r1 - r0)
                dist_m = dist_px * self.doc.metadata.resolution
                self.measureUpdated.emit(f"测距: {dist_m:.3f} m ({dist_px:.1f} px)")
            self.update()

    def leaveEvent(self, event) -> None:
        self._hover_px = None
        self.update()
        super().leaveEvent(event)
