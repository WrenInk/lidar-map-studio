"""Crisp pixel-editing PyQt5 canvas with brush, rect, flood-fill, ruler, inflation & hold-compare."""

from __future__ import annotations

import math
from typing import List, Optional, Tuple

import cv2
import numpy as np
from PyQt5.QtCore import QPoint, QPointF, QRectF, QSize, Qt, pyqtSignal
from PyQt5.QtGui import QColor, QFontMetrics, QImage, QPainter, QPen, QPixmap, QPolygonF, QWheelEvent
from PyQt5.QtWidgets import QLabel, QPushButton, QVBoxLayout, QWidget

from .icons import make_icon

from .annotation_model import (
    AnnotationDocument,
    paint_mask_brush,
    paint_mask_rect,
    paint_mask_stroke,
    pixel_drag_to_world_yaw,
    pixel_float_to_world,
    screen_up_yaw,
    world_to_pixel_float,
    world_yaw_to_screen_dir,
)
from .map_model import (
    CELL_FREE,
    CELL_OCCUPIED,
    CELL_UNKNOWN,
    MapDocument,
    brush_offsets,
    compute_clearance_map,
    flood_fill,
    paint_brush,
    paint_polygon,
    paint_rect,
    paint_stroke,
    project_pcd_to_grid,
    restore_brush,
    restore_stroke,
)
from .pcd_model import (
    PcdDocument,
    crop_points_to_world_rect,
    delete_points_in_world_circle,
    delete_points_in_world_rect,
)


class MapCanvas(QWidget):
    """Nearest-neighbor pixel canvas: left-click uses active tool, right/middle/space pans, wheel zooms."""

    documentChanged = pyqtSignal(str)
    annotationsChanged = pyqtSignal(str)
    pcdChanged = pyqtSignal(str)
    goalSelectedChanged = pyqtSignal(int)
    openMapRequested = pyqtSignal()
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
        self.tool: str = "brush"          # "brush" | "rect" | "polygon" | "fill" | "restore" | "measure"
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
        self._poly_vertices: List[Tuple[int, int]] = []
        # Keep the last ruler segment visible after mouse release for comfortable reading
        self._measure_line: Optional[Tuple[Tuple[int, int], Tuple[int, int]]] = None

        # Stage & non-destructive annotation state
        self.stage: str = "grid_edit"  # "pcd_opt" | "grid_edit" | "annotate"
        self.annotation_doc: Optional[AnnotationDocument] = None

        # Stage 1: Editable PCD top-down preview state
        self.pcd_doc: Optional[PcdDocument] = None
        self.pcd_opt_tool: str = "rect_del"  # "rect_del" | "brush_del" | "crop"
        self.pcd_opt_brush_radius: float = 0.30
        self.pcd_opt_z_min: float = 0.10
        self.pcd_opt_z_max: float = 1.20
        self.pcd_opt_res: float = 0.05
        self.pcd_opt_min_pts: int = 2
        self._pcd_view_origin: Tuple[float, float] = (0.0, 0.0)
        self._pcd_view_size: Tuple[int, int] = (0, 0)  # (width, height)
        self._pixmap_pcd_opt: Optional[QPixmap] = None
        self._pcd_before_pts: Optional[np.ndarray] = None
        self._pcd_drag_start_w: Optional[Tuple[float, float]] = None
        self._pcd_drag_cur_w: Optional[Tuple[float, float]] = None
        self.ann_tool: str = "goal"          # "goal" | "keepout" | "speed" | "eraser"
        self.ann_draw_mode: str = "brush"    # "brush" | "rect"
        self.ann_brush_size: int = 5
        self.ann_speed_percent: int = 50
        self.show_goals: bool = True
        self.show_keepout: bool = True
        self.show_speed: bool = True
        self.ann_show_inflation: bool = False
        self.selected_goal_idx: int = -1
        self._hover_goal_idx: int = -1
        self._ann_before_snap = None
        self._goal_drag_start_px: Optional[Tuple[float, float]] = None
        self._goal_drag_cur_px: Optional[Tuple[float, float]] = None

        # Centered empty-state open button (replaces plain text hint when no map is loaded)
        empty_lay = QVBoxLayout(self)
        empty_lay.setAlignment(Qt.AlignCenter)
        self._empty_box = QWidget(self)
        self._empty_box.setObjectName("transparentBox")
        eb_lay = QVBoxLayout(self._empty_box)
        eb_lay.setAlignment(Qt.AlignCenter)
        eb_lay.setSpacing(8)
        self.btn_open_empty = QPushButton("选择地图文件 (.yaml / .pgm)")
        self.btn_open_empty.setObjectName("emptyOpenBtn")
        self.btn_open_empty.setIcon(make_icon("open", color="#ffffff", size=20))
        self.btn_open_empty.setIconSize(QSize(20, 20))
        self.btn_open_empty.setCursor(Qt.PointingHandCursor)
        self.btn_open_empty.setFixedHeight(42)
        self.btn_open_empty.clicked.connect(self.openMapRequested.emit)
        eb_lay.addWidget(self.btn_open_empty)
        lbl_drop = QLabel("或直接将 .yaml / .pgm / .pcd 拖入窗口")
        lbl_drop.setObjectName("mutedInfo")
        lbl_drop.setAlignment(Qt.AlignCenter)
        eb_lay.addWidget(lbl_drop)
        empty_lay.addWidget(self._empty_box)
        self._canvas_bg = QColor("#262b33")

    def set_theme_bg(self, hex_color: str) -> None:
        self._canvas_bg = QColor(hex_color)
        self.update()

    def set_document(self, doc: Optional[MapDocument], fit: bool = True) -> None:
        self.doc = doc
        self._is_painting = False
        self._stroke_before = None
        self._last_px = None
        self._drag_start_px = None
        self._drag_cur_px = None
        self._is_shift_line = False
        self._poly_vertices = []
        self._measure_line = None
        self._empty_box.setVisible(doc is None)
        self._rebuild_pcd_projection(rebuild_full_bounds=True)
        self.refresh_pixmaps(rebuild_original=True)
        if fit and doc is not None:
            self.fit_to_view()
        self.update()

    def refresh_after_geometry_change(self, fit: bool = True) -> None:
        """Refresh pixmaps and PCD projection after grid resize/crop or origin change."""
        self._is_painting = False
        self._stroke_before = None
        self._last_px = None
        self._drag_start_px = None
        self._drag_cur_px = None
        self._is_shift_line = False
        self._poly_vertices = []
        self._measure_line = None
        self._rebuild_pcd_projection(rebuild_full_bounds=True)
        self.refresh_pixmaps(rebuild_original=True)
        if fit and self.doc is not None:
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
        self._poly_vertices = []
        if tool != "measure":
            self._measure_line = None
        self.update()

    def _commit_polygon(self) -> bool:
        if self.doc is None or len(self._poly_vertices) < 3:
            self._poly_vertices = []
            self.update()
            return False
        verts = list(self._poly_vertices)
        self._poly_vertices = []
        before = self.doc.grid.copy()
        cnt = paint_polygon(self.doc.grid, verts, self.paint_value)
        if cnt > 0 and self.doc.commit_change(before):
            self.refresh_pixmaps()
            self.update()
            self.documentChanged.emit(f"多边形填充: 修改 {cnt} 像素")
            return True
        self.update()
        return False

    def _cancel_polygon(self) -> None:
        if self._poly_vertices:
            self._poly_vertices = []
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

    # ------------------------------------------------------------------
    # Stage & Annotation Controls
    # ------------------------------------------------------------------
    def set_stage(self, stage: str) -> None:
        if stage not in ("pcd_opt", "grid_edit", "annotate"):
            return
        if stage == self.stage:
            self._sync_empty_box()
            return
        self.stage = stage
        self._is_painting = False
        self._stroke_before = None
        self._ann_before_snap = None
        self._pcd_before_pts = None
        self._last_px = None
        self._drag_start_px = None
        self._drag_cur_px = None
        self._is_shift_line = False
        self._poly_vertices = []
        self._goal_drag_start_px = None
        self._goal_drag_cur_px = None
        self._pcd_drag_start_w = None
        self._pcd_drag_cur_w = None
        self._sync_empty_box()
        if stage == "pcd_opt":
            self.refresh_pcd_opt_pixmap()
            if self.pcd_doc is not None:
                self.fit_to_view()
        else:
            self.refresh_pixmaps(rebuild_original=False)
            if self.doc is not None:
                self.fit_to_view()
        self.update()

    def _sync_empty_box(self) -> None:
        if self.stage == "pcd_opt":
            self.btn_open_empty.setText("选择点云文件 (.pcd)")
            self._empty_box.setVisible(self.pcd_doc is None)
        else:
            self.btn_open_empty.setText("选择地图文件 (.yaml / .pgm)")
            self._empty_box.setVisible(self.doc is None)

    # ------------------------------------------------------------------
    # Stage 1: PCD Optimization Top-Down Controls
    # ------------------------------------------------------------------
    def set_pcd_document(self, pcd_doc: Optional[PcdDocument], fit: bool = True) -> None:
        self.pcd_doc = pcd_doc
        self._pcd_drag_start_w = None
        self._pcd_drag_cur_w = None
        self._pcd_before_pts = None
        self._sync_empty_box()
        self.refresh_pcd_opt_pixmap()
        if fit and pcd_doc is not None and self.stage == "pcd_opt":
            self.fit_to_view()
        self.update()

    def set_pcd_opt_tool(self, tool: str) -> None:
        self.pcd_opt_tool = tool
        self._pcd_drag_start_w = None
        self._pcd_drag_cur_w = None
        self.update()

    def set_pcd_opt_brush_radius(self, radius_m: float) -> None:
        self.pcd_opt_brush_radius = max(0.05, float(radius_m))
        self.update()

    def set_pcd_opt_z_range(self, z_min: float, z_max: float) -> None:
        self.pcd_opt_z_min = float(z_min)
        self.pcd_opt_z_max = float(z_max)
        self.refresh_pcd_opt_pixmap()
        self.update()

    def set_pcd_opt_raster_params(self, resolution: float, min_pts: int) -> None:
        self.pcd_opt_res = max(0.01, float(resolution))
        self.pcd_opt_min_pts = max(1, int(min_pts))
        self.refresh_pcd_opt_pixmap()
        self.update()

    def refresh_pcd_opt_pixmap(self) -> None:
        if self.pcd_doc is None or len(self.pcd_doc.points) == 0:
            self._pixmap_pcd_opt = None
            self._pcd_view_size = (0, 0)
            return
        pts = self.pcd_doc.points
        res = max(0.01, float(self.pcd_opt_res))
        pad = 0.50
        xs = pts[:, 0].astype(np.float64)
        ys = pts[:, 1].astype(np.float64)
        zs = pts[:, 2].astype(np.float32)

        min_x = float(xs.min()) - pad
        max_x = float(xs.max()) + pad
        min_y = float(ys.min()) - pad
        max_y = float(ys.max()) + pad

        w = max(8, int(math.ceil((max_x - min_x) / res)))
        h = max(8, int(math.ceil((max_y - min_y) / res)))
        # Cap preview raster resolution on gigantic outdoor clouds to keep UI snappy
        eff_res = res
        max_dim = max(w, h)
        if max_dim > 2400:
            scale = max_dim / 2400.0
            eff_res = res * scale
            w = max(8, int(math.ceil((max_x - min_x) / eff_res)))
            h = max(8, int(math.ceil((max_y - min_y) / eff_res)))

        self._pcd_view_origin = (min_x, min_y)
        self._pcd_view_size = (w, h)
        self._pcd_view_eff_res = eff_res

        cols = np.clip(np.floor((xs - min_x) / eff_res).astype(np.int32), 0, w - 1)
        rows = np.clip((h - 1) - np.floor((ys - min_y) / eff_res).astype(np.int32), 0, h - 1)

        rgb = np.full((h, w, 3), (32, 36, 44), dtype=np.uint8)
        lo_z, hi_z = sorted((self.pcd_opt_z_min, self.pcd_opt_z_max))

        # High points (above z_max): muted blue-gray context
        high_sel = zs > hi_z
        if np.any(high_sel):
            rgb[rows[high_sel], cols[high_sel]] = (72, 82, 98)

        # Floor points (below z_min): soft light-gray navigable preview
        floor_sel = zs < lo_z
        if np.any(floor_sel):
            rgb[rows[floor_sel], cols[floor_sel]] = (205, 213, 222)

        # Active obstacle slice [z_min, z_max]: vivid amber/coral for cells meeting min_pts
        obs_sel = (zs >= lo_z) & (zs <= hi_z)
        if np.any(obs_sel):
            counts = np.zeros((h, w), dtype=np.int32)
            np.add.at(counts, (rows[obs_sel], cols[obs_sel]), 1)
            sparse = (counts > 0) & (counts < self.pcd_opt_min_pts)
            solid = counts >= self.pcd_opt_min_pts
            rgb[sparse] = (56, 189, 248)   # cyan: sparse points below threshold
            rgb[solid] = (249, 115, 22)    # bright orange: will become black obstacles

        rgb_c = np.ascontiguousarray(rgb)
        qimg = QImage(rgb_c.data, w, h, w * 3, QImage.Format_RGB888).copy()
        self._pixmap_pcd_opt = QPixmap.fromImage(qimg)

    def _pcd_widget_to_world(self, pos: QPointF) -> Tuple[float, float]:
        w, h = self._pcd_view_size
        eff_res = getattr(self, "_pcd_view_eff_res", self.pcd_opt_res)
        col_f = (pos.x() - self.pan_x) / self.zoom
        row_f = (pos.y() - self.pan_y) / self.zoom
        ox, oy = self._pcd_view_origin
        return ox + col_f * eff_res, oy + (float(h) - row_f) * eff_res

    def _pcd_world_to_widget(self, wx: float, wy: float) -> QPointF:
        w, h = self._pcd_view_size
        eff_res = getattr(self, "_pcd_view_eff_res", self.pcd_opt_res)
        ox, oy = self._pcd_view_origin
        col_f = (wx - ox) / eff_res
        row_f = float(h) - (wy - oy) / eff_res
        return QPointF(self.pan_x + col_f * self.zoom, self.pan_y + row_f * self.zoom)

    def set_annotation_document(self, ann_doc: Optional[AnnotationDocument]) -> None:
        self.annotation_doc = ann_doc
        self.selected_goal_idx = -1
        self._goal_drag_start_px = None
        self._goal_drag_cur_px = None
        self.refresh_pixmaps(rebuild_original=False)
        self.update()

    def set_annotation_tool(self, tool: str) -> None:
        self.ann_tool = tool
        self._drag_start_px = None
        self._drag_cur_px = None
        self._is_shift_line = False
        self._poly_vertices = []
        self._goal_drag_start_px = None
        self._goal_drag_cur_px = None
        self.update()

    def set_annotation_draw_mode(self, mode: str) -> None:
        self.ann_draw_mode = mode
        self._drag_start_px = None
        self._drag_cur_px = None
        self._is_shift_line = False
        self.update()

    def set_annotation_brush_size(self, size: int) -> None:
        self.ann_brush_size = max(1, min(31, int(size)))
        self.update()

    def set_annotation_speed_percent(self, pct: int) -> None:
        self.ann_speed_percent = max(10, min(90, int(pct)))
        self.update()

    def set_annotation_visibility(self, show_goals: bool, show_keepout: bool, show_speed: bool) -> None:
        self.show_goals = bool(show_goals)
        self.show_keepout = bool(show_keepout)
        self.show_speed = bool(show_speed)
        self.refresh_pixmaps(rebuild_original=False)
        self.update()

    def set_annotation_inflation(self, enabled: bool) -> None:
        flag = bool(enabled)
        if flag != self.ann_show_inflation:
            self.ann_show_inflation = flag
            self.refresh_pixmaps(rebuild_original=False)
            self.update()

    def set_selected_goal(self, idx: int) -> None:
        self.selected_goal_idx = int(idx)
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
        if self.stage == "pcd_opt":
            w, h = self._pcd_view_size
            if w <= 0 or h <= 0:
                return
            margin = 24.0
            avail_w = max(80.0, self.width() - 2 * margin)
            avail_h = max(80.0, self.height() - 2 * margin)
            self.zoom = max(0.3, min(32.0, min(avail_w / w, avail_h / h)))
            self.pan_x = (self.width() - w * self.zoom) * 0.5
            self.pan_y = (self.height() - h * self.zoom) * 0.5
            self.update()
            return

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

        want_inflation = (
            (self.stage == "grid_edit" and self.show_inflation)
            or (self.stage == "annotate" and self.ann_show_inflation)
        )
        if want_inflation and not (fast_drag and h * w > 640_000):
            clr = compute_clearance_map(grid, self.doc.metadata.resolution)
            free_mask = grid == CELL_FREE
            lethal = free_mask & (clr < self.robot_radius)
            inflated = free_mask & (clr >= self.robot_radius) & (clr < self.inflation_radius)
            rgb[inflated] = (255, 232, 165)  # 柔和浅黄：膨胀代价区
            rgb[lethal] = (244, 152, 144)    # 浅珊瑚红：机器人半径禁入区

        if self.stage == "grid_edit" and self.show_pcd and self._pcd_mask is not None and self._pcd_rgb is not None:
            m = self._pcd_mask
            alpha = self.pcd_opacity
            blended = (
                rgb[m].astype(np.float32) * (1.0 - alpha)
                + self._pcd_rgb[m].astype(np.float32) * alpha
            )
            rgb[m] = np.clip(blended, 0, 255).astype(np.uint8)

        # Non-destructive Keepout & Speed mask overlays in annotation stage
        if self.stage == "annotate" and self.annotation_doc is not None:
            self.annotation_doc.ensure_shape(h, w)
            if self.show_speed and self.annotation_doc.speed_mask.shape == (h, w):
                sm = self.annotation_doc.speed_mask
                s_mask = sm > 0
                if np.any(s_mask):
                    # Stronger amber tint for lower speed limit
                    alpha = np.clip(0.28 + 0.35 * (1.0 - sm[s_mask].astype(np.float32) / 100.0), 0.25, 0.62)[:, None]
                    amber = np.array([245.0, 158.0, 11.0], dtype=np.float32)
                    rgb[s_mask] = np.clip(
                        rgb[s_mask].astype(np.float32) * (1.0 - alpha) + amber * alpha,
                        0,
                        255,
                    ).astype(np.uint8)
            if self.show_keepout and self.annotation_doc.keepout_mask.shape == (h, w):
                km = self.annotation_doc.keepout_mask > 0
                if np.any(km):
                    red = np.array([239.0, 68.0, 68.0], dtype=np.float32)
                    rgb[km] = np.clip(
                        rgb[km].astype(np.float32) * 0.45 + red * 0.55,
                        0,
                        255,
                    ).astype(np.uint8)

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

    def widget_to_pixel_float(self, pos: QPointF) -> Tuple[float, float]:
        return (pos.x() - self.pan_x) / self.zoom, (pos.y() - self.pan_y) / self.zoom

    def pixel_to_widget(self, col: float, row: float) -> QPointF:
        return QPointF(self.pan_x + col * self.zoom, self.pan_y + row * self.zoom)

    # ------------------------------------------------------------------
    # Rendering
    # ------------------------------------------------------------------
    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.fillRect(self.rect(), self._canvas_bg)

        if self.stage == "pcd_opt":
            if self.pcd_doc is None or self._pixmap_pcd_opt is None:
                return
            w, h = self._pcd_view_size
            target = QRectF(self.pan_x, self.pan_y, w * self.zoom, h * self.zoom)
            painter.setRenderHint(QPainter.SmoothPixmapTransform, False)
            painter.drawPixmap(target, self._pixmap_pcd_opt, QRectF(0, 0, w, h))
            painter.setPen(QPen(QColor(96, 165, 250, 170), 1.5))
            painter.drawRect(target)
            self._draw_pcd_opt_previews(painter)
            return

        pix = self._pixmap_original if self.show_original else self._pixmap_current
        if self.doc is None or pix is None:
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
            if self.stage == "annotate":
                self._draw_annotations(painter)
                self._draw_annotation_previews(painter)
            else:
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

        # Brush / Restore-Original exact pixel footprint under cursor
        if self.tool in ("brush", "restore") and self._hover_px is not None and not self._is_shift_line:
            self._draw_brush_preview(painter, *self._hover_px)

        # Shift + Brush / Restore straight-line live preview
        if self._is_shift_line and self._drag_start_px is not None and self._drag_cur_px is not None:
            c0, r0 = self._drag_start_px
            c1, r1 = self._drag_cur_px
            p0 = self.pixel_to_widget(c0 + 0.5, r0 + 0.5)
            p1 = self.pixel_to_widget(c1 + 0.5, r1 + 0.5)
            pen_w = max(2.0, self.brush_size * self.zoom)
            line_col = QColor(251, 191, 36) if self.tool == "restore" else QColor(56, 189, 248)
            tint = QColor(line_col)
            tint.setAlpha(120)
            painter.setPen(QPen(tint, pen_w, Qt.SolidLine, Qt.FlatCap))
            painter.drawLine(p0, p1)
            painter.setPen(QPen(line_col, 1.8, Qt.DashLine))
            painter.drawLine(p0, p1)
            dist_px = math.hypot(c1 - c0, r1 - r0)
            dist_m = dist_px * self.doc.metadata.resolution
            mid = QPointF((p0.x() + p1.x()) * 0.5 + 8.0, (p0.y() + p1.y()) * 0.5 - 24.0)
            tag = "恢复直线" if self.tool == "restore" else "直线"
            self._draw_pill_label(painter, mid, f"{tag} {dist_m:.2f}m ({dist_px:.0f}px)")

        # Polygon interactive vertices + rubber-band preview
        if self.tool == "polygon" and self._poly_vertices:
            pts = [self.pixel_to_widget(vc + 0.5, vr + 0.5) for vc, vr in self._poly_vertices]
            preview_pts = list(pts)
            if self._hover_px is not None:
                hc, hr = self._hover_px
                preview_pts.append(self.pixel_to_widget(hc + 0.5, hr + 0.5))
            if len(preview_pts) >= 3:
                painter.setBrush(QColor(56, 189, 248, 50))
                painter.setPen(QPen(QColor(56, 189, 248), 2.0, Qt.DashLine))
                painter.drawPolygon(QPolygonF(preview_pts))
            elif len(preview_pts) == 2:
                painter.setPen(QPen(QColor(56, 189, 248), 2.0, Qt.DashLine))
                painter.drawLine(preview_pts[0], preview_pts[1])
            for idx, pt in enumerate(pts):
                painter.setPen(QPen(QColor(15, 23, 42), 1.4))
                painter.setBrush(QColor(74, 222, 128) if idx == 0 else QColor(56, 189, 248))
                painter.drawEllipse(pt, 4.2, 4.2)
            self._draw_pill_label(
                painter,
                QPointF(16, 16),
                f"多边形 ({len(self._poly_vertices)} 点) · 双击/Enter 填充 · Esc 取消",
            )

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
        if self.tool == "restore":
            pen_color = QColor(251, 191, 36)
            fill_color = QColor(251, 191, 36, 75)
        else:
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
    # Annotation Rendering & Previews
    # ------------------------------------------------------------------
    def _draw_goal_marker(
        self,
        painter: QPainter,
        center: QPointF,
        dx: float,
        dy: float,
        label: str = "",
        highlighted: bool = False,
        preview: bool = False,
    ) -> None:
        """Draw an RViz-style solid directional arrow with optional top-centered non-overlapping info pill."""
        painter.save()
        painter.setRenderHint(QPainter.Antialiasing, True)

        # RViz 2D Goal Pose style: unified green arrow; brighter green + halo on hover/select
        fill_col = QColor(74, 222, 128) if highlighted else QColor(34, 197, 94)
        outline_col = QColor(255, 255, 255) if highlighted else QColor(15, 23, 42)
        if preview:
            fill_col.setAlpha(210)

        nx, ny = -dy, dx
        shaft_len = 19.0 if highlighted else 17.0
        head_len = 12.0 if highlighted else 11.0
        shaft_half = 3.2 if highlighted else 2.6
        head_half = 8.2 if highlighted else 7.2

        # 7-vertex solid RViz arrow polygon starting at exact goal origin `center`
        p_tail_l = QPointF(center.x() + nx * shaft_half, center.y() + ny * shaft_half)
        p_neck_l = QPointF(center.x() + dx * shaft_len + nx * shaft_half, center.y() + dy * shaft_len + ny * shaft_half)
        p_wing_l = QPointF(center.x() + dx * shaft_len + nx * head_half, center.y() + dy * shaft_len + ny * head_half)
        p_tip = QPointF(center.x() + dx * (shaft_len + head_len), center.y() + dy * (shaft_len + head_len))
        p_wing_r = QPointF(center.x() + dx * shaft_len - nx * head_half, center.y() + dy * shaft_len - ny * head_half)
        p_neck_r = QPointF(center.x() + dx * shaft_len - nx * shaft_half, center.y() + dy * shaft_len - ny * shaft_half)
        p_tail_r = QPointF(center.x() - nx * shaft_half, center.y() - ny * shaft_half)

        arrow_poly = QPolygonF([p_tail_l, p_neck_l, p_wing_l, p_tip, p_wing_r, p_neck_r, p_tail_r])

        if highlighted:
            # Subtle green outer halo
            painter.setPen(QPen(QColor(34, 197, 94, 105), 5.0, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin))
            painter.setBrush(Qt.NoBrush)
            painter.drawPolygon(arrow_poly)

        painter.setPen(QPen(outline_col, 1.8 if highlighted else 1.3, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin))
        painter.setBrush(fill_col)
        painter.drawPolygon(arrow_poly)

        # Tiny exact-origin anchor dot
        painter.setPen(Qt.NoPen)
        painter.setBrush(QColor(255, 255, 255))
        painter.drawEllipse(center, 2.2, 2.2)

        # Top-centered name pill ONLY when highlighted or previewing, clearing the arrow cleanly
        if label and (highlighted or preview):
            fm = QFontMetrics(painter.font())
            rect = fm.boundingRect(label)
            pad_x, pad_y = 8, 4
            box_w = rect.width() + 2 * pad_x
            box_h = rect.height() + 2 * pad_y
            min_arrow_y = min(
                center.y(), p_tip.y(), p_wing_l.y(), p_wing_r.y(), p_tail_l.y(), p_tail_r.y()
            )
            box_x = center.x() - box_w * 0.5
            box_y = min_arrow_y - 12.0 - box_h
            bg = QColor(21, 128, 61, 232) if highlighted else QColor(15, 23, 42, 220)
            self._draw_pill_label(painter, QPointF(box_x, box_y), label, bg)
        painter.restore()

    def _draw_annotations(self, painter: QPainter) -> None:
        if self.doc is None or self.annotation_doc is None or not self.show_goals:
            return
        # Draw non-highlighted goals first, highlighted goal on top so name pill is never occluded
        highlighted_indices = []
        for idx, g in enumerate(self.annotation_doc.goals):
            is_hi = (idx == self.selected_goal_idx) or (idx == self._hover_goal_idx)
            if is_hi:
                highlighted_indices.append(idx)
                continue
            cf, rf = world_to_pixel_float(self.doc, g.x, g.y)
            pt = self.pixel_to_widget(cf, rf)
            dx, dy = world_yaw_to_screen_dir(self.doc, g.yaw)
            self._draw_goal_marker(painter, pt, dx, dy, label="", highlighted=False)

        for idx in highlighted_indices:
            g = self.annotation_doc.goals[idx]
            cf, rf = world_to_pixel_float(self.doc, g.x, g.y)
            pt = self.pixel_to_widget(cf, rf)
            dx, dy = world_yaw_to_screen_dir(self.doc, g.yaw)
            self._draw_goal_marker(painter, pt, dx, dy, label=g.name, highlighted=True)

    def _draw_annotation_previews(self, painter: QPainter) -> None:
        if self.doc is None or self.annotation_doc is None:
            return

        # Live Goal placement drag preview (subpixel floating coordinates, name-only pill)
        if self.ann_tool == "goal" and self._goal_drag_start_px is not None and self._goal_drag_cur_px is not None:
            c0, r0 = self._goal_drag_start_px
            c1, r1 = self._goal_drag_cur_px
            p0 = self.pixel_to_widget(c0, r0)
            p1 = self.pixel_to_widget(c1, r1)
            if math.hypot(p1.x() - p0.x(), p1.y() - p0.y()) < 6.0:
                yaw = screen_up_yaw(self.doc)
            else:
                yaw = pixel_drag_to_world_yaw(self.doc, c0, r0, c1, r1)
            dx, dy = world_yaw_to_screen_dir(self.doc, yaw)
            next_name = self.annotation_doc.next_goal_name()
            self._draw_goal_marker(painter, p0, dx, dy, label=next_name, highlighted=True, preview=True)
            return

        if self.ann_tool not in ("keepout", "speed", "eraser"):
            return

        accent = {
            "keepout": QColor(239, 68, 68),
            "speed": QColor(245, 158, 11),
            "eraser": QColor(148, 163, 184),
        }[self.ann_tool]

        # Shift straight-line preview for annotation brush
        if self._is_shift_line and self._drag_start_px is not None and self._drag_cur_px is not None:
            c0, r0 = self._drag_start_px
            c1, r1 = self._drag_cur_px
            p0 = self.pixel_to_widget(c0 + 0.5, r0 + 0.5)
            p1 = self.pixel_to_widget(c1 + 0.5, r1 + 0.5)
            pen_w = max(2.0, self.ann_brush_size * self.zoom)
            tint = QColor(accent)
            tint.setAlpha(110)
            painter.setPen(QPen(tint, pen_w, Qt.SolidLine, Qt.FlatCap))
            painter.drawLine(p0, p1)
            painter.setPen(QPen(accent, 1.8, Qt.DashLine))
            painter.drawLine(p0, p1)
            return

        # Brush footprint outline under cursor
        if self.ann_draw_mode == "brush" and self._hover_px is not None:
            hc, hr = self._hover_px
            if 0 <= hc < self.doc.width and 0 <= hr < self.doc.height:
                dy, dx = brush_offsets(self.ann_brush_size, "square")
                r_min = max(0, hr + int(dy.min()))
                r_max = min(self.doc.height - 1, hr + int(dy.max()))
                c_min = max(0, hc + int(dx.min()))
                c_max = min(self.doc.width - 1, hc + int(dx.max()))
                outline = QRectF(
                    self.pan_x + c_min * self.zoom,
                    self.pan_y + r_min * self.zoom,
                    (c_max - c_min + 1) * self.zoom,
                    (r_max - r_min + 1) * self.zoom,
                )
                painter.setBrush(Qt.NoBrush)
                painter.setPen(QPen(accent, 1.8))
                painter.drawRect(outline)

        # Rect preview
        if self.ann_draw_mode == "rect" and self._drag_start_px is not None and self._drag_cur_px is not None:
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
                fill = QColor(accent)
                fill.setAlpha(60)
                painter.setBrush(fill)
                painter.setPen(QPen(accent, 2.0, Qt.DashLine))
                painter.drawRect(rect)

    def _erase_goals_near_pixel(self, col: int, row: int) -> bool:
        if self.doc is None or self.annotation_doc is None or not self.annotation_doc.goals:
            return False
        # Hit radius covers brush footprint OR comfortable ~10px screen radius
        rad_px = max(self.ann_brush_size * 0.5 + 0.5, 10.0 / max(self.zoom, 0.5))
        cx, cy = float(col) + 0.5, float(row) + 0.5
        kept = []
        removed = False
        for g in self.annotation_doc.goals:
            gcf, grf = world_to_pixel_float(self.doc, g.x, g.y)
            if math.hypot(gcf - cx, grf - cy) <= rad_px:
                removed = True
            else:
                kept.append(g)
        if removed:
            self.annotation_doc.goals = kept
            self.selected_goal_idx = -1
            self._hover_goal_idx = -1
        return removed

    def _erase_goals_in_rect(self, c0: int, r0: int, c1: int, r1: int) -> bool:
        if self.doc is None or self.annotation_doc is None or not self.annotation_doc.goals:
            return False
        x0, x1 = sorted((float(c0), float(c1) + 1.0))
        y0, y1 = sorted((float(r0), float(r1) + 1.0))
        kept = []
        removed = False
        for g in self.annotation_doc.goals:
            gcf, grf = world_to_pixel_float(self.doc, g.x, g.y)
            if x0 <= gcf <= x1 and y0 <= grf <= y1:
                removed = True
            else:
                kept.append(g)
        if removed:
            self.annotation_doc.goals = kept
            self.selected_goal_idx = -1
            self._hover_goal_idx = -1
        return removed

    def _apply_ann_brush(self, col: int, row: int) -> None:
        if self.annotation_doc is None or self.doc is None:
            return
        self.annotation_doc.ensure_shape(self.doc.height, self.doc.width)
        if self.ann_tool == "keepout":
            paint_mask_brush(self.annotation_doc.keepout_mask, col, row, self.ann_brush_size, 1)
        elif self.ann_tool == "speed":
            paint_mask_brush(self.annotation_doc.speed_mask, col, row, self.ann_brush_size, self.ann_speed_percent)
        elif self.ann_tool == "eraser":
            paint_mask_brush(self.annotation_doc.keepout_mask, col, row, self.ann_brush_size, 0)
            paint_mask_brush(self.annotation_doc.speed_mask, col, row, self.ann_brush_size, 0)
            self._erase_goals_near_pixel(col, row)

    def _apply_ann_stroke(self, c0: int, r0: int, c1: int, r1: int) -> None:
        if self.annotation_doc is None or self.doc is None:
            return
        self.annotation_doc.ensure_shape(self.doc.height, self.doc.width)
        if self.ann_tool == "keepout":
            paint_mask_stroke(self.annotation_doc.keepout_mask, c0, r0, c1, r1, self.ann_brush_size, 1)
        elif self.ann_tool == "speed":
            paint_mask_stroke(self.annotation_doc.speed_mask, c0, r0, c1, r1, self.ann_brush_size, self.ann_speed_percent)
        elif self.ann_tool == "eraser":
            paint_mask_stroke(self.annotation_doc.keepout_mask, c0, r0, c1, r1, self.ann_brush_size, 0)
            paint_mask_stroke(self.annotation_doc.speed_mask, c0, r0, c1, r1, self.ann_brush_size, 0)
            from .map_model import bresenham_line
            for bc, br in bresenham_line(c0, r0, c1, r1):
                self._erase_goals_near_pixel(bc, br)

    def _apply_ann_rect(self, c0: int, r0: int, c1: int, r1: int) -> int:
        if self.annotation_doc is None or self.doc is None:
            return 0
        self.annotation_doc.ensure_shape(self.doc.height, self.doc.width)
        if self.ann_tool == "keepout":
            return paint_mask_rect(self.annotation_doc.keepout_mask, c0, r0, c1, r1, 1)
        if self.ann_tool == "speed":
            return paint_mask_rect(self.annotation_doc.speed_mask, c0, r0, c1, r1, self.ann_speed_percent)
        if self.ann_tool == "eraser":
            n1 = paint_mask_rect(self.annotation_doc.keepout_mask, c0, r0, c1, r1, 0)
            n2 = paint_mask_rect(self.annotation_doc.speed_mask, c0, r0, c1, r1, 0)
            removed_g = self._erase_goals_in_rect(c0, r0, c1, r1)
            return max(n1, n2, 1 if removed_g else 0)
        return 0

    def _hit_test_goal(self, widget_pos: QPointF, radius_px: float = 13.0) -> int:
        if self.doc is None or self.annotation_doc is None or not self.show_goals:
            return -1
        best_idx = -1
        best_d = radius_px
        for idx, g in enumerate(self.annotation_doc.goals):
            cf, rf = world_to_pixel_float(self.doc, g.x, g.y)
            pt = self.pixel_to_widget(cf, rf)
            d = math.hypot(pt.x() - widget_pos.x(), pt.y() - widget_pos.y())
            if d < best_d:
                best_d = d
                best_idx = idx
        return best_idx

    def _draw_pcd_opt_previews(self, painter: QPainter) -> None:
        if self.pcd_doc is None:
            return
        # Legend pill at top-left
        lo_z, hi_z = sorted((self.pcd_opt_z_min, self.pcd_opt_z_max))
        self._draw_pill_label(
            painter,
            QPointF(12, 12),
            f"橙: 障碍 [{lo_z:+.2f}~{hi_z:+.2f}m]  白灰: 地面  蓝: 稀疏点",
            QColor(15, 23, 42, 200),
        )

        # Rect delete / crop preview
        if self.pcd_opt_tool in ("rect_del", "crop") and self._pcd_drag_start_w and self._pcd_drag_cur_w:
            p0 = self._pcd_world_to_widget(*self._pcd_drag_start_w)
            p1 = self._pcd_world_to_widget(*self._pcd_drag_cur_w)
            rect = QRectF(p0, p1).normalized()
            col = QColor(239, 68, 68) if self.pcd_opt_tool == "rect_del" else QColor(56, 189, 248)
            fill = QColor(col)
            fill.setAlpha(55)
            painter.setBrush(fill)
            painter.setPen(QPen(col, 2.0, Qt.DashLine))
            painter.drawRect(rect)
            dw = abs(self._pcd_drag_cur_w[0] - self._pcd_drag_start_w[0])
            dh = abs(self._pcd_drag_cur_w[1] - self._pcd_drag_start_w[1])
            tag = "删除" if self.pcd_opt_tool == "rect_del" else "裁剪保留"
            self._draw_pill_label(painter, QPointF(rect.left(), max(42.0, rect.top() - 26.0)), f"{tag} {dw:.2f}×{dh:.2f}m")

        # Brush eraser circle under cursor
        if self.pcd_opt_tool == "brush_del" and self._hover_px is not None:
            eff_res = getattr(self, "_pcd_view_eff_res", self.pcd_opt_res)
            r_screen = (self.pcd_opt_brush_radius / max(eff_res, 1e-4)) * self.zoom
            center = self.pixel_to_widget(self._hover_px[0] + 0.5, self._hover_px[1] + 0.5)
            painter.setBrush(QColor(239, 68, 68, 45))
            painter.setPen(QPen(QColor(239, 68, 68), 1.8))
            painter.drawEllipse(center, r_screen, r_screen)

    # ------------------------------------------------------------------
    # Mouse & Keyboard Interaction
    # ------------------------------------------------------------------
    def wheelEvent(self, event: QWheelEvent) -> None:
        if self.stage == "pcd_opt":
            if self.pcd_doc is None:
                return
        elif self.doc is None:
            return
        delta = event.angleDelta().y()
        if delta == 0:
            return
        factor = 1.20 if delta > 0 else (1.0 / 1.20)
        new_zoom = max(0.3, min(40.0, self.zoom * factor))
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
        elif event.key() == Qt.Key_Escape and self.stage == "grid_edit" and self.tool == "polygon":
            self._cancel_polygon()
        elif event.key() in (Qt.Key_Return, Qt.Key_Enter) and self.stage == "grid_edit" and self.tool == "polygon":
            self._commit_polygon()
        else:
            super().keyPressEvent(event)

    def mouseDoubleClickEvent(self, event) -> None:
        if (
            self.stage == "grid_edit"
            and self.doc is not None
            and self.tool == "polygon"
            and event.button() == Qt.LeftButton
            and not self.show_original
        ):
            self._commit_polygon()
            return
        super().mouseDoubleClickEvent(event)

    def keyReleaseEvent(self, event) -> None:
        if event.key() == Qt.Key_Space:
            self._space_held = False
            if not self._is_panning:
                self.setCursor(Qt.CrossCursor)
        else:
            super().keyReleaseEvent(event)

    def mousePressEvent(self, event) -> None:
        if self.stage == "pcd_opt":
            if self.pcd_doc is None:
                return
        elif self.doc is None:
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

        if self.stage == "pcd_opt":
            wx, wy = self._pcd_widget_to_world(QPointF(event.pos()))
            if self.pcd_opt_tool in ("rect_del", "crop"):
                self._pcd_drag_start_w = (wx, wy)
                self._pcd_drag_cur_w = (wx, wy)
                self.update()
            elif self.pcd_opt_tool == "brush_del":
                self._is_painting = True
                self._pcd_before_pts = self.pcd_doc.points.copy()
                lo_z, hi_z = sorted((self.pcd_opt_z_min, self.pcd_opt_z_max))
                new_pts, removed = delete_points_in_world_circle(
                    self.pcd_doc.points, wx, wy, self.pcd_opt_brush_radius, z_min=lo_z, z_max=hi_z
                )
                if removed > 0:
                    self.pcd_doc.points = new_pts
                    self.refresh_pcd_opt_pixmap()
                self.update()
            return

        c, r = self.widget_to_pixel(QPointF(event.pos()))

        if self.stage == "annotate":
            if self.annotation_doc is None:
                return
            if self.ann_tool == "goal":
                hit = self._hit_test_goal(QPointF(event.pos()))
                if hit >= 0:
                    self.selected_goal_idx = hit
                    self.goalSelectedChanged.emit(hit)
                    self.update()
                else:
                    cf, rf = self.widget_to_pixel_float(QPointF(event.pos()))
                    if 0.0 <= cf <= self.doc.width and 0.0 <= rf <= self.doc.height:
                        self._goal_drag_start_px = (cf, rf)
                        self._goal_drag_cur_px = (cf, rf)
                        self.update()
            elif self.ann_tool in ("keepout", "speed", "eraser"):
                if self.ann_draw_mode == "brush":
                    if event.modifiers() & Qt.ShiftModifier:
                        self._is_shift_line = True
                        self._drag_start_px = (c, r)
                        self._drag_cur_px = (c, r)
                        self.update()
                    else:
                        self._is_painting = True
                        self._ann_before_snap = self.annotation_doc.snapshot()
                        self._last_px = (c, r)
                        self._apply_ann_brush(c, r)
                        self.refresh_pixmaps(fast_drag=True)
                        self.update()
                elif self.ann_draw_mode == "rect":
                    self._drag_start_px = (c, r)
                    self._drag_cur_px = (c, r)
                    self.update()
            return

        if self.tool in ("brush", "restore"):
            if event.modifiers() & Qt.ShiftModifier:
                self._is_shift_line = True
                self._drag_start_px = (c, r)
                self._drag_cur_px = (c, r)
                self.update()
            else:
                self._is_painting = True
                self._stroke_before = self.doc.grid.copy()
                self._last_px = (c, r)
                if self.tool == "restore":
                    restore_brush(
                        self.doc.grid,
                        self.doc.original_grid,
                        c,
                        r,
                        self.brush_size,
                        shape=self.brush_shape,
                    )
                else:
                    paint_brush(
                        self.doc.grid,
                        c,
                        r,
                        self.brush_size,
                        self.paint_value,
                        shape=self.brush_shape,
                    )
                self.refresh_pixmaps(fast_drag=True)
                self.update()
        elif self.tool == "polygon":
            if not self._poly_vertices or self._poly_vertices[-1] != (c, r):
                self._poly_vertices.append((c, r))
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
        if self.stage == "pcd_opt":
            if self.pcd_doc is None:
                return
        elif self.doc is None:
            return
        if self._is_panning:
            delta = event.pos() - self._pan_start_pos
            self.pan_x = self._pan_start_offset[0] + delta.x()
            self.pan_y = self._pan_start_offset[1] + delta.y()
            self.update()
            return

        c, r = self.widget_to_pixel(QPointF(event.pos()))
        self._hover_px = (c, r)

        if self.stage == "pcd_opt":
            wx, wy = self._pcd_widget_to_world(QPointF(event.pos()))
            self.cursorMoved.emit(c, r, wx, wy, 0, float("nan"), float("nan"))
            if self._pcd_drag_start_w is not None:
                self._pcd_drag_cur_w = (wx, wy)
            elif self._is_painting and self.pcd_opt_tool == "brush_del":
                lo_z, hi_z = sorted((self.pcd_opt_z_min, self.pcd_opt_z_max))
                new_pts, removed = delete_points_in_world_circle(
                    self.pcd_doc.points, wx, wy, self.pcd_opt_brush_radius, z_min=lo_z, z_max=hi_z
                )
                if removed > 0:
                    self.pcd_doc.points = new_pts
                    self.refresh_pcd_opt_pixmap()
            self.update()
            return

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

        if self.stage == "annotate":
            if self._goal_drag_start_px is not None:
                self._goal_drag_cur_px = self.widget_to_pixel_float(QPointF(event.pos()))
            elif self._is_painting and self._last_px is not None:
                lc, lr = self._last_px
                self._apply_ann_stroke(lc, lr, c, r)
                self._last_px = (c, r)
                self.refresh_pixmaps(fast_drag=True)
            elif self._drag_start_px is not None:
                self._drag_cur_px = (c, r)
            else:
                self._hover_goal_idx = self._hit_test_goal(QPointF(event.pos()))
            self.update()
            return

        if self._is_painting and self._last_px is not None:
            lc, lr = self._last_px
            if self.tool == "restore":
                restore_stroke(
                    self.doc.grid,
                    self.doc.original_grid,
                    lc,
                    lr,
                    c,
                    r,
                    self.brush_size,
                    shape=self.brush_shape,
                )
            else:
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
        if self.stage == "pcd_opt":
            if self.pcd_doc is None:
                return
        elif self.doc is None:
            return
        if self._is_panning and event.button() in (Qt.RightButton, Qt.MiddleButton, Qt.LeftButton):
            self._is_panning = False
            self.setCursor(Qt.OpenHandCursor if self._space_held else Qt.CrossCursor)
            return

        if event.button() != Qt.LeftButton:
            return

        if self.stage == "pcd_opt":
            if self._is_painting:
                self._is_painting = False
                if self._pcd_before_pts is not None:
                    before = self._pcd_before_pts
                    curr = self.pcd_doc.points
                    self.pcd_doc.points = before
                    changed = self.pcd_doc.commit_points(curr)
                    self._pcd_before_pts = None
                    if changed:
                        diff = len(before) - len(curr)
                        self.refresh_pcd_opt_pixmap()
                        self.pcdChanged.emit(f"已擦除 {diff:,} 个点云点（未保存）")
                self.update()
                return

            if self._pcd_drag_start_w is not None and self._pcd_drag_cur_w is not None:
                x0, y0 = self._pcd_drag_start_w
                x1, y1 = self._pcd_drag_cur_w
                self._pcd_drag_start_w = None
                self._pcd_drag_cur_w = None
                if self.pcd_opt_tool == "rect_del":
                    lo_z, hi_z = sorted((self.pcd_opt_z_min, self.pcd_opt_z_max))
                    new_pts, removed = delete_points_in_world_rect(
                        self.pcd_doc.points, x0, y0, x1, y1, z_min=lo_z, z_max=hi_z
                    )
                    if removed > 0 and self.pcd_doc.commit_points(new_pts):
                        self.refresh_pcd_opt_pixmap()
                        self.pcdChanged.emit(f"框选删除 {removed:,} 个点（未保存）")
                elif self.pcd_opt_tool == "crop":
                    new_pts, removed = crop_points_to_world_rect(self.pcd_doc.points, x0, y0, x1, y1)
                    if removed > 0 and len(new_pts) > 0 and self.pcd_doc.commit_points(new_pts):
                        self.refresh_pcd_opt_pixmap()
                        self.fit_to_view()
                        self.pcdChanged.emit(f"边界裁剪移除 {removed:,} 个点（未保存）")
                self.update()
            return

        if self.stage == "annotate":
            if self.annotation_doc is None:
                return
            if self._goal_drag_start_px is not None and self._goal_drag_cur_px is not None:
                c0, r0 = self._goal_drag_start_px
                c1, r1 = self._goal_drag_cur_px
                self._goal_drag_start_px = None
                self._goal_drag_cur_px = None
                p0 = self.pixel_to_widget(c0, r0)
                p1 = self.pixel_to_widget(c1, r1)
                wx, wy = pixel_float_to_world(self.doc, c0, r0)
                if math.hypot(p1.x() - p0.x(), p1.y() - p0.y()) < 6.0:
                    yaw = screen_up_yaw(self.doc)
                else:
                    yaw = pixel_drag_to_world_yaw(self.doc, c0, r0, c1, r1)
                gp = self.annotation_doc.add_goal(wx, wy, yaw)
                self.selected_goal_idx = len(self.annotation_doc.goals) - 1
                self.goalSelectedChanged.emit(self.selected_goal_idx)
                self.annotationsChanged.emit(f"已添加 {gp.name} ({wx:+.2f}, {wy:+.2f})m yaw={math.degrees(gp.yaw):+.0f}°")
                self.update()
                return

            if self._is_painting:
                self._is_painting = False
                changed = (
                    self._ann_before_snap is not None
                    and self.annotation_doc.commit_snapshot(self._ann_before_snap)
                )
                self._ann_before_snap = None
                self._last_px = None
                self.refresh_pixmaps(fast_drag=False)
                self.update()
                if changed:
                    label = {"keepout": "禁行区", "speed": f"限速区({self.ann_speed_percent}%)", "eraser": "擦除标注"}.get(
                        self.ann_tool, "标注"
                    )
                    self.annotationsChanged.emit(f"{label}已更新（未保存）")
                return

            if self._drag_start_px is not None and self._drag_cur_px is not None:
                c0, r0 = self._drag_start_px
                c1, r1 = self._drag_cur_px
                was_shift = self._is_shift_line
                self._drag_start_px = None
                self._drag_cur_px = None
                self._is_shift_line = False
                before = self.annotation_doc.snapshot()
                if was_shift:
                    self._apply_ann_stroke(c0, r0, c1, r1)
                elif self.ann_draw_mode == "rect":
                    self._apply_ann_rect(c0, r0, c1, r1)
                if self.annotation_doc.commit_snapshot(before):
                    self.refresh_pixmaps(fast_drag=False)
                    self.annotationsChanged.emit("标注区域已更新（未保存）")
                self.update()
            return

        if self._is_painting:
            self._is_painting = False
            changed = self._stroke_before is not None and self.doc.commit_change(self._stroke_before)
            self._stroke_before = None
            self._last_px = None
            self.refresh_pixmaps(fast_drag=False)
            self.update()
            if changed:
                msg = "局部恢复原图（未保存）" if self.tool == "restore" else "画笔已修改（未保存）"
                self.documentChanged.emit(msg)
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
                if self.tool == "restore":
                    restore_stroke(
                        self.doc.grid,
                        self.doc.original_grid,
                        c0,
                        r0,
                        c1,
                        r1,
                        self.brush_size,
                        shape=self.brush_shape,
                    )
                    if self.doc.commit_change(before):
                        self.refresh_pixmaps()
                        self.documentChanged.emit("直线局部恢复原图（未保存）")
                else:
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
        self._hover_goal_idx = -1
        self.update()
        super().leaveEvent(event)
