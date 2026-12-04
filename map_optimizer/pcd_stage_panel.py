"""Left-sidebar drawer panel for Stage 1: Non-destructive PCL Optimization & 2D/2.5D/Multi-Layer Grid."""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

from PyQt5.QtCore import QPointF, QRectF, Qt, pyqtSignal
from PyQt5.QtGui import QColor, QFont, QIcon, QPainter, QPen, QPixmap, QPolygonF
from PyQt5.QtWidgets import (
    QButtonGroup,
    QCheckBox,
    QDoubleSpinBox,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSpinBox,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from .icons import make_icon
from .pcd_model import PcdPipelineConfig, SliceLayer
from .theme import DARK_THEME, ThemePalette, layer_color


class VerticalRangeSlider(QWidget):
    """Vertical Z-range slider supporting 1 band (2D) or N colored bands (Multi-Layer) on one track.

    Each handle has a colored right-side following arrow pointing to its exact height with live Z readout.
    """

    rangeChanged = pyqtSignal(float, float)
    bandChanged = pyqtSignal(int, float, float)
    activeBandChanged = pyqtSignal(int)

    TRACK_X = 18.0
    PAD_Y = 14.0
    HANDLE_W = 16.0
    HANDLE_H = 8.0

    def __init__(self, parent: Optional[QWidget] = None, height: int = 136, multi: bool = False) -> None:
        super().__init__(parent)
        self.setFixedHeight(height)
        self.setMouseTracking(True)

        self._multi: bool = bool(multi)
        self.full_min: float = -0.20
        self.full_max: float = 2.00
        # Each band: [name, low, high, hex_color]
        self._bands: List[List[object]] = [["", 0.10, 1.20, DARK_THEME.range_accent]]
        self._active_idx: int = 0

        self._drag_band_idx: int = -1
        self._drag_mode: Optional[str] = None  # "low" | "high" | "band"
        self._drag_start_y: float = 0.0
        self._drag_start_vals: Tuple[float, float] = (0.10, 1.20)
        self._theme: ThemePalette = DARK_THEME

    @property
    def low(self) -> float:
        return float(self._bands[self._active_idx][1])

    @low.setter
    def low(self, val: float) -> None:
        self._bands[self._active_idx][1] = float(val)

    @property
    def high(self) -> float:
        return float(self._bands[self._active_idx][2])

    @high.setter
    def high(self, val: float) -> None:
        self._bands[self._active_idx][2] = float(val)

    def set_theme(self, theme: ThemePalette) -> None:
        self._theme = theme
        if not self._multi and self._bands:
            self._bands[0][3] = theme.range_accent
        self.update()

    def set_bounds(self, z_min: float, z_max: float, reset_selection: bool = False) -> None:
        z0 = float(z_min)
        z1 = float(z_max)
        if z1 - z0 < 0.10:
            z1 = z0 + 0.10
        self.full_min = z0
        self.full_max = z1
        if reset_selection and not self._multi:
            lo = min(z1 - 0.05, z0 + 0.15)
            hi = min(z1, z0 + 1.50)
            self._bands[0][1] = round(lo, 2)
            self._bands[0][2] = round(hi, 2)
        else:
            for b in self._bands:
                lo = max(z0, min(z1 - 0.05, float(b[1])))
                hi = max(lo + 0.05, min(z1, float(b[2])))
                b[1] = round(lo, 2)
                b[2] = round(hi, 2)
        self.update()

    def set_range(self, low: float, high: float, emit: bool = False) -> None:
        self.set_band_range(self._active_idx, low, high, emit=emit)

    def set_band_range(self, idx: int, low: float, high: float, emit: bool = False) -> None:
        if not (0 <= idx < len(self._bands)):
            return
        lo = max(self.full_min, min(self.full_max - 0.05, float(low)))
        hi = max(lo + 0.05, min(self.full_max, float(high)))
        self._bands[idx][1] = round(lo, 2)
        self._bands[idx][2] = round(hi, 2)
        self.update()
        if emit:
            self.bandChanged.emit(idx, float(self._bands[idx][1]), float(self._bands[idx][2]))
            if idx == self._active_idx:
                self.rangeChanged.emit(float(self._bands[idx][1]), float(self._bands[idx][2]))

    def set_bands(self, bands: List[Tuple[str, float, float, str]], active_index: int = 0) -> None:
        """Replace all bands (used by Multi-Layer mode)."""
        if not bands:
            return
        self._bands = []
        for name, lo, hi, col in bands:
            lo_c = round(max(self.full_min, min(self.full_max - 0.05, float(lo))), 2)
            hi_c = round(max(lo_c + 0.05, min(self.full_max, float(hi))), 2)
            self._bands.append([str(name), lo_c, hi_c, str(col)])
        self._active_idx = max(0, min(int(active_index), len(self._bands) - 1))
        self.update()

    def set_active_band(self, index: int) -> None:
        if 0 <= index < len(self._bands):
            self._active_idx = int(index)
            self.update()

    def _val_to_y(self, val: float) -> float:
        span = max(0.05, self.full_max - self.full_min)
        usable = max(10.0, float(self.height() - 2.0 * self.PAD_Y))
        t = (val - self.full_min) / span
        return (self.height() - self.PAD_Y) - t * usable

    def _y_to_val(self, y: float) -> float:
        usable = max(10.0, float(self.height() - 2.0 * self.PAD_Y))
        t = ((self.height() - self.PAD_Y) - y) / usable
        t = max(0.0, min(1.0, t))
        return self.full_min + t * (self.full_max - self.full_min)

    def _compute_handle_entries(self) -> List[Dict[str, object]]:
        """Collect all handles across all bands and compute collision-free label Y positions."""
        entries: List[Dict[str, object]] = []
        for idx, b in enumerate(self._bands):
            name, lo, hi, col = str(b[0]), float(b[1]), float(b[2]), str(b[3])
            entries.append({
                "band": idx,
                "kind": "high",
                "val": hi,
                "hy": self._val_to_y(hi),
                "ly": self._val_to_y(hi),
                "name": name,
                "color": col,
            })
            entries.append({
                "band": idx,
                "kind": "low",
                "val": lo,
                "hy": self._val_to_y(lo),
                "ly": self._val_to_y(lo),
                "name": name,
                "color": col,
            })

        # Sort top-to-bottom by raw Y and separate overlapping labels cleanly
        entries.sort(key=lambda e: (float(e["hy"]), 0 if e["kind"] == "high" else 1))
        n = len(entries)
        top_lim = 9.0
        bot_lim = max(top_lim + 10.0, float(self.height()) - 9.0)
        avail = bot_lim - top_lim
        min_gap = min(17.0 if not self._multi else 14.5, avail / max(1, n - 1) if n > 1 else 17.0)

        # Forward pass (push downward)
        for i in range(n):
            y_cur = max(top_lim, min(bot_lim, float(entries[i]["ly"])))
            if i > 0 and y_cur - float(entries[i - 1]["ly"]) < min_gap:
                y_cur = float(entries[i - 1]["ly"]) + min_gap
            entries[i]["ly"] = y_cur

        # Backward pass (clamp to bottom and push upward)
        for i in range(n - 1, -1, -1):
            y_cur = min(bot_lim, float(entries[i]["ly"]))
            if i < n - 1 and float(entries[i + 1]["ly"]) - y_cur < min_gap:
                y_cur = float(entries[i + 1]["ly"]) - min_gap
            entries[i]["ly"] = max(top_lim, y_cur)

        return entries

    def paintEvent(self, event) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing, True)
        t = self._theme
        cx = self.TRACK_X
        y_top = self.PAD_Y
        y_bot = float(self.height()) - self.PAD_Y
        enabled = self.isEnabled()

        # Base vertical groove
        p.setPen(Qt.NoPen)
        p.setBrush(QColor(t.range_groove))
        p.drawRoundedRect(QRectF(cx - 3.0, y_top, 6.0, max(1.0, y_bot - y_top)), 3.0, 3.0)

        # Draw each band's colored bar (active band drawn last so it sits on top)
        draw_order = [i for i in range(len(self._bands)) if i != self._active_idx] + [self._active_idx]
        for idx in draw_order:
            _, lo, hi, col_hex = self._bands[idx]
            yh = self._val_to_y(float(hi))
            yl = self._val_to_y(float(lo))
            col = QColor(str(col_hex) if enabled else t.btn_disabled_fg)
            if self._multi and idx != self._active_idx and enabled:
                col.setAlpha(185)
                bar_w = 6.5
            else:
                bar_w = 7.5
            p.setPen(Qt.NoPen)
            p.setBrush(col)
            p.drawRoundedRect(QRectF(cx - bar_w * 0.5, yh, bar_w, max(2.0, yl - yh)), 3.0, 3.0)

        # Top/Bottom full-range subtle reference ticks on far right (never clipped)
        if self.width() >= 165:
            ref_font = QFont("Monospace", 8)
            p.setFont(ref_font)
            p.setPen(QColor(t.fg_muted if enabled else t.btn_disabled_fg))
            ref_x = self.width() - 48.0
            p.drawText(QRectF(ref_x, 2.0, 44.0, 14.0), Qt.AlignRight | Qt.AlignTop, f"{self.full_max:+.2f}")
            p.drawText(
                QRectF(ref_x, float(self.height()) - 16.0, 44.0, 14.0),
                Qt.AlignRight | Qt.AlignBottom,
                f"{self.full_min:+.2f}",
            )

        # Handles + right-side colored following arrows + Z height readouts
        entries = self._compute_handle_entries()
        val_font = QFont("Monospace", 8 if self._multi else 9)
        val_font.setBold(True)
        p.setFont(val_font)

        # Draw inactive handles first, active handles last so active stands out clearly
        ordered_entries = [e for e in entries if int(e["band"]) != self._active_idx] + [
            e for e in entries if int(e["band"]) == self._active_idx
        ]
        for e in ordered_entries:
            idx = int(e["band"])
            hy = float(e["hy"])
            ly = float(e["ly"])
            val = float(e["val"])
            name = str(e["name"])
            is_active = (idx == self._active_idx)
            col = QColor(str(e["color"]) if enabled else t.btn_disabled_fg)
            if self._multi and not is_active and enabled:
                col.setAlpha(210)

            # Handle thumb on the vertical track (colored border in multi-layer mode)
            hw = self.HANDLE_W if is_active else self.HANDLE_W - 2.0
            hh = self.HANDLE_H if is_active else self.HANDLE_H - 1.0
            border_col = col if (self._multi and enabled) else QColor(t.range_handle_border)
            p.setPen(QPen(border_col, 1.5 if is_active else 1.2))
            p.setBrush(QColor(t.range_handle_bg))
            p.drawRoundedRect(QRectF(cx - hw * 0.5, hy - hh * 0.5, hw, hh), 2.5, 2.5)

            # Right-side following arrow pointing left directly at this handle
            tip_x = cx + self.HANDLE_W * 0.5 + 3.0
            base_x = tip_x + 7.0
            arrow_half = 4.0 if self._multi else 4.5
            arrow = QPolygonF([
                QPointF(tip_x, hy),
                QPointF(base_x, ly - arrow_half),
                QPointF(base_x, ly + arrow_half),
            ])
            p.setPen(Qt.NoPen)
            p.setBrush(col)
            p.drawPolygon(arrow)

            # Z-axis height text to the right of the arrow
            p.setPen(col)
            txt = f"{name} {val:+.2f}m" if (self._multi and name) else f"{val:+.2f} m"
            txt_rect = QRectF(base_x + 4.0, ly - 8.5, 96.0, 17.0)
            p.drawText(txt_rect, Qt.AlignLeft | Qt.AlignVCenter, txt)

    def _hit_test(self, x: float, y: float) -> Tuple[int, Optional[str]]:
        """Find which (band_idx, mode) is under (x, y), prioritizing active band handles."""
        entries = self._compute_handle_entries()
        # Check handles (or their right-side arrow/label) first — active band gets priority on ties
        best: Optional[Tuple[float, int, str]] = None
        for e in entries:
            idx = int(e["band"])
            hy = float(e["hy"])
            ly = float(e["ly"])
            kind = str(e["kind"])
            d = abs(y - ly) if x > self.TRACK_X + 10.0 else abs(y - hy)
            if d <= 8.5:
                prio = d - (1.0 if idx == self._active_idx else 0.0)
                if best is None or prio < best[0]:
                    best = (prio, idx, kind)
        if best is not None:
            return best[1], best[2]

        # Check inside any band body (active band first)
        order = [self._active_idx] + [i for i in range(len(self._bands)) if i != self._active_idx]
        for idx in order:
            yh = self._val_to_y(float(self._bands[idx][2]))
            yl = self._val_to_y(float(self._bands[idx][1]))
            if yh <= y <= yl:
                return idx, "band"

        # Fallback: nearest handle among all bands
        nearest = min(entries, key=lambda e: abs(y - float(e["hy"])))
        return int(nearest["band"]), str(nearest["kind"])

    def mousePressEvent(self, event) -> None:
        if not self.isEnabled() or event.button() != Qt.LeftButton:
            return
        x = float(event.pos().x())
        y = float(event.pos().y())
        idx, mode = self._hit_test(x, y)
        if mode is None or idx < 0:
            return

        if idx != self._active_idx:
            self._active_idx = idx
            self.activeBandChanged.emit(idx)
            self.update()

        self._drag_band_idx = idx
        self._drag_mode = mode
        self._drag_start_y = y
        self._drag_start_vals = (float(self._bands[idx][1]), float(self._bands[idx][2]))
        if mode == "band":
            self.setCursor(Qt.ClosedHandCursor)
        else:
            self._update_from_y(y)

    def mouseMoveEvent(self, event) -> None:
        x = float(event.pos().x())
        y = float(event.pos().y())
        if self._drag_mode is None:
            if not self.isEnabled():
                self.unsetCursor()
                return
            _, mode = self._hit_test(x, y)
            if mode in ("low", "high"):
                self.setCursor(Qt.SizeVerCursor)
            elif mode == "band":
                self.setCursor(Qt.OpenHandCursor)
            else:
                self.setCursor(Qt.PointingHandCursor)
            return
        self._update_from_y(y)

    def mouseReleaseEvent(self, event) -> None:
        self._drag_mode = None
        self._drag_band_idx = -1
        if self.isEnabled():
            self.setCursor(Qt.ArrowCursor)

    def _update_from_y(self, y: float) -> None:
        idx = self._drag_band_idx
        if not (0 <= idx < len(self._bands)):
            return
        min_gap = 0.05
        lo_cur = float(self._bands[idx][1])
        hi_cur = float(self._bands[idx][2])
        if self._drag_mode == "low":
            v = self._y_to_val(y)
            self.set_band_range(idx, min(v, hi_cur - min_gap), hi_cur, emit=True)
        elif self._drag_mode == "high":
            v = self._y_to_val(y)
            self.set_band_range(idx, lo_cur, max(v, lo_cur + min_gap), emit=True)
        elif self._drag_mode == "band":
            dv = self._y_to_val(y) - self._y_to_val(self._drag_start_y)
            lo0, hi0 = self._drag_start_vals
            band = hi0 - lo0
            lo = max(self.full_min, min(self.full_max - band, lo0 + dv))
            self.set_band_range(idx, lo, lo + band, emit=True)


class PcdStagePanel(QWidget):
    """Non-destructive PCL optimization pipeline + 2D/2.5D/Multi-Layer raster toolbar (no scrollbars)."""

    MODE_2D = "2d"
    MODE_25D = "25d"
    MODE_MULTI = "multi"

    openPcdRequested = pyqtSignal()
    applyPipelineRequested = pyqtSignal()
    previewParamsChanged = pyqtSignal()
    savePcdRequested = pyqtSignal()
    nextStageRequested = pyqtSignal()

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setObjectName("sidebar")

        self._mode: str = self.MODE_2D
        self._loaded: bool = False
        self._outlier_method: str = "sor"  # "sor" | "ror" (enabled via chk_outlier)
        self._mode_buttons: Dict[str, QPushButton] = {}
        self._outlier_buttons: Dict[str, QPushButton] = {}
        self._layer_buttons: List[QPushButton] = []
        self._z_bounds: Tuple[float, float] = (-0.20, 2.00)
        self._layers: List[SliceLayer] = [
            SliceLayer("L1", 0.10, 1.40),
            SliceLayer("L2", 2.80, 4.10),
        ]
        self._active_layer_idx: int = 0

        lay = QVBoxLayout(self)
        lay.setContentsMargins(8, 7, 8, 7)
        lay.setSpacing(5)

        # Header
        hdr = QLabel("阶段 1 · PCD 优化 (PCL)")
        hdr.setObjectName("stageHeader")
        lay.addWidget(hdr)

        # 1. File bar + point count
        self.btn_open_pcd = QPushButton("打开 .pcd 点云")
        self.btn_open_pcd.setIcon(make_icon("pcd_load", size=16))
        self.btn_open_pcd.setFixedHeight(30)
        self.btn_open_pcd.clicked.connect(self.openPcdRequested.emit)
        lay.addWidget(self.btn_open_pcd)

        self.lbl_info = QLabel("未加载点云")
        self.lbl_info.setObjectName("mutedInfo")
        lay.addWidget(self.lbl_info)

        # 2. Non-destructive PCL Filter Pipeline (always recomputes from raw PCD)
        lay.addWidget(self._section_label("PCL 优化管线（基于原图重算）"))

        # (a) VoxelGrid
        vox_row = QHBoxLayout()
        vox_row.setSpacing(4)
        self.chk_voxel = QCheckBox("Voxel")
        self.chk_voxel.setChecked(True)
        self.chk_voxel.setToolTip("pcl::VoxelGrid 体素降采样")
        self.chk_voxel.toggled.connect(self._sync_pipeline_enabled)
        self.spn_voxel = self._dspin(0.01, 0.50, 0.01, 2, 0.05, "m", "体素边长 leaf_size")
        vox_row.addWidget(self.chk_voxel)
        vox_row.addWidget(self.spn_voxel, 1)
        lay.addLayout(vox_row)

        # (b) SACSegmentation (RANSAC ground leveling)
        lvl_row = QHBoxLayout()
        lvl_row.setSpacing(4)
        self.chk_level = QCheckBox("地面校平")
        self.chk_level.setChecked(False)
        self.chk_level.setToolTip("pcl::SACSegmentation RANSAC 拟合地面拉平并归零 Z=0")
        self.chk_level.toggled.connect(self._sync_pipeline_enabled)
        self.spn_ground_d = self._dspin(0.01, 0.30, 0.01, 2, 0.05, "m", "平面内点距离阈值")
        lvl_row.addWidget(self.chk_level)
        lvl_row.addWidget(self.spn_ground_d, 1)
        lay.addLayout(lvl_row)

        # (c) Yaw rotation
        rot_row = QHBoxLayout()
        rot_row.setSpacing(4)
        self.chk_rotate = QCheckBox("水平旋转")
        self.chk_rotate.setChecked(False)
        self.chk_rotate.setToolTip("绕 Z 轴旋转拉正墙面")
        self.chk_rotate.toggled.connect(self._sync_pipeline_enabled)
        self.spn_yaw = self._dspin(-180.0, 180.0, 1.0, 1, 0.0, "°", "旋转角度")
        rot_row.addWidget(self.chk_rotate)
        rot_row.addWidget(self.spn_yaw, 1)
        lay.addLayout(rot_row)

        # (d) Outlier Removal: [Checkbox 去噪] + [SOR | ROR], params always visible to avoid layout jumps
        out_row = QHBoxLayout()
        out_row.setSpacing(4)
        self.chk_outlier = QCheckBox("去噪")
        self.chk_outlier.setChecked(False)
        self.chk_outlier.setToolTip("启用离群点滤波（勾选后可选 SOR / ROR 并调参）")
        self.chk_outlier.toggled.connect(self._sync_pipeline_enabled)
        out_row.addWidget(self.chk_outlier)
        self.outlier_group = QButtonGroup(self)
        self.outlier_group.setExclusive(True)
        for oid, olbl, otip in [
            ("sor", "SOR", "pcl::StatisticalOutlierRemoval 统计离群滤波（去毛刺浮噪）"),
            ("ror", "ROR", "pcl::RadiusOutlierRemoval 半径离群滤波（去孤立散点）"),
        ]:
            ob = QPushButton(olbl)
            ob.setObjectName("presetBtn")
            ob.setCheckable(True)
            ob.setFixedHeight(25)
            ob.setToolTip(otip)
            ob.clicked.connect(lambda checked, m=oid: self._select_outlier_method(m))
            self.outlier_group.addButton(ob)
            self._outlier_buttons[oid] = ob
            out_row.addWidget(ob, 1)
        self._outlier_buttons["sor"].setChecked(True)
        lay.addLayout(out_row)

        # Outlier parameter row (always visible, disabled when chk_outlier is unchecked)
        self.outlier_param_box = QWidget(self)
        op_lay = QHBoxLayout(self.outlier_param_box)
        op_lay.setContentsMargins(0, 0, 0, 0)
        op_lay.setSpacing(4)
        self.spn_sor_k = self._ispin(5, 100, 20, "K", "SOR 邻域点数 mean_k")
        self.spn_sor_std = self._dspin(0.3, 5.0, 0.2, 1, 2.0, "σ", "SOR 标准差倍数 std_mul")
        self.spn_ror_r = self._dspin(0.05, 1.0, 0.05, 2, 0.20, "m", "ROR 搜索半径")
        self.spn_ror_n = self._ispin(2, 30, 5, "点", "ROR 半径内最少邻居数")
        for w in (self.spn_sor_k, self.spn_sor_std, self.spn_ror_r, self.spn_ror_n):
            op_lay.addWidget(w, 1)
        self.spn_ror_r.setVisible(False)
        self.spn_ror_n.setVisible(False)
        lay.addWidget(self.outlier_param_box)

        # (e) Euclidean Cluster ghost removal
        cl_row = QHBoxLayout()
        cl_row.setSpacing(4)
        self.chk_cluster = QCheckBox("聚类去鬼影")
        self.chk_cluster.setChecked(False)
        self.chk_cluster.setToolTip("pcl::EuclideanClusterExtraction：剔除障碍带中点数少于阈值的独立小团块")
        self.chk_cluster.toggled.connect(self._sync_pipeline_enabled)
        self.spn_cluster_pts = self._ispin(5, 300, 30, "点", "保留团块的最少点数")
        cl_row.addWidget(self.chk_cluster)
        cl_row.addWidget(self.spn_cluster_pts, 1)
        lay.addLayout(cl_row)

        # Apply & Recompute button
        self.btn_apply_pipeline = QPushButton("应用参数并刷新")
        self.btn_apply_pipeline.setObjectName("tealBtn")
        self.btn_apply_pipeline.setFixedHeight(30)
        self.btn_apply_pipeline.setToolTip("按勾选的 PCL 管线从原始点云重新计算并刷新 3D 与栅格预览")
        self.btn_apply_pipeline.clicked.connect(self.applyPipelineRequested.emit)
        lay.addWidget(self.btn_apply_pipeline)

        lay.addWidget(self._sep())

        # 3. Raster Generation Mode (2D | 2.5D | 多层)
        lay.addWidget(self._section_label("栅格生成模式（右上角预览）"))
        m_row = QHBoxLayout()
        m_row.setSpacing(4)
        self.mode_group = QButtonGroup(self)
        self.mode_group.setExclusive(True)
        for mid, lbl, tip in [
            (self.MODE_2D, "2D", "2D 平面栅格：按高度区间双滑块压制"),
            (self.MODE_25D, "2.5D", "2.5D 坡度栅格：兼容斜坡与起伏地面"),
            (self.MODE_MULTI, "多层", "多层切片栅格：多层楼垂直重叠切片，右侧竖排预览"),
        ]:
            btn = QPushButton(lbl)
            btn.setObjectName("presetBtn")
            btn.setCheckable(True)
            btn.setFixedHeight(28)
            btn.setToolTip(tip)
            btn.clicked.connect(lambda checked, m=mid: self.set_mode(m))
            self.mode_group.addButton(btn)
            self._mode_buttons[mid] = btn
            m_row.addWidget(btn, 1)
        self._mode_buttons[self.MODE_2D].setChecked(True)
        lay.addLayout(m_row)

        # 4. Mode-Specific Controls Stack
        self.param_stack = QStackedWidget(self)

        # Page 0: 2D Mode -> Dual-handle vertical Z slider
        p2d = QWidget()
        l2d = QVBoxLayout(p2d)
        l2d.setContentsMargins(0, 2, 0, 0)
        l2d.setSpacing(2)
        self.lbl_2d_z = QLabel("Z 切片厚度: 1.10 m")
        self.lbl_2d_z.setObjectName("mutedInfo")
        self.slider_2d_z = VerticalRangeSlider(p2d, height=136)
        self.slider_2d_z.rangeChanged.connect(self._on_2d_slider_changed)
        l2d.addWidget(self.lbl_2d_z)
        l2d.addWidget(self.slider_2d_z)
        self.param_stack.addWidget(p2d)

        # Page 1: 2.5D Mode -> Intuitive Robot Physical Parameters
        p25d = QWidget()
        f25d = QFormLayout(p25d)
        f25d.setContentsMargins(0, 2, 0, 0)
        f25d.setSpacing(5)
        self.spn_step_h = self._dspin(0.02, 0.60, 0.02, 2, 0.08, "m", "相邻格高差 ≤ 此值（斜坡）判为可通行，超过判为障碍")
        self.spn_step_h.valueChanged.connect(self._emit_preview_changed)
        self.spn_clr_h = self._dspin(0.20, 3.00, 0.05, 2, 0.60, "m", "机器人净空身高：离脚下地面高于此值的横梁/天花板忽略")
        self.spn_clr_h.valueChanged.connect(self._emit_preview_changed)
        f25d.addRow("越障高差", self.spn_step_h)
        f25d.addRow("机身身高", self.spn_clr_h)
        self.param_stack.addWidget(p25d)

        # Page 2: Multi-Layer Mode -> Layer Count + Layer Switcher + Dual-Handle Slider
        pmulti = QWidget()
        lm = QVBoxLayout(pmulti)
        lm.setContentsMargins(0, 2, 0, 0)
        lm.setSpacing(4)
        cnt_row = QHBoxLayout()
        cnt_row.setSpacing(6)
        lbl_cnt = QLabel("切片层数")
        self.spn_layer_count = self._ispin(2, 4, 2, "层", "自动将总高度均分为 N 层，再逐层用滑块微调")
        self.spn_layer_count.valueChanged.connect(self._on_layer_count_changed)
        cnt_row.addWidget(lbl_cnt)
        cnt_row.addWidget(self.spn_layer_count, 1)
        lm.addLayout(cnt_row)

        self.layer_btn_row = QHBoxLayout()
        self.layer_btn_row.setSpacing(4)
        self.layer_btn_group = QButtonGroup(self)
        self.layer_btn_group.setExclusive(True)
        lm.addLayout(self.layer_btn_row)

        self.lbl_ml_z = QLabel("L1 厚度: 1.30 m")
        self.lbl_ml_z.setObjectName("mutedInfo")
        self.slider_ml_z = VerticalRangeSlider(pmulti, height=144, multi=True)
        self.slider_ml_z.bandChanged.connect(self._on_ml_band_changed)
        self.slider_ml_z.activeBandChanged.connect(self._on_ml_active_band_changed)
        lm.addWidget(self.lbl_ml_z)
        lm.addWidget(self.slider_ml_z)
        self.param_stack.addWidget(pmulti)

        lay.addWidget(self.param_stack)

        # 5. Common Resolution & Min Points (single compact row)
        res_row = QHBoxLayout()
        res_row.setSpacing(4)
        self.spn_res = self._dspin(0.01, 0.50, 0.01, 3, 0.05, "m", "输出栅格分辨率 (m/px)")
        self.spn_res.valueChanged.connect(self._emit_preview_changed)
        self.spn_min_pts = self._ispin(1, 50, 2, "点", "单像素判定为障碍的最少点数")
        self.spn_min_pts.valueChanged.connect(self._emit_preview_changed)
        lbl_r = QLabel("分辨")
        res_row.addWidget(lbl_r)
        res_row.addWidget(self.spn_res, 1)
        res_row.addWidget(self.spn_min_pts)
        lay.addLayout(res_row)

        lay.addStretch(1)
        lay.addWidget(self._sep())

        # 6. Bottom Stage Actions
        self.btn_save_pcd = QPushButton("保存优化后 .pcd")
        self.btn_save_pcd.setIcon(make_icon("save", size=16))
        self.btn_save_pcd.setFixedHeight(30)
        self.btn_save_pcd.clicked.connect(self.savePcdRequested.emit)
        lay.addWidget(self.btn_save_pcd)

        self.btn_next = QPushButton("下一项：压成栅格")
        self.btn_next.setObjectName("primaryBtn")
        self.btn_next.setIcon(make_icon("next_stage", color="#ffffff", size=16))
        self.btn_next.setFixedHeight(32)
        self.btn_next.clicked.connect(self.nextStageRequested.emit)
        lay.addWidget(self.btn_next)

        self._rebuild_layer_buttons()
        self.set_loaded(False)

    @staticmethod
    def _dspin(lo: float, hi: float, step: float, dec: int, val: float, suffix: str, tip: str) -> QDoubleSpinBox:
        s = QDoubleSpinBox()
        s.setRange(lo, hi)
        s.setSingleStep(step)
        s.setDecimals(dec)
        s.setValue(val)
        s.setSuffix(suffix)
        s.setToolTip(tip)
        return s

    @staticmethod
    def _ispin(lo: int, hi: int, val: int, suffix: str, tip: str) -> QSpinBox:
        s = QSpinBox()
        s.setRange(lo, hi)
        s.setValue(val)
        s.setSuffix(suffix)
        s.setToolTip(tip)
        return s

    @staticmethod
    def _sep() -> QFrame:
        line = QFrame()
        line.setObjectName("sepLine")
        line.setFrameShape(QFrame.HLine)
        return line

    @staticmethod
    def _section_label(text: str) -> QLabel:
        lbl = QLabel(text)
        lbl.setObjectName("sectionLabel")
        return lbl

    def apply_theme(self, theme: ThemePalette) -> None:
        self.slider_2d_z.set_theme(theme)
        self.slider_ml_z.set_theme(theme)
        self.btn_open_pcd.setIcon(make_icon("pcd_load", color=theme.icon_color, size=16))
        self.btn_save_pcd.setIcon(make_icon("save", color=theme.icon_color, size=16))
        self.btn_next.setIcon(make_icon("next_stage", color="#ffffff", size=16))

    # ------------------------------------------------------------------
    # Properties & Pipeline Config
    # ------------------------------------------------------------------
    @property
    def mode(self) -> str:
        return self._mode

    @property
    def layers(self) -> List[SliceLayer]:
        return list(self._layers)

    @property
    def active_layer_index(self) -> int:
        return self._active_layer_idx

    def active_z_range(self) -> Tuple[float, float]:
        if self._mode == self.MODE_MULTI and 0 <= self._active_layer_idx < len(self._layers):
            ly = self._layers[self._active_layer_idx]
            return float(ly.z_min), float(ly.z_max)
        return float(self.slider_2d_z.low), float(self.slider_2d_z.high)

    def build_pipeline_config(self) -> PcdPipelineConfig:
        z0, z1 = self.active_z_range()
        return PcdPipelineConfig(
            voxel_enabled=self.chk_voxel.isChecked(),
            voxel_size=float(self.spn_voxel.value()),
            level_ground_enabled=self.chk_level.isChecked(),
            ground_dist_thresh=float(self.spn_ground_d.value()),
            rotate_enabled=self.chk_rotate.isChecked(),
            yaw_deg=float(self.spn_yaw.value()),
            outlier_mode=(self._outlier_method if self.chk_outlier.isChecked() else "none"),
            sor_nb_k=int(self.spn_sor_k.value()),
            sor_std_ratio=float(self.spn_sor_std.value()),
            ror_radius=float(self.spn_ror_r.value()),
            ror_min_pts=int(self.spn_ror_n.value()),
            cluster_ghost_enabled=self.chk_cluster.isChecked(),
            cluster_eps=0.20,
            cluster_min_pts=int(self.spn_cluster_pts.value()),
            cluster_z_min=z0,
            cluster_z_max=z1,
        )

    # ------------------------------------------------------------------
    # Handlers
    # ------------------------------------------------------------------
    def _select_outlier_method(self, method: str) -> None:
        if method not in ("sor", "ror"):
            return
        self._outlier_method = method
        self._outlier_buttons[method].setChecked(True)
        self.spn_sor_k.setVisible(method == "sor")
        self.spn_sor_std.setVisible(method == "sor")
        self.spn_ror_r.setVisible(method == "ror")
        self.spn_ror_n.setVisible(method == "ror")
        self._sync_pipeline_enabled()

    def set_outlier_mode(self, mode: str) -> None:
        if mode not in ("none", "sor", "ror"):
            return
        if mode == "none":
            self.chk_outlier.setChecked(False)
        else:
            self._select_outlier_method(mode)
            self.chk_outlier.setChecked(True)
        self._sync_pipeline_enabled()

    def _sync_pipeline_enabled(self) -> None:
        en = self._loaded
        self.spn_voxel.setEnabled(en and self.chk_voxel.isChecked())
        self.spn_ground_d.setEnabled(en and self.chk_level.isChecked())
        self.spn_yaw.setEnabled(en and self.chk_rotate.isChecked())
        out_en = en and self.chk_outlier.isChecked()
        for b in self._outlier_buttons.values():
            b.setEnabled(out_en)
        self.spn_sor_k.setEnabled(out_en)
        self.spn_sor_std.setEnabled(out_en)
        self.spn_ror_r.setEnabled(out_en)
        self.spn_ror_n.setEnabled(out_en)
        self.spn_cluster_pts.setEnabled(en and self.chk_cluster.isChecked())

    def set_mode(self, mode: str) -> None:
        if mode not in (self.MODE_2D, self.MODE_25D, self.MODE_MULTI):
            return
        self._mode = mode
        self._mode_buttons[mode].setChecked(True)
        self.param_stack.setCurrentIndex({self.MODE_2D: 0, self.MODE_25D: 1, self.MODE_MULTI: 2}[mode])
        self._emit_preview_changed()

    def _on_2d_slider_changed(self, lo: float, hi: float) -> None:
        self.lbl_2d_z.setText(f"Z 切片厚度: {hi - lo:.2f} m")
        self._emit_preview_changed()

    def _auto_split_layers(self, count: int) -> None:
        z0, z1 = self._z_bounds
        span = max(0.4, z1 - z0)
        step = span / float(count)
        new_layers: List[SliceLayer] = []
        for i in range(count):
            lo = round(z0 + i * step + min(0.12, step * 0.12), 2)
            hi = round(z0 + (i + 1) * step - min(0.08, step * 0.08), 2)
            if hi <= lo + 0.05:
                hi = round(lo + 0.10, 2)
            new_layers.append(SliceLayer(f"L{i + 1}", lo, hi))
        self._layers = new_layers
        self._active_layer_idx = 0
        self._rebuild_layer_buttons()

    @staticmethod
    def _color_dot_icon(hex_color: str, size: int = 10) -> QIcon:
        pix = QPixmap(size, size)
        pix.fill(Qt.transparent)
        p = QPainter(pix)
        p.setRenderHint(QPainter.Antialiasing, True)
        p.setPen(Qt.NoPen)
        p.setBrush(QColor(hex_color))
        p.drawEllipse(1, 1, size - 2, size - 2)
        p.end()
        return QIcon(pix)

    def _rebuild_layer_buttons(self) -> None:
        for b in self._layer_buttons:
            self.layer_btn_group.removeButton(b)
            self.layer_btn_row.removeWidget(b)
            b.hide()
            b.setParent(None)
            b.deleteLater()
        self._layer_buttons.clear()

        for idx, ly in enumerate(self._layers):
            b = QPushButton(ly.name)
            b.setObjectName("presetBtn")
            b.setIcon(self._color_dot_icon(layer_color(idx)))
            b.setCheckable(True)
            b.setFixedHeight(22)
            b.clicked.connect(lambda checked, i=idx: self.select_layer(i))
            self.layer_btn_group.addButton(b)
            self.layer_btn_row.addWidget(b)
            self._layer_buttons.append(b)
        if self._layer_buttons:
            self._active_layer_idx = max(0, min(self._active_layer_idx, len(self._layer_buttons) - 1))
            self._layer_buttons[self._active_layer_idx].setChecked(True)
            self._sync_ml_slider()

    def _sync_ml_slider(self) -> None:
        bands = [(ly.name, ly.z_min, ly.z_max, layer_color(i)) for i, ly in enumerate(self._layers)]
        self.slider_ml_z.set_bands(bands, active_index=self._active_layer_idx)
        if 0 <= self._active_layer_idx < len(self._layers):
            ly = self._layers[self._active_layer_idx]
            self.lbl_ml_z.setText(f"{ly.name} 厚度: {ly.z_max - ly.z_min:.2f} m")

    def _on_layer_count_changed(self, count: int) -> None:
        self._auto_split_layers(int(count))
        self._emit_preview_changed()

    def select_layer(self, index: int) -> None:
        if 0 <= index < len(self._layers):
            self._active_layer_idx = index
            if index < len(self._layer_buttons):
                self._layer_buttons[index].setChecked(True)
            self.slider_ml_z.set_active_band(index)
            ly = self._layers[index]
            self.lbl_ml_z.setText(f"{ly.name} 厚度: {ly.z_max - ly.z_min:.2f} m")
            self._emit_preview_changed()

    def _on_ml_active_band_changed(self, index: int) -> None:
        if 0 <= index < len(self._layers):
            self._active_layer_idx = index
            if index < len(self._layer_buttons):
                self._layer_buttons[index].setChecked(True)
            ly = self._layers[index]
            self.lbl_ml_z.setText(f"{ly.name} 厚度: {ly.z_max - ly.z_min:.2f} m")
            self._emit_preview_changed()

    def _on_ml_band_changed(self, index: int, lo: float, hi: float) -> None:
        if 0 <= index < len(self._layers):
            ly = self._layers[index]
            ly.z_min = float(lo)
            ly.z_max = float(hi)
            if index == self._active_layer_idx:
                self.lbl_ml_z.setText(f"{ly.name} 厚度: {hi - lo:.2f} m")
            self._emit_preview_changed()

    def _emit_preview_changed(self) -> None:
        self.previewParamsChanged.emit()

    def update_z_bounds(self, z_min: float, z_max: float, reset_selection: bool = False) -> None:
        self._z_bounds = (float(z_min), float(z_max))
        self.slider_2d_z.set_bounds(z_min, z_max, reset_selection=reset_selection)
        self.lbl_2d_z.setText(f"Z 切片厚度: {self.slider_2d_z.high - self.slider_2d_z.low:.2f} m")
        self.slider_ml_z.set_bounds(z_min, z_max, reset_selection=False)
        if reset_selection:
            self._auto_split_layers(int(self.spn_layer_count.value()))
        else:
            self._sync_ml_slider()

    def set_loaded(
        self,
        loaded: bool,
        name: str = "",
        raw_points: int = 0,
        cur_points: int = 0,
        z_min: Optional[float] = None,
        z_max: Optional[float] = None,
    ) -> None:
        if loaded:
            if cur_points != raw_points and raw_points > 0:
                self.lbl_info.setText(f"{name} · {raw_points:,}→{cur_points:,}")
            else:
                self.lbl_info.setText(f"{name} · {cur_points:,} 点")
            self.lbl_info.setToolTip(f"{name}\n原始 {raw_points:,} 点 → 当前 {cur_points:,} 点")
        else:
            self.lbl_info.setText("未加载点云")
            self.lbl_info.setToolTip("")

        if z_min is not None and z_max is not None:
            self.update_z_bounds(z_min, z_max, reset_selection=True)

        self._loaded = bool(loaded)
        for w in (
            self.chk_voxel,
            self.chk_level,
            self.chk_rotate,
            self.chk_outlier,
            self.chk_cluster,
            self.btn_apply_pipeline,
            *self._mode_buttons.values(),
            self.slider_2d_z,
            self.spn_step_h, self.spn_clr_h,
            self.spn_layer_count, self.slider_ml_z,
            *self._layer_buttons,
            self.spn_res, self.spn_min_pts,
            self.btn_save_pcd, self.btn_next,
        ):
            w.setEnabled(loaded)
        self._sync_pipeline_enabled()
