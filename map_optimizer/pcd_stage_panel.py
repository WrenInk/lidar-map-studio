"""Left-sidebar drawer panel for Stage 1: Non-destructive PCL Optimization & 2D/2.5D/Multi-Layer Grid."""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

from PyQt5.QtCore import QPointF, QRectF, Qt, pyqtSignal
from PyQt5.QtGui import QColor, QPainter, QPen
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


class HorizontalRangeSlider(QWidget):
    """Compact horizontal dual-handle Z-range slider (supports dragging low, high, or middle band)."""

    rangeChanged = pyqtSignal(float, float)

    PAD_X = 8
    HANDLE_W = 10

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setFixedHeight(26)
        self.setMouseTracking(True)

        self.full_min: float = -0.20
        self.full_max: float = 2.00
        self.low: float = 0.10
        self.high: float = 1.20

        self._drag_mode: Optional[str] = None  # "low" | "high" | "band"
        self._drag_start_x: float = 0.0
        self._drag_start_vals: Tuple[float, float] = (self.low, self.high)

    def set_bounds(self, z_min: float, z_max: float, reset_selection: bool = False) -> None:
        z0 = float(z_min)
        z1 = float(z_max)
        if z1 - z0 < 0.10:
            z1 = z0 + 0.10
        self.full_min = z0
        self.full_max = z1
        if reset_selection:
            self.low = min(z1 - 0.05, z0 + 0.15)
            self.high = min(z1, z0 + 1.50)
        else:
            self.low = max(z0, min(z1 - 0.05, self.low))
            self.high = max(self.low + 0.05, min(z1, self.high))
        self.update()

    def set_range(self, low: float, high: float, emit: bool = False) -> None:
        lo = max(self.full_min, min(self.full_max - 0.05, float(low)))
        hi = max(lo + 0.05, min(self.full_max, float(high)))
        self.low = round(lo, 2)
        self.high = round(hi, 2)
        self.update()
        if emit:
            self.rangeChanged.emit(self.low, self.high)

    def _val_to_x(self, val: float) -> float:
        span = max(0.05, self.full_max - self.full_min)
        usable = max(10.0, float(self.width() - 2 * self.PAD_X))
        t = (val - self.full_min) / span
        return self.PAD_X + t * usable

    def _x_to_val(self, x: float) -> float:
        usable = max(10.0, float(self.width() - 2 * self.PAD_X))
        t = max(0.0, min(1.0, (x - self.PAD_X) / usable))
        return self.full_min + t * (self.full_max - self.full_min)

    def paintEvent(self, event) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing, True)
        cy = self.height() * 0.5
        x0 = self.PAD_X
        x1 = self.width() - self.PAD_X
        xl = self._val_to_x(self.low)
        xh = self._val_to_x(self.high)

        # Base groove
        p.setPen(Qt.NoPen)
        p.setBrush(QColor("#363f4d"))
        p.drawRoundedRect(QRectF(x0, cy - 3.0, max(1.0, x1 - x0), 6.0), 3.0, 3.0)

        # Active orange Z band
        p.setBrush(QColor("#f97316"))
        p.drawRoundedRect(QRectF(xl, cy - 3.5, max(2.0, xh - xl), 7.0), 3.0, 3.0)

        # Low & High handles
        for hx in (xl, xh):
            p.setPen(QPen(QColor("#e2e8f0"), 1.3))
            p.setBrush(QColor("#1f2937"))
            p.drawRoundedRect(QRectF(hx - 4.5, cy - 8.0, 9.0, 16.0), 2.5, 2.5)

    def mousePressEvent(self, event) -> None:
        if not self.isEnabled() or event.button() != Qt.LeftButton:
            return
        x = float(event.pos().x())
        xl = self._val_to_x(self.low)
        xh = self._val_to_x(self.high)
        if abs(x - xl) <= 9.0:
            self._drag_mode = "low"
        elif abs(x - xh) <= 9.0:
            self._drag_mode = "high"
        elif xl < x < xh:
            self._drag_mode = "band"
        else:
            self._drag_mode = "low" if abs(x - xl) < abs(x - xh) else "high"
        self._drag_start_x = x
        self._drag_start_vals = (self.low, self.high)
        if self._drag_mode in ("low", "high"):
            self._update_from_x(x)

    def mouseMoveEvent(self, event) -> None:
        if self._drag_mode is None:
            return
        self._update_from_x(float(event.pos().x()))

    def mouseReleaseEvent(self, event) -> None:
        self._drag_mode = None

    def _update_from_x(self, x: float) -> None:
        min_gap = 0.05
        if self._drag_mode == "low":
            v = self._x_to_val(x)
            self.set_range(min(v, self.high - min_gap), self.high, emit=True)
        elif self._drag_mode == "high":
            v = self._x_to_val(x)
            self.set_range(self.low, max(v, self.low + min_gap), emit=True)
        elif self._drag_mode == "band":
            dv = self._x_to_val(x) - self._x_to_val(self._drag_start_x)
            lo0, hi0 = self._drag_start_vals
            band = hi0 - lo0
            lo = max(self.full_min, min(self.full_max - band, lo0 + dv))
            self.set_range(lo, lo + band, emit=True)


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
        self._outlier_mode: str = "none"  # "none" | "sor" | "ror"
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
        hdr.setStyleSheet(
            "color: #38bdf8; font-size: 11.5px; font-weight: 600; "
            "padding: 3px 6px; background-color: #1b2838; border-radius: 4px;"
        )
        lay.addWidget(hdr)

        # 1. File bar + point count
        self.btn_open_pcd = QPushButton("打开 .pcd 点云")
        self.btn_open_pcd.setIcon(make_icon("pcd_load", size=15))
        self.btn_open_pcd.setFixedHeight(26)
        self.btn_open_pcd.clicked.connect(self.openPcdRequested.emit)
        lay.addWidget(self.btn_open_pcd)

        self.lbl_info = QLabel("未加载点云")
        self.lbl_info.setStyleSheet("color: #94a3b8; font-size: 10.5px; font-family: monospace;")
        lay.addWidget(self.lbl_info)

        # 2. Non-destructive PCL Filter Pipeline (always recomputes from raw PCD)
        lay.addWidget(self._section_label("PCL 优化管线（基于原图重算）"))

        # (a) VoxelGrid
        vox_row = QHBoxLayout()
        vox_row.setSpacing(4)
        self.chk_voxel = QCheckBox("Voxel")
        self.chk_voxel.setChecked(True)
        self.chk_voxel.setToolTip("pcl::VoxelGrid 体素降采样")
        self.chk_voxel.setStyleSheet("font-size: 11px; color: #e2e8f0;")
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
        self.chk_level.setStyleSheet("font-size: 11px; color: #e2e8f0;")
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
        self.chk_rotate.setStyleSheet("font-size: 11px; color: #e2e8f0;")
        self.spn_yaw = self._dspin(-180.0, 180.0, 1.0, 1, 0.0, "°", "旋转角度")
        rot_row.addWidget(self.chk_rotate)
        rot_row.addWidget(self.spn_yaw, 1)
        lay.addLayout(rot_row)

        # (d) Outlier Removal: Off | SOR | ROR
        out_row = QHBoxLayout()
        out_row.setSpacing(3)
        lbl_out = QLabel("去噪")
        lbl_out.setStyleSheet("font-size: 11px; color: #cbd5e1;")
        out_row.addWidget(lbl_out)
        self.outlier_group = QButtonGroup(self)
        self.outlier_group.setExclusive(True)
        for oid, olbl, otip in [
            ("none", "关", "关闭离群点滤波"),
            ("sor", "SOR", "pcl::StatisticalOutlierRemoval 统计离群滤波（去毛刺浮噪）"),
            ("ror", "ROR", "pcl::RadiusOutlierRemoval 半径离群滤波（去孤立散点）"),
        ]:
            ob = QPushButton(olbl)
            ob.setObjectName("presetBtn")
            ob.setCheckable(True)
            ob.setFixedHeight(22)
            ob.setToolTip(otip)
            ob.clicked.connect(lambda checked, m=oid: self.set_outlier_mode(m))
            self.outlier_group.addButton(ob)
            self._outlier_buttons[oid] = ob
            out_row.addWidget(ob, 1)
        self._outlier_buttons["none"].setChecked(True)
        lay.addLayout(out_row)

        # Outlier parameter row (compact, switches between SOR & ROR)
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
        self.outlier_param_box.setVisible(False)
        lay.addWidget(self.outlier_param_box)

        # (e) Euclidean Cluster ghost removal
        cl_row = QHBoxLayout()
        cl_row.setSpacing(4)
        self.chk_cluster = QCheckBox("聚类去鬼影")
        self.chk_cluster.setChecked(False)
        self.chk_cluster.setToolTip("pcl::EuclideanClusterExtraction：剔除障碍带中点数少于阈值的独立小团块")
        self.chk_cluster.setStyleSheet("font-size: 11px; color: #e2e8f0;")
        self.spn_cluster_pts = self._ispin(5, 300, 30, "点", "保留团块的最少点数")
        cl_row.addWidget(self.chk_cluster)
        cl_row.addWidget(self.spn_cluster_pts, 1)
        lay.addLayout(cl_row)

        # Apply & Recompute button
        self.btn_apply_pipeline = QPushButton("应用参数并刷新")
        self.btn_apply_pipeline.setFixedHeight(27)
        self.btn_apply_pipeline.setToolTip("按勾选的 PCL 管线从原始点云重新计算并刷新 3D 与栅格预览")
        self.btn_apply_pipeline.setStyleSheet(
            "QPushButton { background-color: #0f766e; border: 1px solid #14b8a6; font-weight: 600; }"
            "QPushButton:hover { background-color: #0d9488; }"
        )
        self.btn_apply_pipeline.clicked.connect(self.applyPipelineRequested.emit)
        lay.addWidget(self.btn_apply_pipeline)

        lay.addWidget(self._sep())

        # 3. Raster Generation Mode (2D | 2.5D | Multi-Layer)
        lay.addWidget(self._section_label("栅格生成模式（右上角实时预览）"))
        m_row = QHBoxLayout()
        m_row.setSpacing(4)
        self.mode_group = QButtonGroup(self)
        self.mode_group.setExclusive(True)
        for mid, lbl, tip in [
            (self.MODE_2D, "2D 平面", "按高度区间双滑块压制单层 2D 栅格"),
            (self.MODE_25D, "2.5D 坡度", "兼容斜坡与起伏地面的高程可通行栅格"),
            (self.MODE_MULTI, "多层切片", "多层楼垂直重叠切片，右侧竖排预览"),
        ]:
            btn = QPushButton(lbl)
            btn.setObjectName("presetBtn")
            btn.setCheckable(True)
            btn.setFixedHeight(25)
            btn.setToolTip(tip)
            btn.clicked.connect(lambda checked, m=mid: self.set_mode(m))
            self.mode_group.addButton(btn)
            self._mode_buttons[mid] = btn
            m_row.addWidget(btn)
        self._mode_buttons[self.MODE_2D].setChecked(True)
        lay.addLayout(m_row)

        # 4. Mode-Specific Controls Stack
        self.param_stack = QStackedWidget(self)
        self.param_stack.setStyleSheet("QStackedWidget, QStackedWidget > QWidget { background-color: transparent; }")

        # Page 0: 2D Mode -> Dual-handle horizontal Z slider
        p2d = QWidget()
        l2d = QVBoxLayout(p2d)
        l2d.setContentsMargins(0, 2, 0, 0)
        l2d.setSpacing(3)
        self.lbl_2d_z = QLabel("高度区间: +0.10 ~ +1.20 m")
        self.lbl_2d_z.setStyleSheet("font-size: 11px; font-family: monospace; color: #fb923c;")
        self.slider_2d_z = HorizontalRangeSlider(p2d)
        self.slider_2d_z.rangeChanged.connect(self._on_2d_slider_changed)
        l2d.addWidget(self.lbl_2d_z)
        l2d.addWidget(self.slider_2d_z)
        self.param_stack.addWidget(p2d)

        # Page 1: 2.5D Mode -> Intuitive Robot Physical Parameters
        p25d = QWidget()
        f25d = QFormLayout(p25d)
        f25d.setContentsMargins(0, 2, 0, 0)
        f25d.setSpacing(4)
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
        lbl_cnt.setStyleSheet("font-size: 11px; color: #cbd5e1;")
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

        self.lbl_ml_z = QLabel("L1 区间: +0.10 ~ +1.40 m")
        self.lbl_ml_z.setStyleSheet("font-size: 11px; font-family: monospace; color: #fb923c;")
        self.slider_ml_z = HorizontalRangeSlider(pmulti)
        self.slider_ml_z.rangeChanged.connect(self._on_ml_slider_changed)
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
        lbl_r.setStyleSheet("font-size: 11px; color: #94a3b8;")
        res_row.addWidget(lbl_r)
        res_row.addWidget(self.spn_res, 1)
        res_row.addWidget(self.spn_min_pts)
        lay.addLayout(res_row)

        lay.addStretch(1)
        lay.addWidget(self._sep())

        # 6. Bottom Stage Actions
        self.btn_save_pcd = QPushButton("保存优化后 .pcd")
        self.btn_save_pcd.setIcon(make_icon("save", size=15))
        self.btn_save_pcd.setFixedHeight(26)
        self.btn_save_pcd.clicked.connect(self.savePcdRequested.emit)
        lay.addWidget(self.btn_save_pcd)

        self.btn_next = QPushButton("下一项：压成栅格并优化")
        self.btn_next.setIcon(make_icon("next_stage", size=15))
        self.btn_next.setFixedHeight(30)
        self.btn_next.setStyleSheet(
            "QPushButton { background-color: #1d4ed8; border: 1px solid #3b82f6; font-weight: 600; }"
            "QPushButton:hover { background-color: #2563eb; }"
        )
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
        s.setStyleSheet(
            "QSpinBox { background-color: #16191f; border: 1px solid #465060; "
            "border-radius: 4px; padding: 2px 4px; color: #f1f5f9; font-size: 11.5px; }"
        )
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
        lbl.setStyleSheet("color: #94a3b8; font-size: 11px; padding-left: 2px; margin-top: 1px;")
        return lbl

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
            outlier_mode=self._outlier_mode,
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
    def set_outlier_mode(self, mode: str) -> None:
        if mode not in ("none", "sor", "ror"):
            return
        self._outlier_mode = mode
        self._outlier_buttons[mode].setChecked(True)
        self.outlier_param_box.setVisible(mode != "none")
        self.spn_sor_k.setVisible(mode == "sor")
        self.spn_sor_std.setVisible(mode == "sor")
        self.spn_ror_r.setVisible(mode == "ror")
        self.spn_ror_n.setVisible(mode == "ror")

    def set_mode(self, mode: str) -> None:
        if mode not in (self.MODE_2D, self.MODE_25D, self.MODE_MULTI):
            return
        self._mode = mode
        self._mode_buttons[mode].setChecked(True)
        self.param_stack.setCurrentIndex({self.MODE_2D: 0, self.MODE_25D: 1, self.MODE_MULTI: 2}[mode])
        self._emit_preview_changed()

    def _on_2d_slider_changed(self, lo: float, hi: float) -> None:
        self.lbl_2d_z.setText(f"高度区间: {lo:+.2f} ~ {hi:+.2f} m")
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

    def _rebuild_layer_buttons(self) -> None:
        for b in self._layer_buttons:
            self.layer_btn_group.removeButton(b)
            self.layer_btn_row.removeWidget(b)
            b.deleteLater()
        self._layer_buttons.clear()

        for idx, ly in enumerate(self._layers):
            b = QPushButton(ly.name)
            b.setObjectName("presetBtn")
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
        if 0 <= self._active_layer_idx < len(self._layers):
            ly = self._layers[self._active_layer_idx]
            self.slider_ml_z.set_range(ly.z_min, ly.z_max, emit=False)
            self.lbl_ml_z.setText(f"{ly.name} 区间: {ly.z_min:+.2f} ~ {ly.z_max:+.2f} m")

    def _on_layer_count_changed(self, count: int) -> None:
        self._auto_split_layers(int(count))
        self._emit_preview_changed()

    def select_layer(self, index: int) -> None:
        if 0 <= index < len(self._layers):
            self._active_layer_idx = index
            if index < len(self._layer_buttons):
                self._layer_buttons[index].setChecked(True)
            self._sync_ml_slider()
            self._emit_preview_changed()

    def _on_ml_slider_changed(self, lo: float, hi: float) -> None:
        if 0 <= self._active_layer_idx < len(self._layers):
            ly = self._layers[self._active_layer_idx]
            ly.z_min = float(lo)
            ly.z_max = float(hi)
            self.lbl_ml_z.setText(f"{ly.name} 区间: {lo:+.2f} ~ {hi:+.2f} m")
            self._emit_preview_changed()

    def _emit_preview_changed(self) -> None:
        self.previewParamsChanged.emit()

    def update_z_bounds(self, z_min: float, z_max: float, reset_selection: bool = False) -> None:
        self._z_bounds = (float(z_min), float(z_max))
        self.slider_2d_z.set_bounds(z_min, z_max, reset_selection=reset_selection)
        self.lbl_2d_z.setText(f"高度区间: {self.slider_2d_z.low:+.2f} ~ {self.slider_2d_z.high:+.2f} m")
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

        for w in (
            self.chk_voxel, self.spn_voxel,
            self.chk_level, self.spn_ground_d,
            self.chk_rotate, self.spn_yaw,
            *self._outlier_buttons.values(),
            self.spn_sor_k, self.spn_sor_std, self.spn_ror_r, self.spn_ror_n,
            self.chk_cluster, self.spn_cluster_pts,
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
