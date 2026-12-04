"""Sleek, icon-driven, left-docked PyQt5 GUI for 2D occupancy grid map editing."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Dict, Optional

from PyQt5.QtCore import QEvent, QSettings, QSize, Qt, QTimer
from PyQt5.QtGui import QKeySequence
from PyQt5.QtWidgets import (
    QAction,
    QApplication,
    QButtonGroup,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QShortcut,
    QSizePolicy,
    QSlider,
    QStackedWidget,
    QStatusBar,
    QToolBar,
    QVBoxLayout,
    QWidget,
)

from .annotation_model import AnnotationDocument
from .annotation_panel import AnnotationPanel
from .canvas import MapCanvas
from .drawer_stack import SlidingStackedWidget
from .icons import make_icon, make_swatch_icon
from .map_model import (
    CELL_FREE,
    CELL_OCCUPIED,
    CELL_UNKNOWN,
    MapDocument,
    crop_and_pad_grid,
    load_pcd_xyz,
    remove_isolated_grid_noise,
    solidify_hollow_obstacles,
)
from .pcd_canvas_3d import Pcd3DCanvas
from .pcd_controls import PcdCompactPanel
from .pcd_model import (
    PcdDocument,
    rasterize_pcd_25d,
    rasterize_pcd_multilayer,
    rasterize_pcd_to_map,
    run_pcd_pipeline,
    save_multilayer_maps,
)
from .pcd_stage_panel import PcdStagePanel
from .theme import THEMES, ThemePalette, build_stylesheet, layer_color


STYLESHEET = """
QMainWindow, QWidget {
    background-color: #1f2329;
    color: #e6ebf2;
    font-size: 12.5px;
}
QToolBar {
    background-color: #272c34;
    border-bottom: 1px solid #39414d;
    spacing: 5px;
    padding: 5px 8px;
}
QToolButton, QPushButton {
    background-color: #303742;
    border: 1px solid #465060;
    border-radius: 6px;
    padding: 5px;
    color: #f1f5f9;
}
QToolButton:hover, QPushButton:hover {
    background-color: #3b4452;
    border-color: #60a5fa;
}
QToolButton:disabled, QPushButton:disabled {
    color: #6b7280;
    background-color: #262b33;
    border-color: #353c47;
}
QToolButton:checked, QPushButton:checked {
    background-color: #2563eb;
    border: 1.5px solid #93c5fd;
    color: #ffffff;
}
QPushButton#compareBtn {
    background-color: #3b3524;
    border: 1px solid #b45309;
    padding: 5px 8px;
}
QPushButton#compareBtn:hover {
    background-color: #4d4225;
    border-color: #f59e0b;
}
QPushButton#compareBtn:pressed, QPushButton#compareBtn[holding="true"] {
    background-color: #d97706;
    border-color: #fcd34d;
}
QPushButton#iconBtn {
    padding: 4px;
}
QPushButton#presetBtn {
    padding: 2px 4px;
    font-size: 11.5px;
}
QDoubleSpinBox {
    background-color: #16191f;
    border: 1px solid #465060;
    border-radius: 4px;
    padding: 2px 4px;
    color: #f1f5f9;
    font-size: 12px;
}
QFrame#sepLine {
    background-color: #39414d;
    max-height: 1px;
    min-height: 1px;
}
QWidget#sidebar {
    background-color: #23272f;
    border-right: 1px solid #39414d;
}
QWidget#sidebar QLabel, QWidget#sidebar QSlider {
    background-color: transparent;
}
QStackedWidget#modeStack, QStackedWidget#modeStack > QWidget {
    background-color: transparent;
}
QStatusBar {
    background-color: #272c34;
    border-top: 1px solid #39414d;
    color: #cbd5e1;
}
"""


class MainWindow(QMainWindow):
    """Icon-driven 2D occupancy grid editor with 3-state contextual view panel on the left."""

    VIEW_PLAIN = "plain"
    VIEW_INFLATION = "inflation"
    VIEW_PCD = "pcd"

    STAGE_PCD = 0
    STAGE_GRID = 1
    STAGE_ANNOTATE = 2

    def __init__(self, initial_path: Optional[Path | str] = None) -> None:
        super().__init__()
        self.setWindowTitle("2D 栅格地图微调与标注工具")
        self.setMinimumSize(980, 740)
        self.resize(1160, 760)
        self.setAcceptDrops(True)

        settings = QSettings("nav2-map-editor", "studio")
        saved_theme = str(settings.value("theme", "dark"))
        self._theme_name: str = saved_theme if saved_theme in THEMES else "dark"

        self.doc: Optional[MapDocument] = None
        self.annotation_doc: Optional[AnnotationDocument] = None
        self.pcd_doc: Optional[PcdDocument] = None
        self.pcd_path: Optional[Path] = None
        self._pcd_z_bounds: Optional[tuple[float, float]] = None
        self.view_mode: str = self.VIEW_PLAIN
        self.current_stage: int = self.STAGE_GRID
        self.canvas = MapCanvas(self)
        self.pcd_canvas_3d = Pcd3DCanvas(self)
        self._needs_initial_fit = False
        self._tool_buttons: Dict[str, QPushButton] = {}
        self._color_buttons: Dict[int, QPushButton] = {}
        self._mode_buttons: Dict[str, QPushButton] = {}
        self._stage_buttons: Dict[int, QPushButton] = {}
        self._compare_key_held = False
        self._compare_btn_held = False

        self._build_toolbar()
        self._build_body()
        self._build_statusbar()
        self._bind_shortcuts()
        self.apply_theme(self._theme_name, persist=False)

        app = QApplication.instance()
        if app is not None:
            app.installEventFilter(self)

        self.canvas.documentChanged.connect(self._on_document_changed)
        self.canvas.annotationsChanged.connect(self._on_annotations_changed)
        self.canvas.goalSelectedChanged.connect(self._on_canvas_goal_selected)
        self.canvas.openMapRequested.connect(self._on_empty_canvas_open)
        self.canvas.cursorMoved.connect(self._on_cursor_moved)
        self.canvas.measureUpdated.connect(self.lbl_msg.setText)

        self.pcd_canvas_3d.openPcdRequested.connect(self.on_open_pcd_stage_dialog)
        self.pcd_canvas_3d.previewLayerClicked.connect(self._on_preview_layer_clicked)

        self._pcd_preview_timer = QTimer(self)
        self._pcd_preview_timer.setSingleShot(True)
        self._pcd_preview_timer.setInterval(60)
        self._pcd_preview_timer.timeout.connect(self._update_pcd_live_preview)

        if initial_path is not None:
            p0 = Path(initial_path)
            if p0.suffix.lower() == ".pcd":
                self.switch_stage(self.STAGE_PCD, animate=False)
                self.load_pcd_stage(p0)
            else:
                self.load_map(p0)
        else:
            self._update_ui_state()

    # ------------------------------------------------------------------
    # UI Construction (Icon-Only Buttons, Everything Left-Docked)
    # ------------------------------------------------------------------
    def _build_toolbar(self) -> None:
        tb = QToolBar("主工具栏", self)
        tb.setMovable(False)
        tb.setIconSize(QSize(22, 22))
        tb.setToolButtonStyle(Qt.ToolButtonIconOnly)
        self.addToolBar(tb)

        self.act_open = QAction(make_icon("open"), "打开地图", self)
        self.act_open.setToolTip("打开地图 (Ctrl+O)")
        self.act_open.setShortcut(QKeySequence.Open)
        self.act_open.triggered.connect(self.on_open_dialog)
        tb.addAction(self.act_open)

        self.act_save = QAction(make_icon("save"), "保存", self)
        self.act_save.setToolTip("保存地图并自动备份原图 (Ctrl+S)")
        self.act_save.setShortcut(QKeySequence.Save)
        self.act_save.triggered.connect(self.on_save)
        tb.addAction(self.act_save)

        self.act_save_as = QAction(make_icon("save_as"), "另存为", self)
        self.act_save_as.setToolTip("另存为新地图 (Ctrl+Shift+S)")
        self.act_save_as.setShortcut(QKeySequence("Ctrl+Shift+S"))
        self.act_save_as.triggered.connect(self.on_save_as)
        tb.addAction(self.act_save_as)

        tb.addSeparator()

        self.act_undo = QAction(make_icon("undo"), "撤销", self)
        self.act_undo.setToolTip("撤销 (Ctrl+Z)")
        self.act_undo.setShortcut(QKeySequence.Undo)
        self.act_undo.triggered.connect(self.on_undo)
        tb.addAction(self.act_undo)

        self.act_redo = QAction(make_icon("redo"), "重做", self)
        self.act_redo.setToolTip("重做 (Ctrl+Y)")
        self.act_redo.setShortcut(QKeySequence.Redo)
        self.act_redo.triggered.connect(self.on_redo)
        tb.addAction(self.act_redo)

        self.act_reset = QAction(make_icon("reset"), "重置原图", self)
        self.act_reset.setToolTip("重置为导入时的原图")
        self.act_reset.triggered.connect(self.on_reset)
        tb.addAction(self.act_reset)

        tb.addSeparator()

        self.act_fit = QAction(make_icon("fit"), "适应窗口", self)
        self.act_fit.setToolTip("适应窗口缩放 (F)")
        self.act_fit.setShortcut("F")
        self.act_fit.triggered.connect(self._on_fit_view)
        tb.addAction(self.act_fit)

        tb.addSeparator()

        # Direct stage entry switcher (supports starting from any stage)
        stage_box = QWidget(self)
        stage_box.setObjectName("transparentBox")
        st_lay = QHBoxLayout(stage_box)
        st_lay.setContentsMargins(2, 0, 2, 0)
        st_lay.setSpacing(4)
        self._stage_btn_group = QButtonGroup(self)
        self._stage_btn_group.setExclusive(True)
        for sid, label, tip in [
            (self.STAGE_PCD, "1. PCD 优化", "进入 PCD 点云优化与压制 2D 栅格阶段"),
            (self.STAGE_GRID, "2. 栅格优化", "进入栅格像素微调阶段"),
            (self.STAGE_ANNOTATE, "3. 栅格标注", "直接进入 Goal / 禁行区 / 限速区标注阶段"),
        ]:
            sbtn = QPushButton(label)
            sbtn.setObjectName("stageBtn")
            sbtn.setCheckable(True)
            sbtn.setFixedHeight(28)
            sbtn.setToolTip(tip)
            sbtn.clicked.connect(lambda checked, target=sid: self._on_toolbar_stage_clicked(target))
            self._stage_btn_group.addButton(sbtn)
            self._stage_buttons[sid] = sbtn
            st_lay.addWidget(sbtn)
        self._stage_buttons[self.STAGE_GRID].setChecked(True)
        tb.addWidget(stage_box)

        # Right-aligned spacer + Dark / Light theme toggle button
        spacer = QWidget(self)
        spacer.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)
        spacer.setObjectName("transparentBox")
        tb.addWidget(spacer)

        self.btn_theme = QPushButton("亮色")
        self.btn_theme.setObjectName("stageBtn")
        self.btn_theme.setIcon(make_icon("sun", size=16))
        self.btn_theme.setIconSize(QSize(16, 16))
        self.btn_theme.setFixedHeight(28)
        self.btn_theme.setCursor(Qt.PointingHandCursor)
        self.btn_theme.setToolTip("切换亮色 / 暗色主题")
        self.btn_theme.clicked.connect(self.toggle_theme)
        tb.addWidget(self.btn_theme)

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

    @staticmethod
    def _icon_btn(icon_name: str, tooltip: str, checkable: bool = False, size: int = 34) -> QPushButton:
        btn = QPushButton()
        btn.setObjectName("iconBtn")
        btn.setIcon(make_icon(icon_name, size=20))
        btn.setIconSize(QSize(20, 20))
        btn.setCheckable(checkable)
        btn.setFixedHeight(size)
        btn.setToolTip(tooltip)
        return btn

    def _build_body(self) -> None:
        root = QWidget(self)
        self.setCentralWidget(root)
        h_lay = QHBoxLayout(root)
        h_lay.setContentsMargins(0, 0, 0, 0)
        h_lay.setSpacing(0)

        # Left stage drawer container (smooth horizontal slide between stages)
        self.stage_drawer = SlidingStackedWidget(self, duration_ms=220)
        self.stage_drawer.setObjectName("sidebar")
        self.stage_drawer.setFixedWidth(206)

        # Stage 0: Non-destructive PCL Optimization & Live 2D/2.5D/Multi-Layer Preview Sidebar
        self.pcd_stage_panel = PcdStagePanel(self)
        self.pcd_stage_panel.openPcdRequested.connect(self.on_open_pcd_stage_dialog)
        self.pcd_stage_panel.applyPipelineRequested.connect(self._on_apply_pcd_pipeline)
        self.pcd_stage_panel.previewParamsChanged.connect(self._schedule_pcd_preview)
        self.pcd_stage_panel.savePcdRequested.connect(self.on_save_pcd)
        self.pcd_stage_panel.nextStageRequested.connect(self.request_rasterize_to_grid)
        self.stage_drawer.addWidget(self.pcd_stage_panel)

        # Stage 1: Existing Grid Optimization Sidebar (no scrollbars, unified height)
        sidebar = QWidget()
        sidebar.setObjectName("sidebar")
        s_lay = QVBoxLayout(sidebar)
        s_lay.setContentsMargins(8, 8, 8, 8)
        s_lay.setSpacing(6)

        grid_hdr = QLabel("阶段 2 · 栅格优化")
        grid_hdr.setObjectName("stageHeader")
        s_lay.addWidget(grid_hdr)

        # Exclusive tool group shared by Brush, Rect, Fill, and Ruler
        self.tool_group = QButtonGroup(self)
        self.tool_group.setExclusive(True)

        # 1. Painting Tools (single aligned 3-cell row: Brush | Rect | Fill)
        s_lay.addWidget(self._section_label("绘制工具"))
        paint_row = QHBoxLayout()
        paint_row.setSpacing(5)
        for tid, icon_name, tip in [
            ("brush", "brush", "画笔 (B)：左键涂抹像素，按住 Shift 拖拽拉直线"),
            ("rect", "rect", "矩形 (R)：左键拖拽填充矩形"),
            ("fill", "fill", "区域填充 (G)：点击连通色块整体替换"),
        ]:
            btn = self._icon_btn(icon_name, tip, checkable=True, size=34)
            btn.clicked.connect(lambda checked, t=tid: self.select_tool(t))
            self.tool_group.addButton(btn)
            self._tool_buttons[tid] = btn
            paint_row.addWidget(btn)
        self._tool_buttons["brush"].setChecked(True)
        s_lay.addLayout(paint_row)

        # 2. Color Swatches (single aligned 3-cell row: Black | Gray | White)
        s_lay.addWidget(self._section_label("栅格颜色"))
        c_row = QHBoxLayout()
        c_row.setSpacing(5)
        self.color_group = QButtonGroup(self)
        self.color_group.setExclusive(True)
        for val, hex_col, border_col, tip in [
            (CELL_OCCUPIED, "#141414", "#94a3b8", "黑色 · 不可通行 (1)"),
            (CELL_UNKNOWN, "#b9b9b9", "#64748b", "灰色 · 未探索 (2)"),
            (CELL_FREE, "#ffffff", "#64748b", "白色 · 可通行 (3)"),
        ]:
            btn = QPushButton()
            btn.setObjectName("iconBtn")
            btn.setIcon(make_swatch_icon(hex_col, border_col, size=20))
            btn.setIconSize(QSize(20, 20))
            btn.setCheckable(True)
            btn.setFixedHeight(32)
            btn.setToolTip(tip)
            btn.clicked.connect(lambda checked, v=val: self.select_color(v))
            self.color_group.addButton(btn)
            self._color_buttons[int(val)] = btn
            c_row.addWidget(btn)
        self._color_buttons[int(CELL_FREE)].setChecked(True)
        s_lay.addLayout(c_row)

        # 3. Brush size slider only (always crisp square pixel brush, color-synced with active paint color)
        s_lay.addWidget(self._section_label("画笔粗细"))
        sz_top = QHBoxLayout()
        sz_top.setSpacing(6)
        self.slider_size = QSlider(Qt.Horizontal)
        self.slider_size.setRange(1, 21)
        self.slider_size.setValue(3)
        self.slider_size.setToolTip("画笔像素宽度 ([ / ] 键调节)")
        self.slider_size.valueChanged.connect(self._on_size_changed)
        self.lbl_brush_size = QLabel("3px")
        self.lbl_brush_size.setObjectName("mutedInfo")
        self.lbl_brush_size.setFixedWidth(36)
        self.lbl_brush_size.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        sz_top.addWidget(self.slider_size, 1)
        sz_top.addWidget(self.lbl_brush_size)
        s_lay.addLayout(sz_top)
        self._apply_slider_color(CELL_FREE)

        # 4. Ruler tool placed cleanly below
        s_lay.addWidget(self._section_label("测距"))
        btn_ruler = self._icon_btn("measure", "测距尺 (M)：左键拖拽测真实距离 (Esc 清除)", checkable=True, size=32)
        btn_ruler.clicked.connect(lambda: self.select_tool("measure"))
        self.tool_group.addButton(btn_ruler)
        self._tool_buttons["measure"] = btn_ruler
        s_lay.addWidget(btn_ruler)

        # 5. Semi-Auto 2D Grid Cleanup (single aligned 3-cell row)
        s_lay.addWidget(self._section_label("一键清理"))
        clean_row = QHBoxLayout()
        clean_row.setSpacing(5)
        self.btn_denoise = self._icon_btn(
            "denoise",
            "去孤立噪点：清除面积 ≤ 4px 的离散黑点（8连通，可撤销）",
            checkable=False,
            size=32,
        )
        self.btn_denoise.clicked.connect(self.on_remove_isolated_noise)
        self.btn_solidify = self._icon_btn(
            "solidify",
            "空心障碍物实心化：填充被黑墙完全包围的内部空洞（可撤销）",
            checkable=False,
            size=32,
        )
        self.btn_solidify.clicked.connect(self.on_solidify_hollow_obstacles)
        self.btn_crop_pad = self._icon_btn(
            "crop_pad",
            "保坐标裁剪与扩边：裁去多余灰边、补 10px 边距并精确重算 origin（可撤销）",
            checkable=False,
            size=32,
        )
        self.btn_crop_pad.clicked.connect(self.on_crop_and_pad)
        clean_row.addWidget(self.btn_denoise)
        clean_row.addWidget(self.btn_solidify)
        clean_row.addWidget(self.btn_crop_pad)
        s_lay.addLayout(clean_row)

        s_lay.addWidget(self._sep())

        # 5. Three-State View Mode Switcher: Plain Grid | Inflation | 3D PCD
        s_lay.addWidget(self._section_label("显示模式"))
        mode_row = QHBoxLayout()
        mode_row.setSpacing(5)
        self.mode_group = QButtonGroup(self)
        self.mode_group.setExclusive(True)
        for mid, icon_name, tip in [
            (self.VIEW_PLAIN, "map_plain", "纯栅格视图 (无叠加)"),
            (self.VIEW_INFLATION, "inflation", "膨胀半径预览 (I)"),
            (self.VIEW_PCD, "pcd", "3D 点云参考 (P，只读)"),
        ]:
            btn = self._icon_btn(icon_name, tip, checkable=True, size=34)
            btn.clicked.connect(lambda checked, m=mid: self.set_view_mode(m))
            self.mode_group.addButton(btn)
            self._mode_buttons[mid] = btn
            mode_row.addWidget(btn)
        self._mode_buttons[self.VIEW_PLAIN].setChecked(True)
        s_lay.addLayout(mode_row)

        # 6. Contextual Controls Stack (only shows controls for the active view state!)
        self.mode_stack = QStackedWidget(self)
        self.mode_stack.setObjectName("modeStack")

        # Page 0: Plain view -> completely empty (no extra controls!)
        page_plain = QWidget()
        self.mode_stack.addWidget(page_plain)

        # Page 1: Inflation state -> robot radius & inflation radius controls only
        page_inf = QWidget()
        inf_lay = QVBoxLayout(page_inf)
        inf_lay.setContentsMargins(2, 2, 2, 0)
        inf_lay.setSpacing(5)
        inf_lay.addWidget(self._section_label("膨胀参数"))
        inf_form = QFormLayout()
        inf_form.setContentsMargins(0, 0, 0, 0)
        inf_form.setSpacing(6)

        self.spn_robot_r = QDoubleSpinBox()
        self.spn_robot_r.setRange(0.0, 2.0)
        self.spn_robot_r.setSingleStep(0.01)
        self.spn_robot_r.setDecimals(3)
        self.spn_robot_r.setValue(0.365)
        self.spn_robot_r.setSuffix("m")
        self.spn_robot_r.setToolTip("机器人半径 robot_radius（红圈禁入区，无需导入模型）")
        self.spn_robot_r.valueChanged.connect(self._on_inflation_params_changed)
        lbl_r = QLabel("🔴 R")
        lbl_r.setToolTip("机器人半径 (m)")
        inf_form.addRow(lbl_r, self.spn_robot_r)

        self.spn_inf_r = QDoubleSpinBox()
        self.spn_inf_r.setRange(0.05, 3.0)
        self.spn_inf_r.setSingleStep(0.05)
        self.spn_inf_r.setDecimals(2)
        self.spn_inf_r.setValue(0.60)
        self.spn_inf_r.setSuffix("m")
        self.spn_inf_r.setToolTip("膨胀半径 inflation_radius（黄圈缓冲区）")
        self.spn_inf_r.valueChanged.connect(self._on_inflation_params_changed)
        lbl_i = QLabel("🟡 I")
        lbl_i.setToolTip("膨胀半径 (m)")
        inf_form.addRow(lbl_i, self.spn_inf_r)
        inf_lay.addLayout(inf_form)
        inf_lay.addStretch(1)
        self.mode_stack.addWidget(page_inf)

        # Page 2: 3D PCD state -> compact vertical Z-range bar + vertical opacity bar only
        page_pcd = QWidget()
        pcd_lay = QVBoxLayout(page_pcd)
        pcd_lay.setContentsMargins(0, 2, 0, 0)
        pcd_lay.setSpacing(4)
        pcd_lay.addWidget(self._section_label("高度切层 / 透明度"))
        self.pcd_panel = PcdCompactPanel(self)
        self.pcd_panel.loadRequested.connect(self.on_load_pcd_dialog)
        self.pcd_panel.zRangeChanged.connect(self._on_pcd_range_changed)
        self.pcd_panel.opacityChanged.connect(self._on_pcd_opacity_changed)
        self.pcd_panel.presetAllRequested.connect(self._on_pcd_preset_all)
        self.pcd_panel.presetObstaclesRequested.connect(self._on_pcd_preset_obstacles)
        pcd_lay.addWidget(self.pcd_panel)
        self.mode_stack.addWidget(page_pcd)

        self.mode_stack.setCurrentIndex(0)
        s_lay.addWidget(self.mode_stack)
        s_lay.addStretch(1)
        s_lay.addWidget(self._sep())

        # Hold-to-compare original lives inside Grid Optimization drawer
        self.btn_compare = QPushButton("按住对比原图 (V)")
        self.btn_compare.setObjectName("compareBtn")
        self.btn_compare.setIcon(make_icon("compare", size=18))
        self.btn_compare.setIconSize(QSize(18, 18))
        self.btn_compare.setFixedHeight(30)
        self.btn_compare.setToolTip("按住对比原图，松开恢复当前（也可长按 V 键）")
        self.btn_compare.pressed.connect(self._on_compare_btn_pressed)
        self.btn_compare.released.connect(self._on_compare_btn_released)
        s_lay.addWidget(self.btn_compare)

        self.btn_next_to_annotate = QPushButton("下一项：栅格标注")
        self.btn_next_to_annotate.setObjectName("primaryBtn")
        self.btn_next_to_annotate.setIcon(make_icon("next_stage", color="#ffffff", size=16))
        self.btn_next_to_annotate.setFixedHeight(32)
        self.btn_next_to_annotate.setToolTip("完成栅格优化，抽屉式切换至栅格标注工具栏")
        self.btn_next_to_annotate.clicked.connect(self.request_enter_annotation)
        s_lay.addWidget(self.btn_next_to_annotate)

        self.stage_drawer.addWidget(sidebar)

        # Stage 2: Grid Annotation Sidebar (no scrollbars, unified height)
        self.annotation_panel = AnnotationPanel(self)
        self.annotation_panel.toolChanged.connect(self._on_ann_tool_changed)
        self.annotation_panel.drawModeChanged.connect(self.canvas.set_annotation_draw_mode)
        self.annotation_panel.brushSizeChanged.connect(self.canvas.set_annotation_brush_size)
        self.annotation_panel.speedPercentChanged.connect(self.canvas.set_annotation_speed_percent)
        self.annotation_panel.layerVisibilityChanged.connect(self.canvas.set_annotation_visibility)
        self.annotation_panel.inflationReferenceToggled.connect(self.canvas.set_annotation_inflation)
        self.annotation_panel.goalSelected.connect(self.canvas.set_selected_goal)
        self.annotation_panel.goalParamsChanged.connect(self._on_goal_params_changed)
        self.annotation_panel.goalRenameRequested.connect(self._on_goal_rename)
        self.annotation_panel.goalDeleteRequested.connect(self._on_goal_delete)
        self.annotation_panel.saveRequested.connect(self.on_save_annotations)
        self.annotation_panel.prevStageRequested.connect(self.request_return_to_grid_edit)
        self.stage_drawer.addWidget(self.annotation_panel)

        self.stage_drawer.setCurrentIndex(self.STAGE_GRID)
        h_lay.addWidget(self.stage_drawer)

        self.canvas_stack = QStackedWidget(self)
        self.canvas_stack.addWidget(self.pcd_canvas_3d)  # index 0: 3D PCD Canvas
        self.canvas_stack.addWidget(self.canvas)         # index 1: 2D Grid & Annotation Canvas
        self.canvas_stack.setCurrentWidget(self.canvas)
        h_lay.addWidget(self.canvas_stack, 1)

    def _build_statusbar(self) -> None:
        sb = QStatusBar(self)
        self.setStatusBar(sb)
        self.lbl_coord = QLabel("未加载地图")
        self.lbl_msg = QLabel("")
        sb.addWidget(self.lbl_coord, 1)
        sb.addPermanentWidget(self.lbl_msg)

    def _bind_shortcuts(self) -> None:
        QShortcut(QKeySequence("B"), self, activated=lambda: self.select_tool("brush"))
        QShortcut(QKeySequence("R"), self, activated=lambda: self.select_tool("rect"))
        QShortcut(QKeySequence("G"), self, activated=lambda: self.select_tool("fill"))
        QShortcut(QKeySequence("M"), self, activated=lambda: self.select_tool("measure"))
        QShortcut(QKeySequence("1"), self, activated=lambda: self.select_color(CELL_OCCUPIED))
        QShortcut(QKeySequence("2"), self, activated=lambda: self.select_color(CELL_UNKNOWN))
        QShortcut(QKeySequence("3"), self, activated=lambda: self.select_color(CELL_FREE))
        QShortcut(
            QKeySequence("I"),
            self,
            activated=lambda: self.set_view_mode(
                self.VIEW_PLAIN if self.view_mode == self.VIEW_INFLATION else self.VIEW_INFLATION
            ),
        )
        QShortcut(
            QKeySequence("P"),
            self,
            activated=lambda: self.set_view_mode(
                self.VIEW_PLAIN if self.view_mode == self.VIEW_PCD else self.VIEW_PCD
            ),
        )
        QShortcut(QKeySequence("["), self, activated=lambda: self.slider_size.setValue(max(1, self.slider_size.value() - 1)))
        QShortcut(QKeySequence("]"), self, activated=lambda: self.slider_size.setValue(min(21, self.slider_size.value() + 1)))

    # ------------------------------------------------------------------
    # Theme Switching (Dark / Light)
    # ------------------------------------------------------------------
    def toggle_theme(self) -> None:
        self.apply_theme("light" if self._theme_name == "dark" else "dark", persist=True)

    def apply_theme(self, theme_name: str, persist: bool = True) -> None:
        if theme_name not in THEMES:
            return
        self._theme_name = theme_name
        theme: ThemePalette = THEMES[theme_name]
        self.setStyleSheet(build_stylesheet(theme))

        if persist:
            QSettings("nav2-map-editor", "studio").setValue("theme", theme_name)

        # Update theme toggle button label & icon
        if theme_name == "dark":
            self.btn_theme.setText("亮色")
            self.btn_theme.setIcon(make_icon("sun", size=16))
        else:
            self.btn_theme.setText("暗色")
            self.btn_theme.setIcon(make_icon("moon", size=16))

        # Re-tint toolbar & sidebar monochrome icons for crisp contrast on Light/Dark
        ic = theme.icon_color
        for act, name in (
            (self.act_open, "open"),
            (self.act_save, "save"),
            (self.act_save_as, "save_as"),
            (self.act_undo, "undo"),
            (self.act_redo, "redo"),
            (self.act_reset, "reset"),
            (self.act_fit, "fit"),
        ):
            act.setIcon(make_icon(name, color=ic, size=22))

        for tid, icon_name in (
            ("brush", "brush"),
            ("rect", "rect"),
            ("fill", "fill"),
            ("measure", "measure"),
        ):
            if tid in self._tool_buttons:
                self._tool_buttons[tid].setIcon(make_icon(icon_name, color=ic, size=20))

        for btn, icon_name in (
            (self.btn_denoise, "denoise"),
            (self.btn_solidify, "solidify"),
            (self.btn_crop_pad, "crop_pad"),
        ):
            btn.setIcon(make_icon(icon_name, color=ic, size=20))

        for mid, icon_name in (
            (self.VIEW_PLAIN, "map_plain"),
            (self.VIEW_INFLATION, "inflation"),
            (self.VIEW_PCD, "pcd"),
        ):
            if mid in self._mode_buttons:
                self._mode_buttons[mid].setIcon(make_icon(icon_name, color=ic, size=20))

        self.btn_compare.setIcon(make_icon("compare", color=theme.compare_fg, size=18))
        self.btn_next_to_annotate.setIcon(make_icon("next_stage", color="#ffffff", size=16))

        # Propagate to child panels & canvases
        self.pcd_stage_panel.apply_theme(theme)
        self.pcd_panel.apply_theme(theme)
        self.annotation_panel.apply_theme(theme)
        self.pcd_canvas_3d.apply_theme(theme)
        self.canvas.set_theme_bg(theme.canvas_bg)

    # ------------------------------------------------------------------
    # Press-and-Hold Original Comparison ('V' key + Toolbar Eye Button)
    # ------------------------------------------------------------------
    def eventFilter(self, obj, event) -> bool:
        etype = event.type()
        if etype == QEvent.KeyPress and not event.isAutoRepeat() and event.key() == Qt.Key_V:
            if (
                self.current_stage == self.STAGE_GRID
                and self.isActiveWindow()
                and self.doc is not None
                and not isinstance(self.focusWidget(), QDoubleSpinBox)
            ):
                self._compare_key_held = True
                self._sync_compare_state()
                return True
        elif etype == QEvent.KeyRelease and not event.isAutoRepeat() and event.key() == Qt.Key_V:
            if self._compare_key_held:
                self._compare_key_held = False
                self._sync_compare_state()
                return True
        return super().eventFilter(obj, event)

    def changeEvent(self, event) -> None:
        if event.type() == QEvent.ActivationChange and not self.isActiveWindow():
            self._compare_key_held = False
            self._compare_btn_held = False
            self._sync_compare_state()
        super().changeEvent(event)

    def _on_compare_btn_pressed(self) -> None:
        self._compare_btn_held = True
        self._sync_compare_state()

    def _on_compare_btn_released(self) -> None:
        self._compare_btn_held = False
        self._sync_compare_state()

    def _sync_compare_state(self) -> None:
        holding = (self._compare_key_held or self._compare_btn_held) and (self.doc is not None)
        self.canvas.set_show_original(holding)
        self.btn_compare.setProperty("holding", "true" if holding else "false")
        self.btn_compare.style().unpolish(self.btn_compare)
        self.btn_compare.style().polish(self.btn_compare)

    # ------------------------------------------------------------------
    # 3-State View Mode Switcher: Plain <-> Inflation <-> 3D PCD
    # ------------------------------------------------------------------
    def set_view_mode(self, mode: str) -> None:
        if mode not in (self.VIEW_PLAIN, self.VIEW_INFLATION, self.VIEW_PCD):
            return

        self.view_mode = mode
        btn = self._mode_buttons.get(mode)
        if btn is not None and not btn.isChecked():
            btn.setChecked(True)

        if mode == self.VIEW_PLAIN:
            self.mode_stack.setCurrentIndex(0)
            self.canvas.set_inflation_preview(enabled=False)
            self.canvas.set_pcd_overlay(enabled=False)
            self.lbl_msg.setText("纯栅格视图")
        elif mode == self.VIEW_INFLATION:
            self.mode_stack.setCurrentIndex(1)
            self.canvas.set_inflation_preview(
                enabled=True,
                robot_radius=self.spn_robot_r.value(),
                inflation_radius=self.spn_inf_r.value(),
            )
            self.lbl_msg.setText(
                f"膨胀预览: R={self.spn_robot_r.value():.3f}m / I={self.spn_inf_r.value():.2f}m"
            )
        elif mode == self.VIEW_PCD:
            self.mode_stack.setCurrentIndex(2)
            if self.pcd_path is None:
                self.canvas.set_inflation_preview(enabled=False)
                self.canvas.set_pcd_overlay(enabled=False)
                self.lbl_msg.setText("3D 点云参考：请点击左侧文件夹图标加载 .pcd")
            else:
                lo, hi = self.pcd_panel.z_slider.low, self.pcd_panel.z_slider.high
                op = self.pcd_panel.op_bar.opacity
                self.canvas.set_pcd_overlay(enabled=True, z_min=lo, z_max=hi, opacity=op)
                self.lbl_msg.setText(f"3D 点云参考(只读): Z=[{lo:+.2f}, {hi:+.2f}] m")

    def _on_inflation_params_changed(self) -> None:
        if self.view_mode == self.VIEW_INFLATION:
            self.canvas.set_inflation_preview(
                enabled=True,
                robot_radius=self.spn_robot_r.value(),
                inflation_radius=self.spn_inf_r.value(),
            )
            self.lbl_msg.setText(
                f"膨胀预览: R={self.spn_robot_r.value():.3f}m / I={self.spn_inf_r.value():.2f}m"
            )

    # ------------------------------------------------------------------
    # Read-Only 3D PCD Reference Layer
    # ------------------------------------------------------------------
    def load_pcd_reference(self, path: Path | str, auto_enable: bool = False) -> bool:
        try:
            pts = load_pcd_xyz(path)
        except Exception as exc:
            QMessageBox.warning(self, "加载点云失败", f"无法读取参考点云:\n{exc}")
            return False

        p = Path(path).resolve()
        self.pcd_path = p
        self.canvas.set_pcd_points(pts)

        if len(pts) > 0:
            zmin = float(pts[:, 2].min())
            zmax = float(pts[:, 2].max())
            if zmax - zmin < 0.05:
                zmax = zmin + 0.05
            self._pcd_z_bounds = (zmin, zmax)
            self.pcd_panel.set_loaded(True, p.name, len(pts), zmin, zmax)
        else:
            self._pcd_z_bounds = None
            self.pcd_panel.set_loaded(False)

        if auto_enable or self.view_mode == self.VIEW_PCD:
            self.set_view_mode(self.VIEW_PCD)
        return True

    def on_load_pcd_dialog(self) -> None:
        start_dir = (
            str(self.doc.yaml_path.parent)
            if (self.doc and self.doc.yaml_path)
            else str(Path.cwd())
        )
        fname, _ = QFileDialog.getOpenFileName(
            self,
            "加载 3D 参考点云 (.pcd，只读不修改)",
            start_dir,
            "点云文件 (*.pcd);;所有文件 (*)",
        )
        if fname:
            self.load_pcd_reference(fname, auto_enable=True)

    def _on_pcd_range_changed(self, low: float, high: float) -> None:
        if self.pcd_path is None:
            return
        if self.view_mode != self.VIEW_PCD:
            self.set_view_mode(self.VIEW_PCD)
            return
        self.canvas.set_pcd_overlay(enabled=True, z_min=low, z_max=high)
        self.lbl_msg.setText(f"3D 点云切层: Z=[{low:+.2f}, {high:+.2f}] m")

    def _on_pcd_opacity_changed(self, opacity: float) -> None:
        if self.pcd_path is None:
            return
        if self.view_mode != self.VIEW_PCD:
            self.set_view_mode(self.VIEW_PCD)
            return
        self.canvas.set_pcd_overlay(enabled=True, opacity=opacity)

    def _on_pcd_preset_all(self) -> None:
        if self._pcd_z_bounds is None:
            return
        z0, z1 = self._pcd_z_bounds
        self.pcd_panel.set_z_range(z0, z1, emit=False)
        self._on_pcd_range_changed(self.pcd_panel.z_slider.low, self.pcd_panel.z_slider.high)

    def _on_pcd_preset_obstacles(self) -> None:
        if self._pcd_z_bounds is None:
            return
        z0, z1 = self._pcd_z_bounds
        self.pcd_panel.set_z_range(min(z1 - 0.05, z0 + 0.20), z1, emit=False)
        self._on_pcd_range_changed(self.pcd_panel.z_slider.low, self.pcd_panel.z_slider.high)

    # ------------------------------------------------------------------
    # Drag-and-Drop File Opening & Unsaved Changes Guard
    # ------------------------------------------------------------------
    _MAP_EXTS = {".yaml", ".yml", ".pgm", ".png"}
    _DROP_EXTS = {".yaml", ".yml", ".pgm", ".png", ".pcd"}

    def _extract_dropped_paths(self, event) -> list[Path]:
        mime = event.mimeData()
        if not mime.hasUrls():
            return []
        paths: list[Path] = []
        for url in mime.urls():
            if url.isLocalFile():
                p = Path(url.toLocalFile())
                if p.is_file() and p.suffix.lower() in self._DROP_EXTS:
                    paths.append(p)
        return paths

    def dragEnterEvent(self, event) -> None:
        if self._extract_dropped_paths(event):
            event.acceptProposedAction()
        else:
            event.ignore()

    def dropEvent(self, event) -> None:
        paths = self._extract_dropped_paths(event)
        if not paths:
            event.ignore()
            return
        map_files = [p for p in paths if p.suffix.lower() in self._MAP_EXTS]
        pcd_files = [p for p in paths if p.suffix.lower() == ".pcd"]

        # Prefer .yaml over .pgm when both are dragged together
        map_files.sort(key=lambda p: 0 if p.suffix.lower() in (".yaml", ".yml") else 1)

        if map_files:
            if not self._confirm_discard_or_save("打开新地图"):
                event.ignore()
                return
            self.load_map(map_files[0])
            if self.current_stage == self.STAGE_PCD:
                self.switch_stage(self.STAGE_GRID, animate=True)
        if pcd_files:
            if self.current_stage == self.STAGE_PCD or self.doc is None:
                self.switch_stage(self.STAGE_PCD, animate=False)
                self.load_pcd_stage(pcd_files[0])
            else:
                self.load_pcd_reference(pcd_files[0], auto_enable=True)
        event.acceptProposedAction()

    def _confirm_discard_or_save(self, action_desc: str = "继续操作") -> bool:
        """If current PCD, map, or annotations have unsaved edits, prompt Save / Discard / Cancel."""
        pcd_dirty = self.pcd_doc is not None and self.pcd_doc.dirty
        grid_dirty = self.doc is not None and self.doc.dirty
        ann_dirty = self.annotation_doc is not None and self.annotation_doc.dirty
        if not pcd_dirty and not grid_dirty and not ann_dirty:
            return True
        parts = []
        if pcd_dirty:
            parts.append("PCD 点云")
        if grid_dirty:
            parts.append("栅格地图")
        if ann_dirty:
            parts.append("栅格标注")
        box = QMessageBox(self)
        box.setIcon(QMessageBox.Question)
        box.setWindowTitle("未保存的修改")
        box.setText(f"当前 {'、'.join(parts)} 有未保存的修改，是否在{action_desc}前保存？")
        btn_save = box.addButton("保存", QMessageBox.AcceptRole)
        btn_discard = box.addButton("不保存", QMessageBox.DestructiveRole)
        btn_cancel = box.addButton("取消", QMessageBox.RejectRole)
        box.setDefaultButton(btn_save)
        box.exec_()
        clicked = box.clickedButton()
        if clicked == btn_cancel:
            return False
        if clicked == btn_save:
            if pcd_dirty:
                self.on_save_pcd()
            if grid_dirty:
                self.on_save_grid()
            if ann_dirty:
                self.on_save_annotations()
            return not (
                (self.pcd_doc is not None and self.pcd_doc.dirty)
                or (self.doc is not None and self.doc.dirty)
                or (self.annotation_doc is not None and self.annotation_doc.dirty)
            )
        return clicked == btn_discard

    # ------------------------------------------------------------------
    # Stage 1: PCD Optimization & Rasterization
    # ------------------------------------------------------------------
    def _on_empty_canvas_open(self) -> None:
        if self.current_stage == self.STAGE_PCD:
            self.on_open_pcd_stage_dialog()
        else:
            self.on_open_dialog()

    def on_open_pcd_stage_dialog(self) -> None:
        start_dir = (
            str(self.pcd_doc.source_path.parent)
            if (self.pcd_doc and self.pcd_doc.source_path)
            else (str(self.doc.yaml_path.parent) if (self.doc and self.doc.yaml_path) else str(Path.cwd()))
        )
        fname, _ = QFileDialog.getOpenFileName(
            self,
            "打开 3D 点云文件 (.pcd)",
            start_dir,
            "点云文件 (*.pcd);;所有文件 (*)",
        )
        if fname:
            self.load_pcd_stage(Path(fname))

    def _on_fit_view(self) -> None:
        if self.current_stage == self.STAGE_PCD:
            self.pcd_canvas_3d.fit_to_view()
        else:
            self.canvas.fit_to_view()

    def load_pcd_stage(self, path: Path | str) -> bool:
        try:
            pdoc = PcdDocument.load(path)
        except Exception as exc:
            QMessageBox.critical(self, "打开点云失败", f"无法读取点云文件:\n{exc}")
            return False

        self.pcd_doc = pdoc
        z0, z1 = pdoc.z_bounds()
        self.pcd_stage_panel.set_loaded(
            True,
            (pdoc.source_path.name if pdoc.source_path else "点云"),
            raw_points=len(pdoc.original_points),
            cur_points=pdoc.num_points,
            z_min=z0,
            z_max=z1,
        )
        self.pcd_canvas_3d.set_pcd_document(pdoc, fit=True)
        self._update_pcd_live_preview()
        self._update_ui_state()
        self.lbl_coord.setText(f"点云: {pdoc.num_points:,} 点 | Z: {z0:+.2f}~{z1:+.2f}m")
        self.lbl_msg.setText(f"已加载 3D 点云: {pdoc.source_path.name if pdoc.source_path else ''} ({pdoc.num_points:,} 点)")
        return True

    def _schedule_pcd_preview(self) -> None:
        if self.pcd_doc is not None:
            self._pcd_preview_timer.start()

    def _on_preview_layer_clicked(self, idx: int) -> None:
        if self.pcd_stage_panel.mode == PcdStagePanel.MODE_MULTI:
            self.pcd_stage_panel.select_layer(idx)

    def _update_pcd_live_preview(self) -> None:
        if self.pcd_doc is None or self.pcd_doc.num_points == 0:
            self.pcd_canvas_3d.set_grid_previews([])
            return
        mode = self.pcd_stage_panel.mode
        res = self.pcd_stage_panel.spn_res.value()
        min_pts = self.pcd_stage_panel.spn_min_pts.value()
        pts = self.pcd_doc.points

        try:
            if mode == PcdStagePanel.MODE_2D:
                z0, z1 = self.pcd_stage_panel.active_z_range()
                self.pcd_canvas_3d.set_z_range(z0, z1, show_planes=True)
                doc = rasterize_pcd_to_map(pts, resolution=res, z_min=z0, z_max=z1, min_points_per_cell=min_pts)
                self.pcd_canvas_3d.set_grid_previews([(f"2D [{z0:+.1f}~{z1:+.1f}m]", doc.grid, None)], 0)
            elif mode == PcdStagePanel.MODE_25D:
                step_h = self.pcd_stage_panel.spn_step_h.value()
                clr_h = self.pcd_stage_panel.spn_clr_h.value()
                z0, z1 = self.pcd_doc.z_bounds()
                self.pcd_canvas_3d.set_z_range(z0, z1, show_planes=False)
                doc, elev = rasterize_pcd_25d(
                    pts,
                    resolution=res,
                    max_step_height=step_h,
                    clearance_height=clr_h,
                    min_points_per_cell=min_pts,
                )
                self.pcd_canvas_3d.set_grid_previews([(f"2.5D Δz≤{step_h:.2f}m", doc.grid, elev)], 0)
            else:
                layers = self.pcd_stage_panel.layers
                active_idx = self.pcd_stage_panel.active_layer_index
                colored_layers = [
                    (ly.name, ly.z_min, ly.z_max, layer_color(i))
                    for i, ly in enumerate(layers)
                ]
                self.pcd_canvas_3d.set_multi_layers(colored_layers, active_index=active_idx)
                layer_docs = rasterize_pcd_multilayer(
                    pts,
                    layers,
                    resolution=res,
                    min_points_per_cell=min_pts,
                )
                cards = [
                    (f"{ly.name} [{ly.z_min:+.1f}~{ly.z_max:+.1f}m]", d.grid, None, layer_color(i))
                    for i, (ly, d) in enumerate(layer_docs)
                ]
                self.pcd_canvas_3d.set_grid_previews(cards, active_idx)
        except Exception:
            self.pcd_canvas_3d.set_grid_previews([])

    def _refresh_pcd_stage_info(self) -> None:
        if self.pcd_doc is None:
            self.pcd_stage_panel.set_loaded(False)
        else:
            name = self.pcd_doc.source_path.name if self.pcd_doc.source_path else "点云"
            self.pcd_stage_panel.set_loaded(
                True,
                name,
                raw_points=len(self.pcd_doc.original_points),
                cur_points=self.pcd_doc.num_points,
            )
            z0, z1 = self.pcd_doc.z_bounds()
            self.lbl_coord.setText(f"点云: {self.pcd_doc.num_points:,} 点 | Z: {z0:+.2f}~{z1:+.2f}m")

    def _on_pcd_doc_changed(self, msg: str) -> None:
        self._refresh_pcd_stage_info()
        self._update_pcd_live_preview()
        self._update_ui_state()
        self.lbl_msg.setText(msg)

    def _on_apply_pcd_pipeline(self) -> None:
        """Always recompute from immutable original_points using current PCL pipeline settings."""
        if self.pcd_doc is None:
            return
        cfg = self.pcd_stage_panel.build_pipeline_config()
        raw_n = len(self.pcd_doc.original_points)
        try:
            out_pts, steps = run_pcd_pipeline(self.pcd_doc.original_points, cfg)
        except Exception as exc:
            QMessageBox.critical(self, "PCL 优化失败", f"执行点云优化管线出错:\n{exc}")
            return

        self.pcd_doc.commit_points(out_pts)
        z0, z1 = self.pcd_doc.z_bounds()
        self.pcd_stage_panel.update_z_bounds(z0, z1, reset_selection=cfg.level_ground_enabled)
        if cfg.level_ground_enabled:
            self.pcd_canvas_3d.fit_to_view()
        else:
            self.pcd_canvas_3d.mark_dirty()

        step_str = " → ".join(steps) if steps else "未勾选滤波（恢复原始点云）"
        self._on_pcd_doc_changed(f"PCL 重算 [{step_str}]: {raw_n:,} → {self.pcd_doc.num_points:,} 点")

    def on_save_pcd(self) -> None:
        if self.pcd_doc is None:
            return
        target = self.pcd_doc.source_path
        if target is None:
            fname, _ = QFileDialog.getSaveFileName(
                self, "保存优化后的点云 (.pcd)", str(Path.cwd() / "map_optimized.pcd"), "点云文件 (*.pcd)"
            )
            if not fname:
                return
            target = Path(fname)
        try:
            saved_p, bak_p = self.pcd_doc.save(target, create_backup=True)
        except Exception as exc:
            QMessageBox.critical(self, "保存点云失败", f"保存 PCD 时出错:\n{exc}")
            return
        self._update_ui_state()
        bak_tip = f"\n已自动备份原文件: {bak_p.name}" if bak_p is not None else ""
        self.lbl_msg.setText(f"已保存优化点云: {saved_p.name}")
        QMessageBox.information(self, "PCD 保存成功", f"已保存二进制 PCD:\n{saved_p}{bak_tip}")

    def request_rasterize_to_grid(self, require_confirm: bool = True) -> bool:
        if self.pcd_doc is None or self.pcd_doc.num_points == 0:
            QMessageBox.information(self, "提示", "请先加载 .pcd 点云文件。")
            return False

        if self.pcd_doc.dirty:
            box = QMessageBox(self)
            box.setIcon(QMessageBox.Question)
            box.setWindowTitle("进入下一项：压成 2D 栅格并优化")
            box.setText("当前 PCD 点云有未保存的优化修改，是否在压制 2D 栅格前保存并备份 .pcd？")
            btn_save = box.addButton("保存并压制栅格", QMessageBox.AcceptRole)
            btn_skip = box.addButton("不保存直接压制", QMessageBox.DestructiveRole)
            btn_cancel = box.addButton("取消", QMessageBox.RejectRole)
            box.setDefaultButton(btn_save)
            box.exec_()
            clicked = box.clickedButton()
            if clicked == btn_cancel:
                return False
            if clicked == btn_save:
                self.on_save_pcd()
                if self.pcd_doc.dirty:
                    return False
        elif require_confirm:
            z0 = self.pcd_stage_panel.spn_z_min.value()
            z1 = self.pcd_stage_panel.spn_z_max.value()
            res = self.pcd_stage_panel.spn_res.value()
            ans = QMessageBox.question(
                self,
                "进入下一项：压成 2D 栅格并优化",
                f"确认按当前参数（Z=[{z0:+.2f}, {z1:+.2f}] m，分辨率 {res:.3f} m/px）压制 2D 栅格图，并切换至「栅格优化」？",
                QMessageBox.Yes | QMessageBox.Cancel,
                QMessageBox.Yes,
            )
            if ans != QMessageBox.Yes:
                return False

        mode = self.pcd_stage_panel.mode
        res = self.pcd_stage_panel.spn_res.value()
        min_pts = self.pcd_stage_panel.spn_min_pts.value()
        z0, z1 = self.pcd_stage_panel.active_z_range()

        try:
            if mode == PcdStagePanel.MODE_2D:
                new_doc = rasterize_pcd_to_map(
                    self.pcd_doc.points,
                    resolution=res,
                    z_min=z0,
                    z_max=z1,
                    min_points_per_cell=min_pts,
                )
                if self.pcd_doc.source_path is not None:
                    new_doc.save(self.pcd_doc.source_path.with_suffix(".yaml"), create_backup=True)
                mode_tag = "2D 平面栅格"
            elif mode == PcdStagePanel.MODE_25D:
                step_h = self.pcd_stage_panel.spn_step_h.value()
                clr_h = self.pcd_stage_panel.spn_clr_h.value()
                new_doc, elev = rasterize_pcd_25d(
                    self.pcd_doc.points,
                    resolution=res,
                    max_step_height=step_h,
                    clearance_height=clr_h,
                    min_points_per_cell=min_pts,
                )
                if self.pcd_doc.source_path is not None:
                    yp = self.pcd_doc.source_path.with_suffix(".yaml")
                    new_doc.save(yp, create_backup=True)
                    import numpy as np
                    np.save(str(yp.with_name(f"{yp.stem}_elevation.npy")), elev)
                mode_tag = "2.5D 高程栅格"
            else:
                layer_docs = rasterize_pcd_multilayer(
                    self.pcd_doc.points,
                    self.pcd_stage_panel.layers,
                    resolution=res,
                    min_points_per_cell=min_pts,
                )
                active_idx = max(0, min(self.pcd_stage_panel.active_layer_index, len(layer_docs) - 1))
                if self.pcd_doc.source_path is not None:
                    save_multilayer_maps(
                        self.pcd_doc.source_path.parent,
                        self.pcd_doc.source_path.stem,
                        layer_docs,
                        create_backup=True,
                    )
                active_layer, new_doc = layer_docs[active_idx]
                z0, z1 = active_layer.z_min, active_layer.z_max
                mode_tag = f"多层栅格（已导出 {len(layer_docs)} 层，当前编辑 {active_layer.name}）"
        except Exception as exc:
            QMessageBox.critical(self, "压制栅格失败", f"点云转换栅格出错:\n{exc}")
            return False

        self.doc = new_doc
        self.annotation_doc = AnnotationDocument.load_for_map(new_doc)
        self.canvas.set_annotation_document(self.annotation_doc)
        self.canvas.set_document(new_doc, fit=True)
        self._sync_annotation_panel()

        # Attach the optimized PCD as read-only reference in Stage 2 with the exact same Z slice
        self.pcd_path = self.pcd_doc.source_path
        self.canvas.set_pcd_points(self.pcd_doc.points)
        fz0, fz1 = self.pcd_doc.z_bounds()
        self._pcd_z_bounds = (fz0, fz1)
        self.pcd_panel.set_loaded(
            True,
            (self.pcd_doc.source_path.name if self.pcd_doc.source_path else "优化点云"),
            self.pcd_doc.num_points,
            fz0,
            fz1,
        )
        self.pcd_panel.set_z_range(z0, z1, emit=False)

        self.set_view_mode(self.VIEW_PLAIN)
        self.switch_stage(self.STAGE_GRID, animate=True)
        self.lbl_coord.setText(f"尺寸: {new_doc.width}×{new_doc.height} px | 分辨率: {new_doc.metadata.resolution} m/px")
        self.lbl_msg.setText(f"已生成{mode_tag} ({new_doc.width}×{new_doc.height} px)，已进入栅格优化")
        return True

    # ------------------------------------------------------------------
    # Stage Transitions (Drawer Slide + Confirmation)
    # ------------------------------------------------------------------
    def _on_toolbar_stage_clicked(self, target_stage: int) -> None:
        if target_stage == self.current_stage:
            return
        if target_stage == self.STAGE_PCD:
            self.switch_stage(self.STAGE_PCD, animate=True)
        elif target_stage == self.STAGE_ANNOTATE:
            self.request_enter_annotation(require_confirm=False)
        elif target_stage == self.STAGE_GRID:
            if self.current_stage == self.STAGE_ANNOTATE:
                self.request_return_to_grid_edit()
            else:
                self.switch_stage(self.STAGE_GRID, animate=True)
        # Re-sync toolbar checked button if user cancelled
        if self.current_stage in self._stage_buttons:
            self._stage_buttons[self.current_stage].setChecked(True)

    def request_enter_annotation(self, require_confirm: bool = True) -> bool:
        if self.doc is None:
            QMessageBox.information(self, "提示", "请先打开 2D 栅格地图 (.yaml / .pgm)，再进入栅格标注。")
            return False

        if self.doc.dirty:
            box = QMessageBox(self)
            box.setIcon(QMessageBox.Question)
            box.setWindowTitle("进入下一项：栅格标注")
            box.setText("当前栅格优化有未保存的修改，是否在进入「栅格标注」前保存并备份？")
            btn_save = box.addButton("保存并进入", QMessageBox.AcceptRole)
            btn_skip = box.addButton("不保存直接进入", QMessageBox.DestructiveRole)
            btn_cancel = box.addButton("取消", QMessageBox.RejectRole)
            box.setDefaultButton(btn_save)
            box.exec_()
            clicked = box.clickedButton()
            if clicked == btn_cancel:
                return False
            if clicked == btn_save:
                self.on_save_grid()
                if self.doc.dirty:
                    return False
        elif require_confirm:
            ans = QMessageBox.question(
                self,
                "进入下一项：栅格标注",
                "确认完成当前「栅格优化」，并切换左侧工具栏进入「栅格标注」？",
                QMessageBox.Yes | QMessageBox.Cancel,
                QMessageBox.Yes,
            )
            if ans != QMessageBox.Yes:
                return False

        self.switch_stage(self.STAGE_ANNOTATE, animate=True)
        return True

    def request_return_to_grid_edit(self) -> bool:
        if self.annotation_doc is not None and self.annotation_doc.dirty:
            box = QMessageBox(self)
            box.setIcon(QMessageBox.Question)
            box.setWindowTitle("返回上一项：栅格优化")
            box.setText("当前栅格标注有未保存的修改，返回「栅格优化」前是否先保存标注？")
            btn_save = box.addButton("保存并返回", QMessageBox.AcceptRole)
            btn_skip = box.addButton("不保存直接返回", QMessageBox.DestructiveRole)
            btn_cancel = box.addButton("取消", QMessageBox.RejectRole)
            box.setDefaultButton(btn_save)
            box.exec_()
            clicked = box.clickedButton()
            if clicked == btn_cancel:
                return False
            if clicked == btn_save:
                self.on_save_annotations()
                if self.annotation_doc.dirty:
                    return False

        self.switch_stage(self.STAGE_GRID, animate=True)
        return True

    def switch_stage(self, stage: int, animate: bool = True) -> None:
        if stage not in (self.STAGE_PCD, self.STAGE_GRID, self.STAGE_ANNOTATE):
            return
        self.current_stage = stage
        self.stage_drawer.slide_to_index(stage, animate=animate)
        if stage in self._stage_buttons:
            self._stage_buttons[stage].setChecked(True)

        if stage == self.STAGE_PCD:
            self._compare_key_held = False
            self._compare_btn_held = False
            self._sync_compare_state()
            self.canvas_stack.setCurrentWidget(self.pcd_canvas_3d)
            self.pcd_canvas_3d.mark_dirty()
            self.lbl_msg.setText("阶段 1 · 3D 点云优化：左键旋转，右键平移，滚轮缩放")
        elif stage == self.STAGE_ANNOTATE:
            self._compare_key_held = False
            self._compare_btn_held = False
            self._sync_compare_state()
            self.canvas_stack.setCurrentWidget(self.canvas)
            if self.doc is not None:
                if self.annotation_doc is None:
                    self.annotation_doc = AnnotationDocument.load_for_map(self.doc)
                    self.canvas.set_annotation_document(self.annotation_doc)
                elif self.annotation_doc.ensure_shape(self.doc.height, self.doc.width):
                    self.canvas.set_annotation_document(self.annotation_doc)
            self.canvas.set_stage("annotate")
            self._sync_annotation_panel()
            self.lbl_msg.setText("阶段 3 · 栅格标注：点击放 Goal 点（默认朝上，拖拽设朝向），或绘制禁行/限速区")
        else:
            self.canvas_stack.setCurrentWidget(self.canvas)
            self.canvas.set_stage("grid_edit")
            self.lbl_msg.setText("阶段 2 · 栅格优化")
        self._update_ui_state()

    def _sync_annotation_panel(self) -> None:
        if self.annotation_doc is None:
            self.annotation_panel.set_goals([], -1)
        else:
            self.annotation_panel.set_goals(self.annotation_doc.goals, self.canvas.selected_goal_idx)

    def _on_ann_tool_changed(self, tool_id: str) -> None:
        self.canvas.set_annotation_tool(tool_id)
        tip = {
            "goal": "Goal 点：左键点击默认朝上，按住拖拽设定朝向 yaw",
            "keepout": "禁行区：绘制 Nav2 Keepout 禁入遮罩（不修改原栅格）",
            "speed": f"限速区 ({self.canvas.ann_speed_percent}%)：绘制限速遮罩",
            "eraser": "擦除标注：清除禁行区与限速区",
        }.get(tool_id, "")
        self.lbl_msg.setText(tip)

    def _on_annotations_changed(self, msg: str) -> None:
        self._sync_annotation_panel()
        self._update_ui_state()
        self.lbl_msg.setText(msg)

    def _on_canvas_goal_selected(self, idx: int) -> None:
        self._sync_annotation_panel()

    def _on_goal_params_changed(self, idx: int, x: float, y: float, yaw_rad: float) -> None:
        if self.annotation_doc is not None and self.annotation_doc.update_goal(
            idx, x=x, y=y, yaw=yaw_rad
        ):
            self._sync_annotation_panel()
            self.canvas.update()
            self._update_ui_state()
            g = self.annotation_doc.goals[idx]
            self.lbl_msg.setText(
                f"已更新 {g.name}: ({g.x:+.3f}, {g.y:+.3f})m, yaw={math.degrees(g.yaw):+.1f}°"
            )

    def _on_goal_rename(self, idx: int, new_name: str) -> None:
        if self.annotation_doc is not None and self.annotation_doc.update_goal(idx, name=new_name):
            self._sync_annotation_panel()
            self.canvas.update()
            self._update_ui_state()
            self.lbl_msg.setText(f"已重命名为 {new_name}")

    def _on_goal_delete(self, idx: int) -> None:
        if self.annotation_doc is not None and self.annotation_doc.delete_goal(idx):
            self.canvas.set_selected_goal(-1)
            self._sync_annotation_panel()
            self.canvas.update()
            self._update_ui_state()
            self.lbl_msg.setText("已删除 Goal 点")

    def on_save_annotations(self) -> None:
        if self.doc is None or self.annotation_doc is None:
            return
        base_yaml = self.doc.yaml_path or (self.doc.image_path.with_suffix(".yaml") if self.doc.image_path else None)
        if base_yaml is None:
            QMessageBox.warning(self, "无法保存标注", "请先保存 2D 栅格地图以确定输出目录。")
            return
        try:
            saved_files, backup_files = self.annotation_doc.save(
                base_yaml, self.doc.metadata, create_backup=True
            )
        except Exception as exc:
            QMessageBox.critical(self, "保存标注失败", f"保存栅格标注时出错:\n{exc}")
            return

        self._update_ui_state()
        if not saved_files:
            self.lbl_msg.setText("当前无可导出的标注内容")
            QMessageBox.information(self, "提示", "当前没有 Goal 点、禁行区或限速区需要导出。")
            return

        file_lines = "\n".join(f"• {p.name}" for p in saved_files)
        bak_tip = (
            "\n\n已自动备份原标注文件：\n" + "\n".join(f"• {b.name}" for b in backup_files)
            if backup_files
            else ""
        )
        self.lbl_msg.setText(f"已导出 {len(saved_files)} 个标注文件到 {base_yaml.parent.name}/")
        QMessageBox.information(
            self,
            "标注导出成功",
            f"已保存到目录：{base_yaml.parent}\n\n导出文件：\n{file_lines}{bak_tip}",
        )

    # ------------------------------------------------------------------
    # Standard Handlers
    # ------------------------------------------------------------------
    def showEvent(self, event) -> None:
        super().showEvent(event)
        if self._needs_initial_fit and self.doc is not None:
            self._needs_initial_fit = False
            QTimer.singleShot(0, self.canvas.fit_to_view)

    def closeEvent(self, event) -> None:
        if not self._confirm_discard_or_save("关闭窗口"):
            event.ignore()
            return
        app = QApplication.instance()
        if app is not None:
            app.removeEventFilter(self)
        super().closeEvent(event)

    def select_tool(self, tool_id: str) -> None:
        self.canvas.set_tool(tool_id)
        btn = self._tool_buttons.get(tool_id)
        if btn is not None:
            btn.setChecked(True)
        tip = {
            "brush": "画笔 (B)：左键涂抹，按住 Shift 拖拽拉直线",
            "rect": "矩形 (R)：左键拖拽填充矩形",
            "polygon": "多边形填充 (L)：左键加顶点，双击/Enter 填充，Esc 取消",
            "fill": "区域填充 (G)：点击连通色块整体替换",
            "restore": "局部恢复原图 (E)：左键涂抹刷回原始像素，按住 Shift 直线恢复",
            "measure": "测距尺 (M)：左键拖拽测距（Esc 清除）",
        }.get(tool_id, "")
        self.lbl_msg.setText(tip)

    def on_remove_isolated_noise(self, max_area_px: int = 4) -> int:
        if self.doc is None:
            return 0
        before = self.doc.grid.copy()
        removed = remove_isolated_grid_noise(
            self.doc.grid, max_area_px=max_area_px, replacement=CELL_FREE
        )
        if removed > 0 and self.doc.commit_change(before):
            self.canvas.refresh_pixmaps()
            self.canvas.update()
            self._update_ui_state()
            self.lbl_msg.setText(f"去孤立噪点：已清除 {removed} 像素（未保存）")
        else:
            self.lbl_msg.setText("去孤立噪点：未检测到孤立噪点")
        return removed

    def on_solidify_hollow_obstacles(self) -> int:
        if self.doc is None:
            return 0
        before = self.doc.grid.copy()
        filled = solidify_hollow_obstacles(self.doc.grid)
        if filled > 0 and self.doc.commit_change(before):
            self.canvas.refresh_pixmaps()
            self.canvas.update()
            self._update_ui_state()
            self.lbl_msg.setText(f"空心障碍物实心化：已填充 {filled} 像素（未保存）")
        else:
            self.lbl_msg.setText("空心障碍物实心化：未检测到内部空洞")
        return filled

    def on_crop_and_pad(self, pad_px: int = 10) -> bool:
        if self.doc is None:
            return False
        old_w, old_h = self.doc.width, self.doc.height
        changed = crop_and_pad_grid(self.doc, pad_px=pad_px)
        if changed:
            if self.annotation_doc is not None:
                self.annotation_doc.ensure_shape(self.doc.height, self.doc.width)
            self.canvas.refresh_after_geometry_change(fit=True)
            self._update_ui_state()
            ox, oy, yaw = self.doc.metadata.origin
            self.lbl_coord.setText(
                f"尺寸: {self.doc.width}×{self.doc.height} px | 分辨率: {self.doc.metadata.resolution} m/px"
            )
            self.lbl_msg.setText(
                f"保坐标裁剪扩边：{old_w}×{old_h} → {self.doc.width}×{self.doc.height} px | "
                f"origin=[{ox:+.3f}, {oy:+.3f}, {yaw:+.3f}]"
            )
        else:
            self.lbl_msg.setText("保坐标裁剪扩边：当前边距已是最优，无需调整")
        return changed

    def _apply_slider_color(self, value: int) -> None:
        v = int(value)
        if v == int(CELL_OCCUPIED):
            fill, handle_bg, handle_border = "#141414", "#141414", "#94a3b8"
            sub_border = "#64748b"
        elif v == int(CELL_UNKNOWN):
            fill, handle_bg, handle_border = "#b9b9b9", "#b9b9b9", "#e2e8f0"
            sub_border = "#94a3b8"
        else:
            fill, handle_bg, handle_border = "#ffffff", "#ffffff", "#94a3b8"
            sub_border = "#cbd5e1"
        self.slider_size.setStyleSheet(
            f"""
            QSlider::groove:horizontal {{
                height: 6px;
                background: #363f4d;
                border: 1px solid #4b5563;
                border-radius: 3px;
            }}
            QSlider::sub-page:horizontal {{
                background: {fill};
                border: 1px solid {sub_border};
                border-radius: 3px;
            }}
            QSlider::handle:horizontal {{
                background: {handle_bg};
                border: 1.5px solid {handle_border};
                width: 12px;
                height: 12px;
                margin: -4px 0;
                border-radius: 3px;
            }}
            QSlider::handle:horizontal:hover {{
                border: 1.5px solid #60a5fa;
            }}
            """
        )

    def select_color(self, value: int) -> None:
        self.canvas.set_paint_value(value)
        btn = self._color_buttons.get(int(value))
        if btn is not None:
            btn.setChecked(True)
        self._apply_slider_color(value)

    def _on_size_changed(self, size: int) -> None:
        self.canvas.set_brush_size(size)
        self.lbl_brush_size.setText(f"{size}px")
        if self.doc is not None:
            meters = size * self.doc.metadata.resolution
            self.lbl_brush_size.setToolTip(f"{size} × {size} px ({meters:.2f} m)")

    def load_map(self, path: Path | str) -> bool:
        try:
            doc = MapDocument.load(path)
        except Exception as exc:
            QMessageBox.critical(self, "打开失败", f"无法打开地图文件:\n{exc}")
            return False

        self.doc = doc
        self.annotation_doc = AnnotationDocument.load_for_map(doc)
        self.pcd_path = None
        self._pcd_z_bounds = None
        self.pcd_panel.set_loaded(False)
        self.canvas.set_pcd_points(None)
        self.canvas.set_annotation_document(self.annotation_doc)
        self.canvas.set_document(doc, fit=True)
        self._sync_annotation_panel()
        self._needs_initial_fit = not self.isVisible()
        self._on_size_changed(self.slider_size.value())

        base_path = doc.yaml_path or doc.image_path
        sibling_pcd = base_path.with_suffix(".pcd") if base_path is not None else None
        pcd_hint = ""
        if sibling_pcd is not None and sibling_pcd.is_file():
            if self.load_pcd_reference(sibling_pcd, auto_enable=False):
                pcd_hint = f"（已关联只读点云 {sibling_pcd.name}）"
        ann_hint = "（已加载已有标注）" if self.annotation_doc.has_any() else ""

        self.set_view_mode(self.VIEW_PLAIN)
        self._update_ui_state()
        self.lbl_coord.setText(
            f"尺寸: {doc.width}×{doc.height} px | 分辨率: {doc.metadata.resolution} m/px"
        )
        self.lbl_msg.setText(f"已加载: {(doc.yaml_path or doc.image_path).name}{pcd_hint}{ann_hint}")
        return True

    def on_open_dialog(self) -> None:
        if not self._confirm_discard_or_save("打开新地图"):
            return
        start_dir = str(self.doc.yaml_path.parent) if (self.doc and self.doc.yaml_path) else str(Path.cwd())
        fname, _ = QFileDialog.getOpenFileName(
            self,
            "打开 2D 栅格地图",
            start_dir,
            "ROS 地图 (*.yaml *.yml *.pgm *.png);;所有文件 (*)",
        )
        if fname:
            self.load_map(fname)

    def on_save(self) -> None:
        if self.current_stage == self.STAGE_PCD:
            self.on_save_pcd()
            return
        if self.current_stage == self.STAGE_ANNOTATE:
            self.on_save_annotations()
            return
        self.on_save_grid()

    def on_save_grid(self) -> None:
        if self.doc is None:
            return
        if self.doc.yaml_path is None:
            self.on_save_as()
            return
        self._save_to(self.doc.yaml_path)

    def on_save_as(self) -> None:
        if self.doc is None:
            return
        start_dir = str(self.doc.yaml_path.parent) if self.doc.yaml_path else str(Path.cwd())
        fname, _ = QFileDialog.getSaveFileName(
            self,
            "另存为 ROS 地图 (.yaml + .pgm)",
            str(Path(start_dir) / "map_edited.yaml"),
            "ROS 地图配置 (*.yaml)",
        )
        if fname:
            self._save_to(Path(fname))

    def _save_to(self, target_yaml: Path) -> None:
        assert self.doc is not None
        try:
            saved_yaml, saved_pgm, backups = self.doc.save(target_yaml, create_backup=True)
        except Exception as exc:
            QMessageBox.critical(self, "保存失败", f"保存地图时出错:\n{exc}")
            return

        self._update_ui_state()
        self.lbl_msg.setText(f"已保存: {saved_yaml.name} (ROS2/Nav2 校验通过)")
        bak_tip = (
            f"\n已自动备份原文件: {backups[0].name} / {backups[1].name}"
            if backups is not None
            else ""
        )
        QMessageBox.information(
            self,
            "保存成功",
            f"已按 ROS 2 / Nav2 严格三值格式保存并通过校验：\n"
            f"YAML: {saved_yaml}\nPGM:  {saved_pgm}{bak_tip}",
        )

    def on_undo(self) -> None:
        if self.current_stage == self.STAGE_PCD:
            if self.pcd_doc is not None and self.pcd_doc.undo():
                self.pcd_canvas_3d.mark_dirty()
                self._refresh_pcd_stage_info()
                self._update_pcd_live_preview()
                self._update_ui_state()
                self.lbl_msg.setText("已撤销点云操作")
            return
        if self.current_stage == self.STAGE_ANNOTATE:
            if self.annotation_doc is not None and self.annotation_doc.undo():
                self.canvas.refresh_pixmaps()
                self.canvas.update()
                self._sync_annotation_panel()
                self._update_ui_state()
                self.lbl_msg.setText("已撤销标注")
            return
        if self.doc is not None:
            old_shape = self.doc.shape
            old_origin = list(self.doc.metadata.origin)
            if self.doc.undo():
                if self.doc.shape != old_shape or self.doc.metadata.origin != old_origin:
                    self.canvas.refresh_after_geometry_change(fit=(self.doc.shape != old_shape))
                    self.lbl_coord.setText(
                        f"尺寸: {self.doc.width}×{self.doc.height} px | 分辨率: {self.doc.metadata.resolution} m/px"
                    )
                else:
                    self.canvas.refresh_pixmaps()
                    self.canvas.update()
                self._update_ui_state()
                self.lbl_msg.setText("已撤销")

    def on_redo(self) -> None:
        if self.current_stage == self.STAGE_PCD:
            if self.pcd_doc is not None and self.pcd_doc.redo():
                self.pcd_canvas_3d.mark_dirty()
                self._refresh_pcd_stage_info()
                self._update_pcd_live_preview()
                self._update_ui_state()
                self.lbl_msg.setText("已重做点云操作")
            return
        if self.current_stage == self.STAGE_ANNOTATE:
            if self.annotation_doc is not None and self.annotation_doc.redo():
                self.canvas.refresh_pixmaps()
                self.canvas.update()
                self._sync_annotation_panel()
                self._update_ui_state()
                self.lbl_msg.setText("已重做标注")
            return
        if self.doc is not None:
            old_shape = self.doc.shape
            old_origin = list(self.doc.metadata.origin)
            if self.doc.redo():
                if self.doc.shape != old_shape or self.doc.metadata.origin != old_origin:
                    self.canvas.refresh_after_geometry_change(fit=(self.doc.shape != old_shape))
                    self.lbl_coord.setText(
                        f"尺寸: {self.doc.width}×{self.doc.height} px | 分辨率: {self.doc.metadata.resolution} m/px"
                    )
                else:
                    self.canvas.refresh_pixmaps()
                    self.canvas.update()
                self._update_ui_state()
                self.lbl_msg.setText("已重做")

    def on_reset(self) -> None:
        if self.current_stage == self.STAGE_PCD:
            if self.pcd_doc is not None and self.pcd_doc.reset_to_original():
                self.pcd_canvas_3d.fit_to_view()
                self._refresh_pcd_stage_info()
                self._update_pcd_live_preview()
                self._update_ui_state()
                self.lbl_msg.setText("已重置为原始点云")
            return
        if self.doc is not None:
            old_shape = self.doc.shape
            old_origin = list(self.doc.metadata.origin)
            if self.doc.reset_to_original():
                if self.doc.shape != old_shape or self.doc.metadata.origin != old_origin:
                    self.canvas.refresh_after_geometry_change(fit=(self.doc.shape != old_shape))
                    self.lbl_coord.setText(
                        f"尺寸: {self.doc.width}×{self.doc.height} px | 分辨率: {self.doc.metadata.resolution} m/px"
                    )
                else:
                    self.canvas.refresh_pixmaps()
                    self.canvas.update()
                self._update_ui_state()
                self.lbl_msg.setText("已重置为原图")

    def _on_document_changed(self, msg: str) -> None:
        self._update_ui_state()
        self.lbl_msg.setText(msg)

    def _on_cursor_moved(
        self, col: int, row: int, wx: float, wy: float, val: int, zmin: float, zmax: float
    ) -> None:
        name = {
            int(CELL_OCCUPIED): "黑(不可通行)",
            int(CELL_UNKNOWN): "灰(未探索)",
            int(CELL_FREE): "白(可通行)",
        }.get(val, str(val))
        pcd_part = ""
        if self.pcd_path is not None:
            if math.isfinite(zmin) and math.isfinite(zmax):
                pcd_part = f" | Z: {zmin:+.2f}~{zmax:+.2f}m"
            else:
                pcd_part = " | Z: 无点"
        self.lbl_coord.setText(
            f"({col}, {row}) | ({wx:+.2f}, {wy:+.2f})m | {name}{pcd_part} | {self.canvas.zoom * 100:.0f}%"
        )

    def _update_ui_state(self) -> None:
        has_doc = self.doc is not None
        has_pcd = self.pcd_doc is not None
        in_pcd = self.current_stage == self.STAGE_PCD
        in_ann = self.current_stage == self.STAGE_ANNOTATE

        if in_pcd:
            self.act_save.setEnabled(has_pcd)
            self.act_save_as.setEnabled(False)
            self.act_undo.setEnabled(has_pcd and self.pcd_doc.can_undo)
            self.act_redo.setEnabled(has_pcd and self.pcd_doc.can_redo)
            self.act_reset.setEnabled(has_pcd)
            self.act_fit.setEnabled(has_pcd)
        elif in_ann:
            self.act_save.setEnabled(has_doc)
            self.act_save_as.setEnabled(False)
            self.act_undo.setEnabled(self.annotation_doc is not None and self.annotation_doc.can_undo)
            self.act_redo.setEnabled(self.annotation_doc is not None and self.annotation_doc.can_redo)
            self.act_reset.setEnabled(False)
            self.act_fit.setEnabled(has_doc)
        else:
            self.act_save.setEnabled(has_doc)
            self.act_save_as.setEnabled(has_doc)
            self.act_undo.setEnabled(has_doc and self.doc.can_undo)
            self.act_redo.setEnabled(has_doc and self.doc.can_redo)
            self.act_reset.setEnabled(has_doc)
            self.act_fit.setEnabled(has_doc)

        self.btn_compare.setEnabled(has_doc and not in_ann and not in_pcd)
        self.btn_next_to_annotate.setEnabled(has_doc)
        self.btn_denoise.setEnabled(has_doc)
        self.btn_solidify.setEnabled(has_doc)
        self.btn_crop_pad.setEnabled(has_doc)
        self.annotation_panel.set_enabled_state(has_doc)
        for btn in self._mode_buttons.values():
            btn.setEnabled(has_doc)

        stage_label = {self.STAGE_PCD: "PCD 优化", self.STAGE_GRID: "栅格优化", self.STAGE_ANNOTATE: "栅格标注"}[
            self.current_stage
        ]
        active_name = None
        if in_pcd and self.pcd_doc is not None:
            active_name = self.pcd_doc.source_path.name if self.pcd_doc.source_path else "点云"
        elif self.doc is not None:
            active_name = (self.doc.yaml_path or self.doc.image_path or Path("未命名")).name

        is_dirty = (
            (self.pcd_doc is not None and self.pcd_doc.dirty)
            or (self.doc is not None and self.doc.dirty)
            or (self.annotation_doc is not None and self.annotation_doc.dirty)
        )
        star = " *" if is_dirty else ""
        if active_name:
            self.setWindowTitle(f"{active_name}{star} [{stage_label}] - 地图优化与标注工具")
        else:
            self.setWindowTitle(f"[{stage_label}] - 地图优化与标注工具")
