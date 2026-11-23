"""Sleek, icon-driven, left-docked PyQt5 GUI for 2D occupancy grid map editing."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Dict, Optional

from PyQt5.QtCore import QEvent, QSize, Qt, QTimer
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
    QSlider,
    QStackedWidget,
    QStatusBar,
    QToolBar,
    QVBoxLayout,
    QWidget,
)

from .canvas import MapCanvas
from .icons import make_icon, make_swatch_icon
from .map_model import CELL_FREE, CELL_OCCUPIED, CELL_UNKNOWN, MapDocument, load_pcd_xyz
from .pcd_controls import PcdCompactPanel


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

    def __init__(self, initial_path: Optional[Path | str] = None) -> None:
        super().__init__()
        self.setWindowTitle("2D 栅格地图微调工具")
        self.resize(1120, 740)
        self.setAcceptDrops(True)
        self.setStyleSheet(STYLESHEET)

        self.doc: Optional[MapDocument] = None
        self.pcd_path: Optional[Path] = None
        self._pcd_z_bounds: Optional[tuple[float, float]] = None
        self.view_mode: str = self.VIEW_PLAIN
        self.canvas = MapCanvas(self)
        self._needs_initial_fit = False
        self._tool_buttons: Dict[str, QPushButton] = {}
        self._color_buttons: Dict[int, QPushButton] = {}
        self._mode_buttons: Dict[str, QPushButton] = {}
        self._compare_key_held = False
        self._compare_btn_held = False

        self._build_toolbar()
        self._build_body()
        self._build_statusbar()
        self._bind_shortcuts()

        app = QApplication.instance()
        if app is not None:
            app.installEventFilter(self)

        self.canvas.documentChanged.connect(self._on_document_changed)
        self.canvas.cursorMoved.connect(self._on_cursor_moved)
        self.canvas.measureUpdated.connect(self.lbl_msg.setText)

        if initial_path is not None:
            self.load_map(Path(initial_path))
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
        self.act_fit.triggered.connect(self.canvas.fit_to_view)
        tb.addAction(self.act_fit)

        tb.addSeparator()

        self.btn_compare = QPushButton()
        self.btn_compare.setObjectName("compareBtn")
        self.btn_compare.setIcon(make_icon("compare"))
        self.btn_compare.setIconSize(QSize(22, 22))
        self.btn_compare.setFixedSize(36, 32)
        self.btn_compare.setToolTip("按住对比原图，松开恢复当前（也可长按 V 键）")
        self.btn_compare.pressed.connect(self._on_compare_btn_pressed)
        self.btn_compare.released.connect(self._on_compare_btn_released)
        tb.addWidget(self.btn_compare)

    @staticmethod
    def _sep() -> QFrame:
        line = QFrame()
        line.setObjectName("sepLine")
        line.setFrameShape(QFrame.HLine)
        return line

    @staticmethod
    def _section_label(text: str) -> QLabel:
        lbl = QLabel(text)
        lbl.setStyleSheet("color: #94a3b8; font-size: 11px; padding-left: 2px; margin-top: 2px;")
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

        sidebar_scroll = QScrollArea()
        sidebar_scroll.setObjectName("sidebar")
        sidebar_scroll.setFixedWidth(196)
        sidebar_scroll.setWidgetResizable(True)
        sidebar_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        sidebar_scroll.setFrameShape(QScrollArea.NoFrame)

        sidebar = QWidget()
        sidebar.setObjectName("sidebar")
        s_lay = QVBoxLayout(sidebar)
        s_lay.setContentsMargins(8, 10, 8, 10)
        s_lay.setSpacing(8)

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
        self.lbl_brush_size.setFixedWidth(36)
        self.lbl_brush_size.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        self.lbl_brush_size.setStyleSheet("font-family: monospace; color: #cbd5e1;")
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

        sidebar_scroll.setWidget(sidebar)
        h_lay.addWidget(sidebar_scroll)
        h_lay.addWidget(self.canvas, 1)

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
    # Press-and-Hold Original Comparison ('V' key + Toolbar Eye Button)
    # ------------------------------------------------------------------
    def eventFilter(self, obj, event) -> bool:
        etype = event.type()
        if etype == QEvent.KeyPress and not event.isAutoRepeat() and event.key() == Qt.Key_V:
            if self.isActiveWindow() and self.doc is not None and not isinstance(
                self.focusWidget(), QDoubleSpinBox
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
        if pcd_files:
            if self.doc is None:
                QMessageBox.information(self, "提示", "请先拖入或打开 2D 栅格地图 (.yaml / .pgm)，再加载参考点云。")
            else:
                self.load_pcd_reference(pcd_files[0], auto_enable=True)
        event.acceptProposedAction()

    def _confirm_discard_or_save(self, action_desc: str = "继续操作") -> bool:
        """If current map has unsaved edits, prompt Save / Discard / Cancel. Returns True if OK to proceed."""
        if self.doc is None or not self.doc.dirty:
            return True
        name = (self.doc.yaml_path or self.doc.image_path or Path("当前地图")).name
        box = QMessageBox(self)
        box.setIcon(QMessageBox.Question)
        box.setWindowTitle("未保存的修改")
        box.setText(f"地图 “{name}” 有未保存的修改，是否在{action_desc}前保存？")
        btn_save = box.addButton("保存", QMessageBox.AcceptRole)
        btn_discard = box.addButton("不保存", QMessageBox.DestructiveRole)
        btn_cancel = box.addButton("取消", QMessageBox.RejectRole)
        box.setDefaultButton(btn_save)
        box.exec_()
        clicked = box.clickedButton()
        if clicked == btn_cancel:
            return False
        if clicked == btn_save:
            self.on_save()
            return not self.doc.dirty
        return clicked == btn_discard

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
            "fill": "区域填充 (G)：点击连通色块整体替换",
            "measure": "测距尺 (M)：左键拖拽测距（Esc 清除）",
        }.get(tool_id, "")
        self.lbl_msg.setText(tip)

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
        self.pcd_path = None
        self._pcd_z_bounds = None
        self.pcd_panel.set_loaded(False)
        self.canvas.set_pcd_points(None)
        self.canvas.set_document(doc, fit=True)
        self._needs_initial_fit = not self.isVisible()
        self._on_size_changed(self.slider_size.value())

        base_path = doc.yaml_path or doc.image_path
        sibling_pcd = base_path.with_suffix(".pcd") if base_path is not None else None
        pcd_hint = ""
        if sibling_pcd is not None and sibling_pcd.is_file():
            if self.load_pcd_reference(sibling_pcd, auto_enable=False):
                pcd_hint = f"（已关联只读点云 {sibling_pcd.name}）"

        self.set_view_mode(self.VIEW_PLAIN)
        self._update_ui_state()
        self.lbl_coord.setText(
            f"尺寸: {doc.width}×{doc.height} px | 分辨率: {doc.metadata.resolution} m/px"
        )
        self.lbl_msg.setText(f"已加载: {(doc.yaml_path or doc.image_path).name}{pcd_hint}")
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
        if self.doc is not None and self.doc.undo():
            self.canvas.refresh_pixmaps()
            self.canvas.update()
            self._update_ui_state()
            self.lbl_msg.setText("已撤销")

    def on_redo(self) -> None:
        if self.doc is not None and self.doc.redo():
            self.canvas.refresh_pixmaps()
            self.canvas.update()
            self._update_ui_state()
            self.lbl_msg.setText("已重做")

    def on_reset(self) -> None:
        if self.doc is not None and self.doc.reset_to_original():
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
        self.act_save.setEnabled(has_doc)
        self.act_save_as.setEnabled(has_doc)
        self.act_undo.setEnabled(has_doc and self.doc.can_undo)
        self.act_redo.setEnabled(has_doc and self.doc.can_redo)
        self.act_reset.setEnabled(has_doc)
        self.act_fit.setEnabled(has_doc)
        self.btn_compare.setEnabled(has_doc)
        for btn in self._mode_buttons.values():
            btn.setEnabled(has_doc)

        if self.doc is not None:
            name = (self.doc.yaml_path or self.doc.image_path or Path("未命名")).name
            star = " *" if self.doc.dirty else ""
            self.setWindowTitle(f"{name}{star} - 2D 栅格地图微调工具")
        else:
            self.setWindowTitle("2D 栅格地图微调工具")
