"""Left-sidebar drawer panel for Stage 3: Grid Annotation (Goals with yaw, Keepout, Speed)."""

from __future__ import annotations

import math
from typing import Dict, List, Optional

from PyQt5.QtCore import QSize, Qt, pyqtSignal
from PyQt5.QtWidgets import (
    QButtonGroup,
    QCheckBox,
    QDoubleSpinBox,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QSlider,
    QVBoxLayout,
    QWidget,
)

from .annotation_model import GoalPoint
from .icons import make_icon


class AnnotationPanel(QWidget):
    """Compact icon-driven left sidebar for Goal waypoints, Keepout zones, and Speed limit zones."""

    toolChanged = pyqtSignal(str)                  # "goal" | "keepout" | "speed" | "eraser"
    drawModeChanged = pyqtSignal(str)              # "brush" | "rect"
    brushSizeChanged = pyqtSignal(int)
    speedPercentChanged = pyqtSignal(int)
    layerVisibilityChanged = pyqtSignal(bool, bool, bool)  # goals, keepout, speed
    inflationReferenceToggled = pyqtSignal(bool)
    goalSelected = pyqtSignal(int)                 # index or -1
    goalParamsChanged = pyqtSignal(int, float, float, float)  # index, x, y, yaw_rad
    goalRenameRequested = pyqtSignal(int, str)     # index, new_name
    goalDeleteRequested = pyqtSignal(int)          # index
    saveRequested = pyqtSignal()
    prevStageRequested = pyqtSignal()

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setObjectName("sidebar")

        self._tool_buttons: Dict[str, QPushButton] = {}
        self._draw_buttons: Dict[str, QPushButton] = {}
        self._current_tool: str = "goal"
        self._current_draw_mode: str = "brush"
        self._goals_cache: List[GoalPoint] = []

        lay = QVBoxLayout(self)
        lay.setContentsMargins(8, 8, 8, 8)
        lay.setSpacing(6)

        # Stage badge
        hdr = QLabel("阶段 3 · 栅格标注")
        hdr.setStyleSheet(
            "color: #38bdf8; font-size: 11.5px; font-weight: 600; "
            "padding: 3px 6px; background-color: #1b2838; border-radius: 4px;"
        )
        lay.addWidget(hdr)

        # 1. Annotation Tools (Goal | Keepout | Speed | Eraser)
        lay.addWidget(self._section_label("标注工具"))
        tool_row = QHBoxLayout()
        tool_row.setSpacing(4)
        self.tool_group = QButtonGroup(self)
        self.tool_group.setExclusive(True)
        for tid, icon_name, tip in [
            ("goal", "goal", "Goal 路径点 (G)：点击默认朝上，按住拖拽设定朝向 yaw"),
            ("keepout", "keepout", "禁行区 (K)：绘制 Nav2 Keepout 禁入遮罩"),
            ("speed", "speed", "限速区 (S)：绘制 Nav2 Speed 限速遮罩"),
            ("eraser", "eraser", "擦除标注 (E)：可同时擦除禁行区、限速区与 Goal 点"),
        ]:
            btn = self._icon_btn(icon_name, tip, checkable=True, size=34)
            btn.clicked.connect(lambda checked, t=tid: self.select_tool(t))
            self.tool_group.addButton(btn)
            self._tool_buttons[tid] = btn
            tool_row.addWidget(btn)
        self._tool_buttons["goal"].setChecked(True)
        lay.addLayout(tool_row)

        # 2. Mask Draw Controls (hidden when Goal tool is active)
        self.mask_box = QWidget(self)
        m_lay = QVBoxLayout(self.mask_box)
        m_lay.setContentsMargins(0, 0, 0, 0)
        m_lay.setSpacing(6)

        m_lay.addWidget(self._section_label("绘制方式"))
        draw_row = QHBoxLayout()
        draw_row.setSpacing(5)
        self.draw_group = QButtonGroup(self)
        self.draw_group.setExclusive(True)
        for did, icon_name, tip in [
            ("brush", "brush", "画笔涂抹（按住 Shift 拉直线）"),
            ("rect", "rect", "矩形区域填充"),
        ]:
            btn = self._icon_btn(icon_name, tip, checkable=True, size=30)
            btn.clicked.connect(lambda checked, d=did: self.select_draw_mode(d))
            self.draw_group.addButton(btn)
            self._draw_buttons[did] = btn
            draw_row.addWidget(btn)
        self._draw_buttons["brush"].setChecked(True)
        m_lay.addLayout(draw_row)

        m_lay.addWidget(self._section_label("画笔粗细"))
        sz_row = QHBoxLayout()
        sz_row.setSpacing(6)
        self.slider_size = QSlider(Qt.Horizontal)
        self.slider_size.setRange(1, 25)
        self.slider_size.setValue(5)
        self.slider_size.valueChanged.connect(self._on_size_changed)
        self.lbl_size = QLabel("5px")
        self.lbl_size.setFixedWidth(34)
        self.lbl_size.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        self.lbl_size.setStyleSheet("font-family: monospace; color: #cbd5e1;")
        sz_row.addWidget(self.slider_size, 1)
        sz_row.addWidget(self.lbl_size)
        m_lay.addLayout(sz_row)
        lay.addWidget(self.mask_box)

        # 3. Speed Limit Percentage Controls (only when Speed tool is active)
        self.speed_box = QWidget(self)
        sp_lay = QVBoxLayout(self.speed_box)
        sp_lay.setContentsMargins(0, 0, 0, 0)
        sp_lay.setSpacing(5)
        sp_lay.addWidget(self._section_label("限速比例（最大速度 %）"))
        sp_row = QHBoxLayout()
        sp_row.setSpacing(6)
        self.slider_speed = QSlider(Qt.Horizontal)
        self.slider_speed.setRange(10, 90)
        self.slider_speed.setSingleStep(5)
        self.slider_speed.setValue(50)
        self.slider_speed.valueChanged.connect(self._on_speed_changed)
        self.lbl_speed = QLabel("50%")
        self.lbl_speed.setFixedWidth(34)
        self.lbl_speed.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        self.lbl_speed.setStyleSheet("font-family: monospace; color: #fbbf24;")
        sp_row.addWidget(self.slider_speed, 1)
        sp_row.addWidget(self.lbl_speed)
        sp_lay.addLayout(sp_row)

        preset_row = QHBoxLayout()
        preset_row.setSpacing(4)
        for pct in (30, 50, 70):
            pbtn = QPushButton(f"{pct}%")
            pbtn.setObjectName("presetBtn")
            pbtn.setFixedHeight(22)
            pbtn.clicked.connect(lambda checked, v=pct: self.slider_speed.setValue(v))
            preset_row.addWidget(pbtn)
        sp_lay.addLayout(preset_row)
        lay.addWidget(self.speed_box)

        lay.addWidget(self._sep())

        # 4. Layer Visibility Toggles
        lay.addWidget(self._section_label("图层显示"))
        self.chk_goals = QCheckBox("Goal 路径点")
        self.chk_goals.setChecked(True)
        self.chk_keepout = QCheckBox("禁行区 (Keepout)")
        self.chk_keepout.setChecked(True)
        self.chk_speed = QCheckBox("限速区 (Speed)")
        self.chk_speed.setChecked(True)
        for chk in (self.chk_goals, self.chk_keepout, self.chk_speed):
            chk.setStyleSheet("font-size: 11.5px; color: #cbd5e1;")
            chk.toggled.connect(self._emit_visibility)
            lay.addWidget(chk)

        self.chk_inflation = QCheckBox("膨胀参考（净空预览）")
        self.chk_inflation.setChecked(False)
        self.chk_inflation.setToolTip("临时叠加机器人半径与膨胀半径预览，方便在安全净空内落点")
        self.chk_inflation.setStyleSheet("font-size: 11.5px; color: #94a3b8;")
        self.chk_inflation.toggled.connect(self.inflationReferenceToggled.emit)
        lay.addWidget(self.chk_inflation)

        # 5. Goal Waypoints Section (ONLY visible when Goal tool is active)
        self.goal_section_box = QWidget(self)
        gs_lay = QVBoxLayout(self.goal_section_box)
        gs_lay.setContentsMargins(0, 0, 0, 0)
        gs_lay.setSpacing(6)

        gs_lay.addWidget(self._sep())
        gs_lay.addWidget(self._section_label("Goal 列表"))
        self.goal_list = QListWidget()
        self.goal_list.setMaximumHeight(110)
        self.goal_list.setStyleSheet(
            "QListWidget { background-color: #16191f; border: 1px solid #39414d; "
            "border-radius: 4px; font-size: 11.5px; }"
            "QListWidget::item { padding: 3px 5px; }"
            "QListWidget::item:selected { background-color: #2563eb; color: #ffffff; }"
        )
        self.goal_list.currentRowChanged.connect(self._on_goal_row_changed)
        gs_lay.addWidget(self.goal_list)

        g_act_row = QHBoxLayout()
        g_act_row.setSpacing(5)
        self.btn_rename_goal = QPushButton("重命名")
        self.btn_rename_goal.setObjectName("presetBtn")
        self.btn_rename_goal.setFixedHeight(25)
        self.btn_rename_goal.clicked.connect(self._on_rename_goal)
        self.btn_del_goal = QPushButton("删除")
        self.btn_del_goal.setObjectName("presetBtn")
        self.btn_del_goal.setFixedHeight(25)
        self.btn_del_goal.clicked.connect(self._on_delete_goal)
        g_act_row.addWidget(self.btn_rename_goal)
        g_act_row.addWidget(self.btn_del_goal)
        gs_lay.addLayout(g_act_row)

        # Selected Goal Parameter Editor (X, Y, Yaw with typing / wheel / up-down arrows)
        self.goal_editor_box = QWidget(self.goal_section_box)
        ge_lay = QVBoxLayout(self.goal_editor_box)
        ge_lay.setContentsMargins(0, 2, 0, 0)
        ge_lay.setSpacing(4)
        ge_lay.addWidget(self._section_label("选中 Goal 参数"))
        ge_form = QFormLayout()
        ge_form.setContentsMargins(0, 0, 0, 0)
        ge_form.setSpacing(5)

        self.spn_goal_x = QDoubleSpinBox()
        self.spn_goal_x.setRange(-9999.0, 9999.0)
        self.spn_goal_x.setSingleStep(0.05)
        self.spn_goal_x.setDecimals(3)
        self.spn_goal_x.setSuffix("m")
        self.spn_goal_x.setToolTip("世界坐标 X（支持手输、滚轮或上下键微调）")
        self.spn_goal_x.valueChanged.connect(self._on_goal_spin_changed)
        ge_form.addRow("X", self.spn_goal_x)

        self.spn_goal_y = QDoubleSpinBox()
        self.spn_goal_y.setRange(-9999.0, 9999.0)
        self.spn_goal_y.setSingleStep(0.05)
        self.spn_goal_y.setDecimals(3)
        self.spn_goal_y.setSuffix("m")
        self.spn_goal_y.setToolTip("世界坐标 Y（支持手输、滚轮或上下键微调）")
        self.spn_goal_y.valueChanged.connect(self._on_goal_spin_changed)
        ge_form.addRow("Y", self.spn_goal_y)

        self.spn_goal_yaw = QDoubleSpinBox()
        self.spn_goal_yaw.setRange(-180.0, 180.0)
        self.spn_goal_yaw.setSingleStep(5.0)
        self.spn_goal_yaw.setDecimals(1)
        self.spn_goal_yaw.setWrapping(True)
        self.spn_goal_yaw.setSuffix("°")
        self.spn_goal_yaw.setToolTip("朝向角 Yaw（支持手输、滚轮或上下键微调）")
        self.spn_goal_yaw.valueChanged.connect(self._on_goal_spin_changed)
        ge_form.addRow("Yaw", self.spn_goal_yaw)

        ge_lay.addLayout(ge_form)
        self.goal_editor_box.setVisible(False)
        gs_lay.addWidget(self.goal_editor_box)
        lay.addWidget(self.goal_section_box)

        lay.addStretch(1)
        lay.addWidget(self._sep())

        # 6. Export & Previous Stage Drawer Button
        self.btn_save = QPushButton("保存并导出标注")
        self.btn_save.setIcon(make_icon("save", size=16))
        self.btn_save.setFixedHeight(32)
        self.btn_save.setStyleSheet(
            "QPushButton { background-color: #1d4ed8; border: 1px solid #3b82f6; font-weight: 600; }"
            "QPushButton:hover { background-color: #2563eb; }"
        )
        self.btn_save.clicked.connect(self.saveRequested.emit)
        lay.addWidget(self.btn_save)

        self.btn_prev = QPushButton("上一项：栅格优化")
        self.btn_prev.setIcon(make_icon("prev_stage", size=16))
        self.btn_prev.setFixedHeight(30)
        self.btn_prev.setToolTip("滑回栅格优化工具栏")
        self.btn_prev.clicked.connect(self.prevStageRequested.emit)
        lay.addWidget(self.btn_prev)

        self._sync_context_visibility()
        self._update_goal_buttons()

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

    def _sync_context_visibility(self) -> None:
        self.goal_section_box.setVisible(self._current_tool == "goal")
        self.mask_box.setVisible(self._current_tool in ("keepout", "speed", "eraser"))
        self.speed_box.setVisible(self._current_tool == "speed")

    def select_tool(self, tool_id: str) -> None:
        if tool_id not in self._tool_buttons:
            return
        self._current_tool = tool_id
        btn = self._tool_buttons[tool_id]
        if not btn.isChecked():
            btn.setChecked(True)
        self._sync_context_visibility()
        self.toolChanged.emit(tool_id)

    def select_draw_mode(self, mode: str) -> None:
        if mode not in self._draw_buttons:
            return
        self._current_draw_mode = mode
        btn = self._draw_buttons[mode]
        if not btn.isChecked():
            btn.setChecked(True)
        self.drawModeChanged.emit(mode)

    def _on_size_changed(self, size: int) -> None:
        self.lbl_size.setText(f"{size}px")
        self.brushSizeChanged.emit(int(size))

    def _on_speed_changed(self, pct: int) -> None:
        self.lbl_speed.setText(f"{pct}%")
        self.speedPercentChanged.emit(int(pct))

    def _emit_visibility(self) -> None:
        self.layerVisibilityChanged.emit(
            self.chk_goals.isChecked(),
            self.chk_keepout.isChecked(),
            self.chk_speed.isChecked(),
        )

    def set_goals(self, goals: List[GoalPoint], selected_index: int = -1) -> None:
        self._goals_cache = [g.copy() for g in goals]
        self.goal_list.blockSignals(True)
        self.goal_list.clear()
        for idx, g in enumerate(goals):
            deg = math.degrees(g.yaw)
            item = QListWidgetItem(f"{idx + 1}. {g.name} ({deg:+.0f}°)")
            item.setToolTip(f"x={g.x:+.3f}m, y={g.y:+.3f}m, yaw={deg:+.1f}°")
            self.goal_list.addItem(item)
        if 0 <= selected_index < len(goals):
            self.goal_list.setCurrentRow(selected_index)
        else:
            self.goal_list.setCurrentRow(-1)
        self.goal_list.blockSignals(False)
        self._sync_goal_editor(selected_index)
        self._update_goal_buttons()

    def _sync_goal_editor(self, row: int) -> None:
        if 0 <= row < len(self._goals_cache):
            g = self._goals_cache[row]
            self.goal_editor_box.setVisible(True)
            for spn, val in (
                (self.spn_goal_x, g.x),
                (self.spn_goal_y, g.y),
                (self.spn_goal_yaw, math.degrees(g.yaw)),
            ):
                spn.blockSignals(True)
                spn.setValue(val)
                spn.blockSignals(False)
        else:
            self.goal_editor_box.setVisible(False)

    def _on_goal_spin_changed(self) -> None:
        row = self.goal_list.currentRow()
        if not (0 <= row < len(self._goals_cache)):
            return
        x = float(self.spn_goal_x.value())
        y = float(self.spn_goal_y.value())
        yaw_rad = math.radians(float(self.spn_goal_yaw.value()))
        self.goalParamsChanged.emit(row, x, y, yaw_rad)

    def _on_goal_row_changed(self, row: int) -> None:
        self._sync_goal_editor(row)
        self._update_goal_buttons()
        self.goalSelected.emit(int(row))

    def _update_goal_buttons(self) -> None:
        has_sel = self.goal_list.currentRow() >= 0
        self.btn_rename_goal.setEnabled(has_sel)
        self.btn_del_goal.setEnabled(has_sel)

    def _on_rename_goal(self) -> None:
        row = self.goal_list.currentRow()
        if row < 0:
            return
        curr_text = self.goal_list.item(row).text()
        # Strip leading "N. " and trailing " (+90°)"
        default_name = curr_text.split(". ", 1)[-1].rsplit(" (", 1)[0]
        new_name, ok = QInputDialog.getText(self, "重命名 Goal 点", "输入新名称:", text=default_name)
        if ok and new_name.strip():
            self.goalRenameRequested.emit(row, new_name.strip())

    def _on_delete_goal(self) -> None:
        row = self.goal_list.currentRow()
        if row >= 0:
            self.goalDeleteRequested.emit(row)

    def set_enabled_state(self, has_doc: bool) -> None:
        self.btn_save.setEnabled(has_doc)
        self.goal_list.setEnabled(has_doc)
        for btn in self._tool_buttons.values():
            btn.setEnabled(has_doc)
        for btn in self._draw_buttons.values():
            btn.setEnabled(has_doc)
        self._update_goal_buttons()
