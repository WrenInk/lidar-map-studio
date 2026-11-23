"""Automated tests for the 2D occupancy grid pixel editor."""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from map_optimizer.map_model import (
    CELL_FREE,
    CELL_OCCUPIED,
    CELL_UNKNOWN,
    MapDocument,
    MapMetadata,
    compute_clearance_map,
    decode_grayscale_to_trinary,
    encode_trinary_to_grayscale,
    flood_fill,
    load_pcd_xyz,
    paint_brush,
    paint_rect,
    paint_stroke,
    project_pcd_to_grid,
    verify_saved_map,
)

REAL_SIM_MAP_YAML = Path("/home/xiaocheng/slam_study/maps/map.yaml")
REAL_SIM_MAP_PCD = Path("/home/xiaocheng/slam_study/maps/map.pcd")
SLAM_STUDY_NAV_STACK_SRC = Path("/home/xiaocheng/slam_study/src/nav_stack")


class TestCorePixelEditor(unittest.TestCase):
    def test_trinary_roundtrip_and_strict_values(self) -> None:
        grid = np.array(
            [
                [CELL_OCCUPIED, CELL_UNKNOWN, CELL_FREE],
                [CELL_FREE, CELL_OCCUPIED, CELL_UNKNOWN],
            ],
            dtype=np.int8,
        )
        for negate in (0, 1):
            for ft, ot in ((0.196, 0.65), (0.10, 0.80)):
                gray = encode_trinary_to_grayscale(grid, ft, ot, negate)
                self.assertLessEqual(len(np.unique(gray)), 3)
                decoded = decode_grayscale_to_trinary(gray, ft, ot, negate)
                np.testing.assert_array_equal(decoded, grid)

    def test_brush_rect_flood_fill_and_clearance(self) -> None:
        g = np.full((30, 30), CELL_FREE, dtype=np.int8)
        # 1x1 exact single pixel
        paint_brush(g, col=5, row=6, size=1, value=CELL_OCCUPIED)
        self.assertEqual(int(np.count_nonzero(g == CELL_OCCUPIED)), 1)
        self.assertEqual(g[6, 5], CELL_OCCUPIED)

        # Continuous stroke
        paint_stroke(g, 2, 10, 12, 10, size=3, value=CELL_UNKNOWN, shape="square")
        self.assertTrue(np.all(g[9:12, 1:14] == CELL_UNKNOWN))

        # Crisp filled rectangle (clamped cleanly if out of bounds)
        cnt_rect = paint_rect(g, 18, 18, 25, 24, CELL_OCCUPIED)
        self.assertEqual(cnt_rect, 8 * 7)
        self.assertTrue(np.all(g[18:25, 18:26] == CELL_OCCUPIED))

        # Hollow out inside of rectangle as unknown, then flood-fill it back to occupied
        paint_rect(g, 20, 20, 23, 22, CELL_UNKNOWN)
        cnt_fill = flood_fill(g, 21, 21, CELL_OCCUPIED)
        self.assertEqual(cnt_fill, 4 * 3)
        self.assertTrue(np.all(g[18:25, 18:26] == CELL_OCCUPIED))
        # No-op flood fill on already same value
        self.assertEqual(flood_fill(g, 21, 21, CELL_OCCUPIED), 0)

        # Clearance map matches exact metric distance
        clr = compute_clearance_map(g, resolution=0.05)
        self.assertAlmostEqual(float(clr[18, 18]), 0.0, places=5)
        self.assertAlmostEqual(float(clr[18, 16]), 0.10, places=3)  # 2 px * 0.05m
        self.assertTrue(set(np.unique(g).tolist()).issubset({-1, 0, 100}))

    def test_undo_redo_reset_and_backup(self) -> None:
        g = np.full((16, 16), CELL_FREE, dtype=np.int8)
        doc = MapDocument(g, MapMetadata(resolution=0.05, origin=[0.0, 0.0, 0.0]))
        before = doc.grid.copy()
        paint_brush(doc.grid, 4, 4, size=3, value=CELL_OCCUPIED)
        self.assertTrue(doc.commit_change(before))
        self.assertTrue(doc.can_undo)

        self.assertTrue(doc.undo())
        np.testing.assert_array_equal(doc.grid, g)
        self.assertTrue(doc.redo())
        self.assertEqual(doc.grid[4, 4], CELL_OCCUPIED)
        self.assertTrue(doc.reset_to_original())
        np.testing.assert_array_equal(doc.grid, g)

        with tempfile.TemporaryDirectory() as tmp:
            yp = Path(tmp) / "m.yaml"
            doc.save(yp, create_backup=True)
            self.assertFalse(yp.with_name("m.yaml.bak").exists())
            b2 = doc.grid.copy()
            paint_brush(doc.grid, 2, 2, size=1, value=CELL_UNKNOWN)
            doc.commit_change(b2)
            _, _, backups = doc.save(yp, create_backup=True)
            self.assertIsNotNone(backups)
            self.assertTrue(backups[0].is_file() and backups[1].is_file())
            verify_saved_map(yp, expected_grid=doc.grid)


class TestRealSimulationMapAndROS2(unittest.TestCase):
    @unittest.skipUnless(REAL_SIM_MAP_YAML.is_file(), "slam_study simulation map not found")
    def test_edit_real_map_and_load_in_nav_stack_and_nav2(self) -> None:
        doc = MapDocument.load(REAL_SIM_MAP_YAML)
        self.assertEqual(doc.shape, (220, 224))

        before = doc.grid.copy()
        paint_rect(doc.grid, 52, 126, 58, 132, CELL_OCCUPIED)
        flood_fill(doc.grid, 190, 190, CELL_FREE)
        paint_brush(doc.grid, col=5, row=5, size=2, value=CELL_UNKNOWN)
        self.assertTrue(doc.commit_change(before))

        with tempfile.TemporaryDirectory() as tmp:
            out_yaml = Path(tmp) / "map_edited.yaml"
            saved_yaml, _, _ = doc.save(out_yaml, create_backup=False)
            verify_saved_map(saved_yaml, expected_grid=doc.grid)

            if SLAM_STUDY_NAV_STACK_SRC.is_dir():
                sys.path.insert(0, str(SLAM_STUDY_NAV_STACK_SRC))
                try:
                    from nav_stack.map_io import load_occupancy_map

                    values, res, origin = load_occupancy_map(saved_yaml)
                    self.assertAlmostEqual(res, doc.metadata.resolution)
                    np.testing.assert_allclose(origin, doc.metadata.origin, atol=1e-9)
                    np.testing.assert_array_equal(values, doc.to_ros_grid())
                finally:
                    sys.path.remove(str(SLAM_STUDY_NAV_STACK_SRC))

            if Path("/opt/ros/humble/lib/nav2_map_server/map_server").is_file():
                self._verify_nav2_map_server(saved_yaml, doc)

    @unittest.skipUnless(
        REAL_SIM_MAP_YAML.is_file() and REAL_SIM_MAP_PCD.is_file(),
        "slam_study simulation map/pcd not found",
    )
    def test_readonly_pcd_projection_and_immutability(self) -> None:
        before_hash = hashlib.sha256(REAL_SIM_MAP_PCD.read_bytes()).hexdigest()
        doc = MapDocument.load(REAL_SIM_MAP_YAML)
        pts = load_pcd_xyz(REAL_SIM_MAP_PCD)
        self.assertGreater(len(pts), 100000)
        self.assertEqual(pts.shape[1], 3)

        mask_all, zmin_all, zmax_all = project_pcd_to_grid(
            pts, doc.height, doc.width, doc.metadata.resolution, doc.metadata.origin
        )
        mask_obs, _, _ = project_pcd_to_grid(
            pts,
            doc.height,
            doc.width,
            doc.metadata.resolution,
            doc.metadata.origin,
            z_min=0.05,
            z_max=1.60,
        )
        self.assertGreater(int(np.count_nonzero(mask_all)), 30000)
        # Filtering out flat ground leaves fewer projected cells than full height
        self.assertGreater(int(np.count_nonzero(mask_obs)), 3000)
        self.assertLess(int(np.count_nonzero(mask_obs)), int(np.count_nonzero(mask_all)))
        self.assertTrue(np.all(np.isfinite(zmin_all[mask_all])))
        self.assertTrue(np.all(np.isfinite(zmax_all[mask_all])))

        # Guarantee source map.pcd was never touched
        after_hash = hashlib.sha256(REAL_SIM_MAP_PCD.read_bytes()).hexdigest()
        self.assertEqual(before_hash, after_hash)

    def _verify_nav2_map_server(self, yaml_path: Path, doc: MapDocument) -> None:
        script = f"""
import time, subprocess
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, DurabilityPolicy, ReliabilityPolicy
from nav_msgs.msg import OccupancyGrid
from lifecycle_msgs.srv import ChangeState
from lifecycle_msgs.msg import Transition

rclpy.init()
node = Node('brush_map_verifier')
received = []
qos = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL, reliability=ReliabilityPolicy.RELIABLE)
node.create_subscription(OccupancyGrid, '/test_brush_map', lambda m: received.append(m), qos)

proc = subprocess.Popen([
    '/opt/ros/humble/lib/nav2_map_server/map_server',
    '--ros-args',
    '-r', '__node:=test_brush_map_server',
    '-r', 'map:=/test_brush_map',
    '-p', 'yaml_filename:={yaml_path}',
], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
try:
    cli = node.create_client(ChangeState, '/test_brush_map_server/change_state')
    assert cli.wait_for_service(timeout_sec=8.0)
    for tid in (Transition.TRANSITION_CONFIGURE, Transition.TRANSITION_ACTIVATE):
        req = ChangeState.Request()
        req.transition.id = tid
        fut = cli.call_async(req)
        rclpy.spin_until_future_complete(node, fut, timeout_sec=5.0)
        assert fut.result() and fut.result().success
    t0 = time.time()
    while not received and time.time() - t0 < 6.0:
        rclpy.spin_once(node, timeout_sec=0.1)
    assert received
    m = received[-1]
    np.save('{yaml_path.parent / "nav2_grid.npy"}', np.array(m.data, dtype=np.int8).reshape((m.info.height, m.info.width)))
finally:
    proc.terminate()
    try:
        proc.wait(timeout=3)
    except subprocess.TimeoutExpired:
        proc.kill()
    node.destroy_node()
    rclpy.shutdown()
"""
        cmd = f"source /opt/ros/humble/setup.bash && python3 -c {subprocess.list2cmdline([script])}"
        res = subprocess.run(["bash", "-lc", cmd], capture_output=True, text=True, timeout=25)
        self.assertEqual(res.returncode, 0, f"nav2_map_server failed:\n{res.stdout}\n{res.stderr}")
        nav2_grid = np.load(yaml_path.parent / "nav2_grid.npy")
        np.testing.assert_array_equal(nav2_grid, doc.to_ros_grid())


class TestGUIFeaturesSmoke(unittest.TestCase):
    @unittest.skipUnless(REAL_SIM_MAP_YAML.is_file(), "slam_study simulation map not found")
    def test_gui_new_tools_and_hold_compare(self) -> None:
        env = dict(os.environ, QT_QPA_PLATFORM="offscreen")
        script = f"""
import sys
from PyQt5.QtWidgets import QApplication
from map_optimizer.main_window import MainWindow
from map_optimizer.map_model import CELL_OCCUPIED, CELL_UNKNOWN, CELL_FREE

app = QApplication(sys.argv)
win = MainWindow('{REAL_SIM_MAP_YAML}')
win.show()
app.processEvents()
win.canvas.fit_to_view()

# Test all 4 tools
for tid in ('brush', 'rect', 'fill', 'measure'):
    win.select_tool(tid)
    assert win.canvas.tool == tid

# Starts in plain view (page 0, no overlay)
assert win.view_mode == win.VIEW_PLAIN
assert win.mode_stack.currentIndex() == 0
assert win.canvas.show_inflation is False and win.canvas.show_pcd is False

# State 2: Inflation view (page 1, inflation ON, PCD OFF)
win.set_view_mode(win.VIEW_INFLATION)
assert win.mode_stack.currentIndex() == 1
assert win.canvas.show_inflation is True and win.canvas.show_pcd is False
win.spn_robot_r.setValue(0.38)
win.spn_inf_r.setValue(0.65)
assert abs(win.canvas.robot_radius - 0.38) < 1e-6

# Press-and-hold original compare button
win._on_compare_btn_pressed()
assert win.canvas.show_original is True
win._on_compare_btn_released()
assert win.canvas.show_original is False

# State 3: 3D PCD view (page 2, PCD ON, inflation OFF)
assert win.pcd_path is not None and win.pcd_path.name == 'map.pcd'
win.set_view_mode(win.VIEW_PCD)
assert win.mode_stack.currentIndex() == 2
assert win.canvas.show_pcd is True and win.canvas.show_inflation is False

win.pcd_panel.set_z_range(0.10, 0.85, emit=True)
assert abs(win.canvas.pcd_z_min - 0.10) < 1e-3
assert abs(win.canvas.pcd_z_max - 0.85) < 1e-3
win.pcd_panel.set_opacity(0.75, emit=True)
assert abs(win.canvas.pcd_opacity - 0.75) < 1e-3
win._on_pcd_preset_obstacles()
win._on_pcd_preset_all()

# Back to State 1: Plain view (page 0, both overlays OFF)
win.set_view_mode(win.VIEW_PLAIN)
assert win.mode_stack.currentIndex() == 0
assert win.canvas.show_pcd is False and win.canvas.show_inflation is False

# Test Shift+Brush straight line via synthetic QMouseEvent
from PyQt5.QtCore import QEvent, QMimeData, QPoint, QPointF, Qt, QUrl
from PyQt5.QtGui import QCloseEvent, QDropEvent, QMouseEvent
win.select_tool('brush')
win.select_color(CELL_OCCUPIED)
win.slider_size.setValue(1)
p0 = win.canvas.pixel_to_widget(40.5, 40.5)
p1 = win.canvas.pixel_to_widget(60.5, 40.5)
win.canvas.mousePressEvent(QMouseEvent(QEvent.MouseButtonPress, p0, Qt.LeftButton, Qt.LeftButton, Qt.ShiftModifier))
assert win.canvas._is_shift_line is True
win.canvas.mouseMoveEvent(QMouseEvent(QEvent.MouseMove, p1, Qt.NoButton, Qt.LeftButton, Qt.ShiftModifier))
win.canvas.mouseReleaseEvent(QMouseEvent(QEvent.MouseButtonRelease, p1, Qt.LeftButton, Qt.NoButton, Qt.ShiftModifier))
assert win.canvas._is_shift_line is False
assert all(win.doc.grid[40, c] == CELL_OCCUPIED for c in range(40, 61))
assert win.doc.dirty is True

# Test unsaved-changes guard blocks closeEvent when user cancels
win._confirm_discard_or_save = lambda action_desc='': False
ev = QCloseEvent()
win.closeEvent(ev)
assert ev.isAccepted() is False

# Test drag-and-drop opening a .pcd onto window
mime = QMimeData()
mime.setUrls([QUrl.fromLocalFile('{REAL_SIM_MAP_PCD}')])
drop_ev = QDropEvent(QPointF(100, 100), Qt.CopyAction, mime, Qt.LeftButton, Qt.NoModifier)
win.dropEvent(drop_ev)
assert drop_ev.isAccepted() is True
assert win.view_mode == win.VIEW_PCD and win.canvas.show_pcd is True

app.processEvents()
print('GUI_FEATURES_OK')
"""
        res = subprocess.run(
            [sys.executable, "-c", script],
            cwd=str(PROJECT_ROOT),
            env=env,
            capture_output=True,
            text=True,
            timeout=15,
        )
        self.assertEqual(res.returncode, 0, f"{res.stdout}\n{res.stderr}")
        self.assertIn("GUI_FEATURES_OK", res.stdout)


if __name__ == "__main__":
    unittest.main(verbosity=2)
