"""Automated tests for the 2D occupancy grid pixel editor."""

from __future__ import annotations

import hashlib
import math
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
    crop_and_pad_grid,
    decode_grayscale_to_trinary,
    encode_trinary_to_grayscale,
    flood_fill,
    load_pcd_xyz,
    paint_brush,
    paint_polygon,
    paint_rect,
    paint_stroke,
    project_pcd_to_grid,
    remove_isolated_grid_noise,
    restore_brush,
    restore_stroke,
    solidify_hollow_obstacles,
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

    def test_polygon_fill_lossless_and_edge_cases(self) -> None:
        g = np.full((40, 40), CELL_FREE, dtype=np.int8)
        # Fewer than 3 vertices is a no-op
        self.assertEqual(paint_polygon(g, [(5, 5), (15, 5)], CELL_OCCUPIED), 0)
        self.assertEqual(int(np.count_nonzero(g == CELL_OCCUPIED)), 0)

        # Fill a triangle with zero anti-aliasing
        verts = [(10, 10), (30, 10), (20, 30)]
        cnt = paint_polygon(g, verts, CELL_OCCUPIED)
        self.assertGreater(cnt, 150)
        self.assertEqual(g[15, 20], CELL_OCCUPIED)  # interior
        self.assertEqual(g[5, 5], CELL_FREE)        # exterior
        self.assertTrue(set(np.unique(g).tolist()).issubset({-1, 0, 100}))

        # Out-of-bounds polygon clips cleanly without raising
        cnt_oob = paint_polygon(g, [(-5, -5), (5, -5), (5, 5), (-5, 5)], CELL_UNKNOWN)
        self.assertEqual(cnt_oob, 36)  # 0..5 x 0..5
        self.assertEqual(g[0, 0], CELL_UNKNOWN)
        self.assertTrue(set(np.unique(g).tolist()).issubset({-1, 0, 100}))

    def test_restore_brush_and_restore_stroke(self) -> None:
        orig = np.full((30, 30), CELL_UNKNOWN, dtype=np.int8)
        orig[5:25, 5:25] = CELL_FREE
        orig[10:20, 10:20] = CELL_OCCUPIED
        doc = MapDocument(orig, MapMetadata(resolution=0.05, origin=[0.0, 0.0, 0.0]))

        # Overwrite entire map with CELL_FREE
        before = doc.grid.copy()
        doc.grid[:, :] = CELL_FREE
        self.assertTrue(doc.commit_change(before))

        # Restore a local 3x3 patch around (12, 12) and a stroke along row 15
        b2 = doc.grid.copy()
        n1 = restore_brush(doc.grid, doc.original_grid, col=12, row=12, size=3, shape="square")
        self.assertEqual(n1, 9)
        self.assertTrue(np.all(doc.grid[11:14, 11:14] == CELL_OCCUPIED))
        # Un-restored region remains CELL_FREE
        self.assertEqual(doc.grid[18, 18], CELL_FREE)

        n2 = restore_stroke(doc.grid, doc.original_grid, 2, 15, 27, 15, size=1, shape="square")
        self.assertGreater(n2, 0)
        np.testing.assert_array_equal(doc.grid[15, 2:28], orig[15, 2:28])
        self.assertTrue(doc.commit_change(b2))
        self.assertTrue(set(np.unique(doc.grid).tolist()).issubset({-1, 0, 100}))

        # Undo restores the all-free state; redo re-applies the local restore
        self.assertTrue(doc.undo())
        self.assertTrue(np.all(doc.grid == CELL_FREE))
        self.assertTrue(doc.redo())
        np.testing.assert_array_equal(doc.grid[15, 2:28], orig[15, 2:28])

    def test_remove_isolated_grid_noise_and_solidify_hollow_obstacles(self) -> None:
        g = np.full((40, 40), CELL_FREE, dtype=np.int8)
        # 1px isolated speckle
        g[3, 3] = CELL_OCCUPIED
        # 4px diagonal 8-connected speckle (area == 4 <= max_area_px)
        for k in range(4):
            g[5 + k, 10 + k] = CELL_OCCUPIED
        # 3x3 real obstacle (area == 9 > max_area_px)
        g[2:5, 25:28] = CELL_OCCUPIED

        removed = remove_isolated_grid_noise(g, max_area_px=4, replacement=CELL_FREE)
        self.assertEqual(removed, 5)
        self.assertEqual(g[3, 3], CELL_FREE)
        self.assertTrue(all(g[5 + k, 10 + k] == CELL_FREE for k in range(4)))
        self.assertTrue(np.all(g[2:5, 25:28] == CELL_OCCUPIED))

        # Hollow obstacle 1: 7x7 ring enclosing 5x5 CELL_UNKNOWN cavity
        g[15:22, 5:12] = CELL_OCCUPIED
        g[16:21, 6:11] = CELL_UNKNOWN
        # Hollow obstacle 2: 5x5 ring enclosing 3x3 CELL_FREE cavity
        g[15:20, 20:25] = CELL_OCCUPIED
        g[16:19, 21:24] = CELL_FREE
        # Open C-shaped wall (1px gap -> NOT completely enclosed)
        g[28:35, 10:17] = CELL_OCCUPIED
        g[29:34, 11:16] = CELL_UNKNOWN
        g[31, 16] = CELL_FREE  # 1px opening

        filled = solidify_hollow_obstacles(g)
        self.assertEqual(filled, 25 + 9)
        self.assertTrue(np.all(g[15:22, 5:12] == CELL_OCCUPIED))
        self.assertTrue(np.all(g[15:20, 20:25] == CELL_OCCUPIED))
        # Open C-shaped cavity must NOT be filled
        self.assertEqual(g[31, 13], CELL_UNKNOWN)
        self.assertTrue(set(np.unique(g).tolist()).issubset({-1, 0, 100}))

    def test_crop_and_pad_grid_preserves_world_origin_with_yaw(self) -> None:
        # All-unknown grid should be a no-op
        empty_doc = MapDocument(
            np.full((20, 20), CELL_UNKNOWN, dtype=np.int8),
            MapMetadata(resolution=0.05, origin=[1.0, 2.0, 0.5]),
        )
        self.assertFalse(crop_and_pad_grid(empty_doc, pad_px=5))

        for yaw in (0.0, 0.73, -1.25, math.pi / 2.0, math.pi):
            g = np.full((60, 80), CELL_UNKNOWN, dtype=np.int8)
            # Known content occupies rows [18..37] (h=20), cols [25..54] (w=30)
            g[18:38, 25:55] = CELL_FREE
            g[20:25, 30:35] = CELL_OCCUPIED
            g[35, 50] = CELL_OCCUPIED

            init_origin = [-3.4, 2.75, yaw]
            doc = MapDocument(g, MapMetadata(resolution=0.05, origin=init_origin))

            landmarks = [(25, 18), (54, 37), (32, 22), (50, 35)]
            before_world = [doc.pixel_to_world(c, r) for c, r in landmarks]

            pad = 10
            changed = crop_and_pad_grid(doc, pad_px=pad)
            self.assertTrue(changed)
            self.assertEqual(doc.shape, (20 + 2 * pad, 30 + 2 * pad))
            self.assertEqual(doc.original_grid.shape, doc.grid.shape)
            self.assertAlmostEqual(doc.metadata.origin[2], yaw, places=12)

            # Outer pad border is strictly CELL_UNKNOWN
            self.assertTrue(np.all(doc.grid[:pad, :] == CELL_UNKNOWN))
            self.assertTrue(np.all(doc.grid[-pad:, :] == CELL_UNKNOWN))
            self.assertTrue(np.all(doc.grid[:, :pad] == CELL_UNKNOWN))
            self.assertTrue(np.all(doc.grid[:, -pad:] == CELL_UNKNOWN))

            # Every retained pixel maps to the EXACT same world (x, y) coordinates
            for (c, r), (wx0, wy0) in zip(landmarks, before_world):
                wx1, wy1 = doc.pixel_to_world(c - 25 + pad, r - 18 + pad)
                self.assertAlmostEqual(wx1, wx0, places=10)
                self.assertAlmostEqual(wy1, wy0, places=10)

            # Calling again with same pad_px is a no-op
            self.assertFalse(crop_and_pad_grid(doc, pad_px=pad))

            # Lossless ROS 2 / Nav2 save & verify roundtrip
            with tempfile.TemporaryDirectory() as tmp:
                yp = Path(tmp) / "cropped.yaml"
                doc.save(yp, create_backup=False)
                verify_saved_map(yp, expected_grid=doc.grid)

            # Undo restores exact shape, grid, original_grid, and origin
            self.assertTrue(doc.undo())
            self.assertEqual(doc.shape, (60, 80))
            self.assertEqual(doc.original_grid.shape, (60, 80))
            np.testing.assert_allclose(doc.metadata.origin, init_origin, atol=1e-12)
            np.testing.assert_array_equal(doc.grid, g)

            # Redo re-applies cropped shape and origin
            self.assertTrue(doc.redo())
            self.assertEqual(doc.shape, (20 + 2 * pad, 30 + 2 * pad))
            for (c, r), (wx0, wy0) in zip(landmarks, before_world):
                wx1, wy1 = doc.pixel_to_world(c - 25 + pad, r - 18 + pad)
                self.assertAlmostEqual(wx1, wx0, places=10)
                self.assertAlmostEqual(wy1, wy0, places=10)


class TestRealSimulationMapAndROS2(unittest.TestCase):
    @unittest.skipUnless(REAL_SIM_MAP_YAML.is_file(), "slam_study simulation map not found")
    def test_edit_real_map_and_load_in_nav_stack_and_nav2(self) -> None:
        doc = MapDocument.load(REAL_SIM_MAP_YAML)
        self.assertGreater(doc.height, 20)
        self.assertGreater(doc.width, 20)

        before = doc.grid.copy()
        mid_r, mid_c = doc.height // 2, doc.width // 2
        paint_rect(doc.grid, mid_c - 3, mid_r - 3, mid_c + 3, mid_r + 3, CELL_OCCUPIED)
        flood_fill(doc.grid, doc.width - 2, doc.height - 2, CELL_FREE)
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
        self.assertGreater(len(pts), 10000)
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
        self.assertGreater(int(np.count_nonzero(mask_all)), 1000)
        # Filtering out flat ground leaves fewer projected cells than full height
        self.assertGreater(int(np.count_nonzero(mask_obs)), 100)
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

# Test all 6 tools
for tid in ('brush', 'rect', 'polygon', 'fill', 'restore', 'measure'):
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
from PyQt5.QtGui import QCloseEvent, QDropEvent, QKeyEvent, QMouseEvent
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

# Test interactive Restore-Original brush restores those pixels
win.select_tool('restore')
win.slider_size.setValue(3)
win.canvas.mousePressEvent(QMouseEvent(QEvent.MouseButtonPress, p0, Qt.LeftButton, Qt.LeftButton, Qt.NoModifier))
win.canvas.mouseMoveEvent(QMouseEvent(QEvent.MouseMove, p1, Qt.NoButton, Qt.LeftButton, Qt.NoModifier))
win.canvas.mouseReleaseEvent(QMouseEvent(QEvent.MouseButtonRelease, p1, Qt.LeftButton, Qt.NoButton, Qt.NoModifier))
assert all(win.doc.grid[40, c] == win.doc.original_grid[40, c] for c in range(40, 61))

# Test interactive Polygon tool (click vertices + Enter to fill, Esc to cancel)
win.select_tool('polygon')
win.select_color(CELL_OCCUPIED)
for vc, vr in ((10, 10), (22, 10), (16, 22)):
    vp = win.canvas.pixel_to_widget(vc + 0.5, vr + 0.5)
    win.canvas.mousePressEvent(QMouseEvent(QEvent.MouseButtonPress, vp, Qt.LeftButton, Qt.LeftButton, Qt.NoModifier))
assert len(win.canvas._poly_vertices) == 3
win.canvas.keyPressEvent(QKeyEvent(QEvent.KeyPress, Qt.Key_Return, Qt.NoModifier))
assert len(win.canvas._poly_vertices) == 0
assert win.doc.grid[14, 16] == CELL_OCCUPIED

# Test Esc cancels polygon
vp = win.canvas.pixel_to_widget(12.5, 12.5)
win.canvas.mousePressEvent(QMouseEvent(QEvent.MouseButtonPress, vp, Qt.LeftButton, Qt.LeftButton, Qt.NoModifier))
assert len(win.canvas._poly_vertices) == 1
win.canvas.keyPressEvent(QKeyEvent(QEvent.KeyPress, Qt.Key_Escape, Qt.NoModifier))
assert len(win.canvas._poly_vertices) == 0

# Test semi-auto cleanup & crop-and-pad UI actions + undo
win.on_remove_isolated_noise()
win.on_solidify_hollow_obstacles()
win.on_crop_and_pad(pad_px=8)
win.on_undo()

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
