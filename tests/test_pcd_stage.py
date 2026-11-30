"""Automated tests for Stage 1 PCD algorithm optimization, 2.5D & multi-layer rasterization, and 3D preview GUI."""

from __future__ import annotations

import math
import os
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from map_optimizer.map_model import CELL_FREE, CELL_OCCUPIED, load_pcd_xyz, verify_saved_map
from map_optimizer.pcd_model import (
    PcdDocument,
    PcdPipelineConfig,
    SliceLayer,
    auto_level_ground,
    radius_outlier_removal,
    rasterize_pcd_25d,
    rasterize_pcd_multilayer,
    rasterize_pcd_to_map,
    remove_isolated_outliers,
    remove_small_clusters_in_band,
    remove_sparse_ghosts,
    rotate_points_yaw,
    run_pcd_pipeline,
    save_multilayer_maps,
    statistical_outlier_removal,
    voxel_downsample,
    write_pcd_binary,
)


def _make_synthetic_room_pcd() -> np.ndarray:
    """Create a synthetic room with floor (z=0), dense wall (z=0.5), sparse ghost, and isolated noise."""
    pts = []
    xs = np.linspace(-2.0, 2.0, 41)
    ys = np.linspace(-2.0, 2.0, 41)
    gx, gy = np.meshgrid(xs, ys)
    floor = np.column_stack([gx.ravel(), gy.ravel(), np.zeros(gx.size)])
    pts.append(floor)

    # Dense north wall at y = 2.0 (many points per voxel)
    for z in np.linspace(0.25, 0.95, 8):
        for dy in (-0.02, 0.0, 0.02):
            wall = np.column_stack([xs, np.full_like(xs, 2.0 + dy), np.full_like(xs, z)])
            pts.append(wall)

    # Sparse dynamic ghost in center (0, 0), z = 0.6 (only 2 points in its voxel)
    ghost = np.array([[0.0, 0.0, 0.60], [0.01, 0.01, 0.62]], dtype=np.float32)
    pts.append(ghost)

    # Isolated far noise point
    noise = np.array([[10.0, 10.0, 0.5]], dtype=np.float32)
    pts.append(noise)

    return np.vstack(pts).astype(np.float32)


def _make_two_floor_pcd() -> np.ndarray:
    """Create a vertically overlapping 2-floor building (1F at z=0, 2F at z=3.0)."""
    xs = np.linspace(-2.0, 2.0, 33)
    ys = np.linspace(-2.0, 2.0, 33)
    gx, gy = np.meshgrid(xs, ys)
    f1 = np.column_stack([gx.ravel(), gy.ravel(), np.zeros(gx.size)])
    w1 = np.column_stack([xs, np.full_like(xs, 2.0), np.full_like(xs, 0.6)])
    w1b = np.column_stack([xs, np.full_like(xs, 2.0), np.full_like(xs, 0.7)])

    f2 = np.column_stack([gx.ravel(), gy.ravel(), np.full(gx.size, 3.0)])
    w2 = np.column_stack([xs, np.full_like(xs, -2.0), np.full_like(xs, 3.6)])
    w2b = np.column_stack([xs, np.full_like(xs, -2.0), np.full_like(xs, 3.7)])
    return np.vstack([f1, w1, w1b, f2, w2, w2b]).astype(np.float32)


class TestPcdAlgorithms(unittest.TestCase):
    def test_binary_pcd_roundtrip_and_algorithms(self) -> None:
        pts = _make_synthetic_room_pcd()
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "room.pcd"
            write_pcd_binary(p, pts)
            loaded = load_pcd_xyz(p)
            np.testing.assert_allclose(loaded, pts, atol=1e-5)

            # Outlier removal drops isolated noise at (10, 10)
            cleaned = remove_isolated_outliers(loaded, cell_size=0.25, min_neighbors=3)
            self.assertLess(float(cleaned[:, 0].max()), 5.0)

            # Sparse ghost removal drops 2-point ghost while keeping dense wall & floor
            deghosted = remove_sparse_ghosts(cleaned, z_min=0.15, z_max=1.2, voxel_size=0.15, min_points_per_voxel=5)
            self.assertLess(len(deghosted), len(cleaned))
            self.assertGreater(int(np.count_nonzero(deghosted[:, 2] > 0.2)), 100)

            # Voxel downsample & yaw rotate
            ds = voxel_downsample(deghosted, voxel_size=0.20)
            self.assertLess(len(ds), len(deghosted))
            rot = rotate_points_yaw(ds, 45.0)
            self.assertEqual(rot.shape, ds.shape)

            # Backup on save
            pdoc = PcdDocument(deghosted, source_path=p)
            saved, bak = pdoc.save(p, create_backup=True)
            self.assertEqual(saved, p.resolve())
            self.assertIsNotNone(bak)
            self.assertTrue(bak.is_file())

    def test_ransac_ground_leveling(self) -> None:
        xs = np.linspace(-3.0, 3.0, 31)
        ys = np.linspace(-3.0, 3.0, 31)
        gx, gy = np.meshgrid(xs, ys)
        # Tilt floor by ~8 degrees around Y axis + shift Z by +0.5
        ang = math.radians(8.0)
        z_tilted = np.sin(ang) * gx + 0.5
        pts = np.column_stack([gx.ravel(), gy.ravel(), z_tilted.ravel()]).astype(np.float32)

        leveled, tilt_deg = auto_level_ground(pts)
        self.assertGreater(tilt_deg, 5.0)
        # After leveling, floor Z should be near 0 with tiny spread
        self.assertLess(float(np.std(leveled[:, 2])), 0.02)
        self.assertLess(abs(float(np.median(leveled[:, 2]))), 0.02)

    def test_25d_ramp_and_multilayer_export(self) -> None:
        # 2.5D gentle ramp (z rises 0.02m per 0.10m cell) + vertical wall at y=2.0
        xs = np.linspace(-2.0, 2.0, 41)
        ys = np.linspace(-2.0, 2.0, 41)
        gx, gy = np.meshgrid(xs, ys)
        ramp_z = 0.20 * (gx + 2.0)  # gentle slope: 0.02m per 0.10m cell < 0.12m step limit
        ramp = np.column_stack([gx.ravel(), gy.ravel(), ramp_z.ravel()])
        wall = np.column_stack([xs, np.full_like(xs, 2.0), 0.20 * (xs + 2.0) + 0.5])
        wall2 = np.column_stack([xs, np.full_like(xs, 2.0), 0.20 * (xs + 2.0) + 0.6])
        pts_25d = np.vstack([ramp, wall, wall2]).astype(np.float32)

        doc_25d, elev = rasterize_pcd_25d(pts_25d, resolution=0.10, max_step_height=0.12, clearance_height=1.2)
        self.assertEqual(elev.shape, doc_25d.grid.shape)
        self.assertGreater(int(np.count_nonzero(doc_25d.grid == CELL_FREE)), 800)
        self.assertGreater(int(np.count_nonzero(doc_25d.grid == CELL_OCCUPIED)), 20)

        # Multi-layer overlapping floors
        pts_ml = _make_two_floor_pcd()
        layers = [SliceLayer("L1", 0.2, 1.4), SliceLayer("L2", 3.2, 4.4)]
        layer_docs = rasterize_pcd_multilayer(pts_ml, layers, resolution=0.10, min_points_per_cell=2)
        self.assertEqual(len(layer_docs), 2)
        with tempfile.TemporaryDirectory() as tmp:
            idx_yaml, saved_yamls = save_multilayer_maps(tmp, "bldg", layer_docs, create_backup=True)
            self.assertTrue(idx_yaml.is_file())
            self.assertEqual(len(saved_yamls), 2)
            for (_, d), yp in zip(layer_docs, saved_yamls):
                verify_saved_map(yp, expected_grid=d.grid)


class TestPcdStageGUI(unittest.TestCase):
    def test_pcl_non_destructive_pipeline(self) -> None:
        pts = _make_synthetic_room_pcd()
        # 1. Aggressive voxel + SOR + cluster ghost removal
        cfg_heavy = PcdPipelineConfig(
            voxel_enabled=True,
            voxel_size=0.25,
            outlier_mode="sor",
            sor_nb_k=10,
            sor_std_ratio=2.0,
            cluster_ghost_enabled=True,
            cluster_min_pts=20,
            cluster_z_min=0.15,
            cluster_z_max=1.2,
        )
        out_heavy, steps_h = run_pcd_pipeline(pts, cfg_heavy)
        self.assertGreater(len(steps_h), 0)
        self.assertLess(len(out_heavy), len(pts))

        # 2. Re-running with lighter ROR from raw points recovers full detail (non-destructive!)
        cfg_light = PcdPipelineConfig(
            voxel_enabled=False,
            outlier_mode="ror",
            ror_radius=0.25,
            ror_min_pts=3,
            cluster_ghost_enabled=True,
            cluster_min_pts=20,
            cluster_z_min=0.15,
            cluster_z_max=1.2,
        )
        out_light, _ = run_pcd_pipeline(pts, cfg_light)
        self.assertGreater(len(out_light), len(out_heavy))
        # Isolated noise at (10, 10) removed by ROR
        self.assertLess(float(out_light[:, 0].max()), 5.0)

        # Direct SOR / ROR / Cluster sanity
        self.assertLess(len(statistical_outlier_removal(pts, 10, 1.5)), len(pts))
        self.assertLess(len(radius_outlier_removal(pts, 0.25, 3)), len(pts))
        self.assertLess(len(remove_small_clusters_in_band(pts, 0.15, 1.2, 0.20, 20)), len(pts))

    def test_3d_viewer_and_top_right_stacked_previews(self) -> None:
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PyQt5.QtWidgets import QApplication
        from map_optimizer.main_window import MainWindow
        from map_optimizer.pcd_stage_panel import PcdStagePanel

        app = QApplication.instance() or QApplication([])
        with tempfile.TemporaryDirectory() as tmp:
            pcd_path = Path(tmp) / "building.pcd"
            write_pcd_binary(pcd_path, _make_two_floor_pcd())

            win = MainWindow(initial_path=pcd_path)
            self.assertEqual(win.current_stage, MainWindow.STAGE_PCD)
            self.assertIs(win.canvas_stack.currentWidget(), win.pcd_canvas_3d)

            # 2D mode -> 1 preview card in top-right
            self.assertEqual(len(win.pcd_canvas_3d._preview_cards), 1)

            # 2.5D mode -> 1 elevation preview card
            win.pcd_stage_panel.set_mode(PcdStagePanel.MODE_25D)
            win._update_pcd_live_preview()
            self.assertEqual(len(win.pcd_canvas_3d._preview_cards), 1)

            # Apply non-destructive PCL pipeline via GUI button handler
            win.pcd_stage_panel.set_outlier_mode("ror")
            win._on_apply_pcd_pipeline()
            self.assertEqual(len(win.pcd_doc.original_points), len(_make_two_floor_pcd()))

            # Multi-layer mode -> changing layer count to 3 creates 3 vertically stacked preview cards
            win.pcd_stage_panel.set_mode(PcdStagePanel.MODE_MULTI)
            win.pcd_stage_panel.spn_layer_count.setValue(3)
            win._update_pcd_live_preview()
            self.assertEqual(len(win.pcd_canvas_3d._preview_cards), 3)

            # Switch back to 2 layers & export multi-layer maps -> Stage 2
            win.pcd_stage_panel.spn_layer_count.setValue(2)
            win._update_pcd_live_preview()
            self.assertEqual(len(win.pcd_canvas_3d._preview_cards), 2)
            win.pcd_doc.dirty = False

            ok = win.request_rasterize_to_grid(require_confirm=False)
            self.assertTrue(ok)
            self.assertEqual(win.current_stage, MainWindow.STAGE_GRID)
            self.assertIs(win.canvas_stack.currentWidget(), win.canvas)
            self.assertTrue((Path(tmp) / "building_layers.yaml").is_file())
            self.assertTrue((Path(tmp) / "building_L1.yaml").is_file())
            self.assertTrue((Path(tmp) / "building_L2.yaml").is_file())
            win.close()


if __name__ == "__main__":
    unittest.main()
