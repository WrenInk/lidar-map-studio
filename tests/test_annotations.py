"""Automated tests for Grid Annotation model, Nav2 mask I/O, and drawer stage transitions."""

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

from map_optimizer.annotation_model import (
    AnnotationDocument,
    decode_keepout_pgm,
    decode_speed_pgm,
    encode_keepout_pgm,
    encode_speed_pgm,
    paint_mask_brush,
    paint_mask_rect,
    pixel_drag_to_world_yaw,
    pixel_float_to_world,
    screen_up_yaw,
    world_to_pixel_float,
)
from map_optimizer.map_model import CELL_FREE, CELL_OCCUPIED, MapDocument, MapMetadata


class TestAnnotationModel(unittest.TestCase):
    def _make_doc(self, origin=(0.0, 0.0, 0.0)) -> MapDocument:
        grid = np.full((40, 50), CELL_FREE, dtype=np.int8)
        grid[0, :] = CELL_OCCUPIED
        meta = MapMetadata(image="test.pgm", resolution=0.05, origin=list(origin))
        return MapDocument(grid=grid, metadata=meta)

    def test_screen_up_yaw_and_drag_yaw(self) -> None:
        doc = self._make_doc(origin=(0.0, 0.0, 0.0))
        self.assertAlmostEqual(screen_up_yaw(doc), math.pi / 2.0, places=5)
        # Drag straight up (r1 < r0) -> +pi/2
        self.assertAlmostEqual(pixel_drag_to_world_yaw(doc, 10, 20, 10, 10), math.pi / 2.0, places=5)
        # Drag right (c1 > c0) -> 0
        self.assertAlmostEqual(pixel_drag_to_world_yaw(doc, 10, 20, 25, 20), 0.0, places=5)
        # Zero drag -> defaults to screen up (+pi/2)
        self.assertAlmostEqual(pixel_drag_to_world_yaw(doc, 10, 20, 10, 20), math.pi / 2.0, places=5)

        # Subpixel continuous world <-> pixel roundtrip
        wx, wy = pixel_float_to_world(doc, 12.37, 18.82)
        cf, rf = world_to_pixel_float(doc, wx, wy)
        self.assertAlmostEqual(cf, 12.37, places=5)
        self.assertAlmostEqual(rf, 18.82, places=5)

    def test_keepout_and_speed_pgm_roundtrip(self) -> None:
        km = np.zeros((20, 20), dtype=np.uint8)
        paint_mask_rect(km, 3, 4, 8, 9, 1)
        gray_k = encode_keepout_pgm(km)
        self.assertEqual(set(np.unique(gray_k).tolist()), {0, 254})
        np.testing.assert_array_equal(decode_keepout_pgm(gray_k), km)

        sm = np.zeros((20, 20), dtype=np.uint8)
        paint_mask_rect(sm, 2, 2, 6, 6, 50)
        paint_mask_brush(sm, 12, 12, 3, 30)
        gray_s = encode_speed_pgm(sm)
        decoded_s = decode_speed_pgm(gray_s)
        np.testing.assert_array_equal(decoded_s, sm)

    def test_save_backup_and_auto_reload(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base_yaml = Path(tmp) / "map.yaml"
            doc = self._make_doc(origin=(-1.0, -2.0, 0.0))
            doc.save(base_yaml, create_backup=False)

            ann = AnnotationDocument(doc.height, doc.width)
            ann.add_goal(1.25, -0.5, screen_up_yaw(doc), name="station_A")
            before = ann.snapshot()
            paint_mask_rect(ann.keepout_mask, 5, 5, 10, 10, 1)
            paint_mask_rect(ann.speed_mask, 15, 15, 20, 20, 40)
            self.assertTrue(ann.commit_snapshot(before))

            # Undo & redo verification
            self.assertTrue(ann.undo())
            self.assertFalse(ann.has_keepout())
            self.assertTrue(ann.redo())
            self.assertTrue(ann.has_keepout())

            saved, backups = ann.save(base_yaml, doc.metadata, create_backup=True)
            self.assertEqual(len(saved), 5)  # goals.yaml + keepout(yaml+pgm) + speed(yaml+pgm)
            self.assertEqual(len(backups), 0)
            self.assertFalse(ann.dirty)

            # Second save should create .bak backups
            ann.add_goal(2.0, 1.0, 0.0, name="station_B")
            saved2, backups2 = ann.save(base_yaml, doc.metadata, create_backup=True)
            self.assertEqual(len(saved2), 5)
            self.assertEqual(len(backups2), 5)

            # Reload from disk
            reloaded = AnnotationDocument.load_for_map(doc)
            self.assertEqual(len(reloaded.goals), 2)
            self.assertEqual(reloaded.goals[0].name, "station_A")
            self.assertAlmostEqual(reloaded.goals[0].yaw, math.pi / 2.0, places=3)
            np.testing.assert_array_equal(reloaded.keepout_mask, ann.keepout_mask)
            np.testing.assert_array_equal(reloaded.speed_mask, ann.speed_mask)


class TestDrawerStageGUI(unittest.TestCase):
    def test_stage_switch_and_non_destructive_annotation(self) -> None:
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PyQt5.QtWidgets import QApplication
        from map_optimizer.main_window import MainWindow

        app = QApplication.instance() or QApplication([])
        with tempfile.TemporaryDirectory() as tmp:
            base_yaml = Path(tmp) / "gui_map.yaml"
            grid = np.full((32, 32), CELL_FREE, dtype=np.int8)
            doc = MapDocument(grid=grid, metadata=MapMetadata(resolution=0.05, origin=[0.0, 0.0, 0.0]))
            doc.save(base_yaml, create_backup=False)

            win = MainWindow(initial_path=base_yaml)
            self.assertEqual(win.current_stage, MainWindow.STAGE_GRID)
            self.assertEqual(win.stage_drawer.currentIndex(), MainWindow.STAGE_GRID)
            grid_before = win.doc.grid.copy()

            # Enable inflation in grid edit, then switch to annotation -> should isolate layers
            win.set_view_mode(MainWindow.VIEW_INFLATION)
            self.assertTrue(win.canvas.show_inflation)

            win.switch_stage(MainWindow.STAGE_ANNOTATE, animate=False)
            self.assertEqual(win.current_stage, MainWindow.STAGE_ANNOTATE)
            self.assertEqual(win.stage_drawer.currentIndex(), MainWindow.STAGE_ANNOTATE)
            self.assertEqual(win.canvas.stage, "annotate")
            self.assertFalse(win.canvas.ann_show_inflation)

            # Add goal & keepout without touching underlying occupancy grid
            assert win.annotation_doc is not None
            win.annotation_doc.add_goal(0.5, 0.5, screen_up_yaw(win.doc))
            win._sync_annotation_panel()
            win.annotation_panel.goal_list.setCurrentRow(0)
            self.assertFalse(win.annotation_panel.goal_editor_box.isHidden())

            # Edit goal X/Y/Yaw via spinboxes
            win.annotation_panel.spn_goal_x.setValue(0.75)
            win.annotation_panel.spn_goal_yaw.setValue(-45.0)
            self.assertAlmostEqual(win.annotation_doc.goals[0].x, 0.75, places=3)
            self.assertAlmostEqual(math.degrees(win.annotation_doc.goals[0].yaw), -45.0, places=1)

            # Eraser should erase both keepout and Goal points
            paint_mask_rect(win.annotation_doc.keepout_mask, 4, 4, 8, 8, 1)
            win.canvas.set_annotation_tool("eraser")
            win.canvas._apply_ann_rect(0, 0, 31, 31)
            self.assertEqual(len(win.annotation_doc.goals), 0)
            self.assertFalse(win.annotation_doc.has_keepout())

            # Add one back and save cleanly
            win.annotation_doc.add_goal(0.6, 0.6, screen_up_yaw(win.doc))
            win.canvas.refresh_pixmaps()
            np.testing.assert_array_equal(win.doc.grid, grid_before)
            self.assertFalse(win.doc.dirty)

            # Save annotations and switch back to grid edit (inflation mode preserved!)
            saved, _ = win.annotation_doc.save(base_yaml, win.doc.metadata, create_backup=True)
            self.assertGreater(len(saved), 0)
            self.assertFalse(win.annotation_doc.dirty)

            win.switch_stage(MainWindow.STAGE_GRID, animate=False)
            self.assertEqual(win.current_stage, MainWindow.STAGE_GRID)
            self.assertEqual(win.canvas.stage, "grid_edit")
            self.assertEqual(win.view_mode, MainWindow.VIEW_INFLATION)
            win.close()


if __name__ == "__main__":
    unittest.main()
