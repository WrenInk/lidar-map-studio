"""Grid annotation data model (Goal points with yaw, Keepout mask, Speed limit mask) and Nav2 I/O."""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
import shutil
from typing import Dict, List, Optional, Tuple

import numpy as np
from PIL import Image
import yaml

from .map_model import (
    DEFAULT_FREE_THRESH,
    DEFAULT_OCCUPIED_THRESH,
    MapDocument,
    MapMetadata,
    bresenham_line,
    brush_offsets,
    write_pgm_p5,
)


def normalize_angle(angle: float) -> float:
    """Wrap angle in radians into (-pi, pi]."""
    a = (float(angle) + math.pi) % (2.0 * math.pi) - math.pi
    return math.pi if a <= -math.pi else a


def screen_up_yaw(doc: MapDocument) -> float:
    """Return world yaw (radians) pointing straight up on the 2D map canvas."""
    return normalize_angle(float(doc.metadata.origin[2]) + math.pi * 0.5)


def world_to_pixel_float(doc: MapDocument, wx: float, wy: float) -> Tuple[float, float]:
    """Inverse of pixel_float_to_world; returns floating (col, row) where pixel center is +0.5."""
    res = float(doc.metadata.resolution)
    ox, oy, yaw = float(doc.metadata.origin[0]), float(doc.metadata.origin[1]), float(doc.metadata.origin[2])
    dx = float(wx) - ox
    dy = float(wy) - oy
    if abs(yaw) > 1e-9:
        c, s = math.cos(-yaw), math.sin(-yaw)
        lx = c * dx - s * dy
        ly = s * dx + c * dy
    else:
        lx, ly = dx, dy
    col_f = lx / res
    row_f = float(doc.height) - (ly / res)
    return col_f, row_f


def pixel_float_to_world(doc: MapDocument, col_f: float, row_f: float) -> Tuple[float, float]:
    """Continuous subpixel conversion from floating image (col_f, row_f) to ROS world (wx, wy)."""
    res = float(doc.metadata.resolution)
    ox, oy, yaw = float(doc.metadata.origin[0]), float(doc.metadata.origin[1]), float(doc.metadata.origin[2])
    lx = float(col_f) * res
    ly = (float(doc.height) - float(row_f)) * res
    if abs(yaw) > 1e-9:
        c, s = math.cos(yaw), math.sin(yaw)
        return ox + c * lx - s * ly, oy + s * lx + c * ly
    return ox + lx, oy + ly


def pixel_drag_to_world_yaw(
    doc: MapDocument,
    c0: float,
    r0: float,
    c1: float,
    r1: float,
) -> float:
    """Compute world yaw from a pixel-space drag vector (c0, r0) -> (c1, r1)."""
    dc = float(c1) - float(c0)
    dr = float(r1) - float(r0)
    if math.hypot(dc, dr) < 1e-6:
        return screen_up_yaw(doc)
    # Image +col -> +lx, image +row -> -ly
    local_yaw = math.atan2(-dr, dc)
    return normalize_angle(float(doc.metadata.origin[2]) + local_yaw)


def world_yaw_to_screen_dir(doc: MapDocument, yaw: float) -> Tuple[float, float]:
    """Return unit screen direction (dx, dy) in widget coordinates (y down) for a world yaw."""
    local_yaw = float(yaw) - float(doc.metadata.origin[2])
    return math.cos(local_yaw), -math.sin(local_yaw)


# ------------------------------------------------------------------
# Mask Painting Primitives (Zero Anti-Aliasing)
# ------------------------------------------------------------------
def paint_mask_brush(
    mask: np.ndarray,
    col: int,
    row: int,
    size: int,
    value: int,
    shape: str = "square",
) -> None:
    h, w = mask.shape
    dy, dx = brush_offsets(size, shape)
    rs = int(row) + dy
    cs = int(col) + dx
    valid = (rs >= 0) & (rs < h) & (cs >= 0) & (cs < w)
    mask[rs[valid], cs[valid]] = np.uint8(value)


def paint_mask_stroke(
    mask: np.ndarray,
    c0: int,
    r0: int,
    c1: int,
    r1: int,
    size: int,
    value: int,
    shape: str = "square",
) -> None:
    for c, r in bresenham_line(c0, r0, c1, r1):
        paint_mask_brush(mask, c, r, size, value, shape=shape)


def paint_mask_rect(
    mask: np.ndarray,
    c0: int,
    r0: int,
    c1: int,
    r1: int,
    value: int,
) -> int:
    h, w = mask.shape
    x0, x1 = sorted((int(c0), int(c1)))
    y0, y1 = sorted((int(r0), int(r1)))
    if x1 < 0 or y1 < 0 or x0 >= w or y0 >= h:
        return 0
    x0 = max(0, x0)
    x1 = min(w - 1, x1)
    y0 = max(0, y0)
    y1 = min(h - 1, y1)
    mask[y0 : y1 + 1, x0 : x1 + 1] = np.uint8(value)
    return int((y1 - y0 + 1) * (x1 - x0 + 1))


@dataclass
class GoalPoint:
    """A 2D navigation goal waypoint in map frame with orientation yaw (radians)."""

    name: str
    x: float
    y: float
    yaw: float

    def copy(self) -> "GoalPoint":
        return GoalPoint(name=str(self.name), x=float(self.x), y=float(self.y), yaw=float(self.yaw))

    def to_dict(self) -> Dict:
        return {
            "name": str(self.name),
            "x": round(float(self.x), 4),
            "y": round(float(self.y), 4),
            "yaw": round(float(normalize_angle(self.yaw)), 4),
            "yaw_deg": round(math.degrees(normalize_angle(self.yaw)), 1),
        }


def _backup_if_exists(path: Path) -> Optional[Path]:
    if not path.exists():
        return None
    bak = path.with_name(path.name + ".bak")
    if not bak.exists():
        shutil.copy2(path, bak)
    return bak


def encode_keepout_pgm(keepout_mask: np.ndarray) -> np.ndarray:
    """Encode boolean/uint8 keepout mask (1=keepout, 0=free) to Nav2 P5 grayscale (0=keepout, 254=free)."""
    out = np.full(keepout_mask.shape, 254, dtype=np.uint8)
    out[keepout_mask > 0] = 0
    return out


def decode_keepout_pgm(gray: np.ndarray) -> np.ndarray:
    """Decode Nav2 keepout PGM grayscale back to uint8 mask (1=keepout, 0=free)."""
    arr = np.asarray(gray, dtype=np.uint8)
    return (arr < 128).astype(np.uint8)


def encode_speed_pgm(speed_mask: np.ndarray) -> np.ndarray:
    """Encode speed limit percentage mask (0=unlimited, 1..99=max speed %) to Nav2 scale PGM.

    Compatible with Nav2 SpeedFilter (mode: scale, base: 100.0, multiplier: -1.0):
      gray = 255 -> cost 0 -> unlimited (100%)
      gray = round(255 * pct / 100) -> cost = 100 - pct -> speed limit = pct%
    """
    arr = np.asarray(speed_mask, dtype=np.uint8)
    out = np.full(arr.shape, 255, dtype=np.uint8)
    limited = arr > 0
    if np.any(limited):
        pct = np.clip(arr[limited].astype(np.float32), 1.0, 99.0)
        out[limited] = np.clip(np.rint(pct * 255.0 / 100.0), 1, 254).astype(np.uint8)
    return out


def decode_speed_pgm(gray: np.ndarray) -> np.ndarray:
    """Decode Nav2 speed filter PGM back to uint8 percentage mask (0=unlimited, 1..99=speed %)."""
    arr = np.asarray(gray, dtype=np.uint8)
    out = np.zeros(arr.shape, dtype=np.uint8)
    limited = arr < 255
    if np.any(limited):
        pct = np.rint(arr[limited].astype(np.float32) * 100.0 / 255.0)
        out[limited] = np.clip(pct, 1, 99).astype(np.uint8)
    return out


class AnnotationDocument:
    """Non-destructive annotation layers (Goals, Keepout, Speed) attached to a 2D map."""

    MAX_HISTORY = 80

    def __init__(self, height: int, width: int) -> None:
        self.height: int = int(height)
        self.width: int = int(width)
        self.goals: List[GoalPoint] = []
        self.keepout_mask: np.ndarray = np.zeros((self.height, self.width), dtype=np.uint8)
        self.speed_mask: np.ndarray = np.zeros((self.height, self.width), dtype=np.uint8)
        self._undo_stack: List[Tuple[List[GoalPoint], np.ndarray, np.ndarray]] = []
        self._redo_stack: List[Tuple[List[GoalPoint], np.ndarray, np.ndarray]] = []
        self.dirty: bool = False

    def ensure_shape(self, height: int, width: int) -> bool:
        """Resize/re-initialize masks when the underlying 2D map geometry changes (e.g. after crop_and_pad)."""
        h, w = int(height), int(width)
        if (
            self.height == h
            and self.width == w
            and self.keepout_mask.shape == (h, w)
            and self.speed_mask.shape == (h, w)
        ):
            return False
        self.height = h
        self.width = w
        self.keepout_mask = np.zeros((h, w), dtype=np.uint8)
        self.speed_mask = np.zeros((h, w), dtype=np.uint8)
        self._undo_stack.clear()
        self._redo_stack.clear()
        return True

    @property
    def can_undo(self) -> bool:
        return len(self._undo_stack) > 0

    @property
    def can_redo(self) -> bool:
        return len(self._redo_stack) > 0

    def snapshot(self) -> Tuple[List[GoalPoint], np.ndarray, np.ndarray]:
        return (
            [g.copy() for g in self.goals],
            self.keepout_mask.copy(),
            self.speed_mask.copy(),
        )

    def _snapshots_equal(
        self,
        a: Tuple[List[GoalPoint], np.ndarray, np.ndarray],
        b: Tuple[List[GoalPoint], np.ndarray, np.ndarray],
    ) -> bool:
        return (
            a[0] == b[0]
            and np.array_equal(a[1], b[1])
            and np.array_equal(a[2], b[2])
        )

    def commit_snapshot(self, before: Tuple[List[GoalPoint], np.ndarray, np.ndarray]) -> bool:
        if self._snapshots_equal(before, self.snapshot()):
            return False
        self._undo_stack.append(before)
        if len(self._undo_stack) > self.MAX_HISTORY:
            self._undo_stack.pop(0)
        self._redo_stack.clear()
        self.dirty = True
        return True

    def undo(self) -> bool:
        if not self._undo_stack:
            return False
        self._redo_stack.append(self.snapshot())
        goals, keepout, speed = self._undo_stack.pop()
        self.goals = goals
        self.keepout_mask = keepout
        self.speed_mask = speed
        self.dirty = True
        return True

    def redo(self) -> bool:
        if not self._redo_stack:
            return False
        self._undo_stack.append(self.snapshot())
        goals, keepout, speed = self._redo_stack.pop()
        self.goals = goals
        self.keepout_mask = keepout
        self.speed_mask = speed
        self.dirty = True
        return True

    def next_goal_name(self) -> str:
        existing = {g.name for g in self.goals}
        idx = len(self.goals) + 1
        while f"goal_{idx}" in existing:
            idx += 1
        return f"goal_{idx}"

    def add_goal(self, x: float, y: float, yaw: float, name: Optional[str] = None) -> GoalPoint:
        before = self.snapshot()
        gp = GoalPoint(
            name=name.strip() if (name and name.strip()) else self.next_goal_name(),
            x=float(x),
            y=float(y),
            yaw=normalize_angle(yaw),
        )
        self.goals.append(gp)
        self.commit_snapshot(before)
        return gp

    def update_goal(
        self,
        index: int,
        *,
        name: Optional[str] = None,
        x: Optional[float] = None,
        y: Optional[float] = None,
        yaw: Optional[float] = None,
    ) -> bool:
        if not (0 <= index < len(self.goals)):
            return False
        before = self.snapshot()
        g = self.goals[index]
        if name is not None and name.strip():
            g.name = name.strip()
        if x is not None:
            g.x = float(x)
        if y is not None:
            g.y = float(y)
        if yaw is not None:
            g.yaw = normalize_angle(yaw)
        return self.commit_snapshot(before)

    def delete_goal(self, index: int) -> bool:
        if not (0 <= index < len(self.goals)):
            return False
        before = self.snapshot()
        self.goals.pop(index)
        return self.commit_snapshot(before)

    def has_keepout(self) -> bool:
        return bool(np.any(self.keepout_mask > 0))

    def has_speed(self) -> bool:
        return bool(np.any(self.speed_mask > 0))

    def has_any(self) -> bool:
        return bool(self.goals) or self.has_keepout() or self.has_speed()

    # ------------------------------------------------------------------
    # Sidecar File Naming, Auto-Load & Export with Automatic .bak Backup
    # ------------------------------------------------------------------
    @staticmethod
    def sidecar_paths(base_yaml: Path | str) -> Dict[str, Path]:
        base = Path(base_yaml).resolve()
        stem = base.stem
        parent = base.parent
        return {
            "goals_yaml": parent / f"{stem}_goals.yaml",
            "keepout_yaml": parent / f"{stem}_keepout.yaml",
            "keepout_pgm": parent / f"{stem}_keepout.pgm",
            "speed_yaml": parent / f"{stem}_speed.yaml",
            "speed_pgm": parent / f"{stem}_speed.pgm",
        }

    @classmethod
    def load_for_map(cls, doc: MapDocument) -> "AnnotationDocument":
        """Create an AnnotationDocument for `doc`, auto-loading sibling annotation files if present."""
        ann = cls(height=doc.height, width=doc.width)
        base = doc.yaml_path or doc.image_path
        if base is None:
            return ann

        paths = cls.sidecar_paths(base)

        # 1. Goals YAML
        gy = paths["goals_yaml"]
        if gy.is_file():
            try:
                raw = yaml.safe_load(gy.read_text(encoding="utf-8"))
                if isinstance(raw, dict) and isinstance(raw.get("goals"), list):
                    for item in raw["goals"]:
                        if isinstance(item, dict) and "x" in item and "y" in item:
                            ann.goals.append(
                                GoalPoint(
                                    name=str(item.get("name") or ann.next_goal_name()),
                                    x=float(item["x"]),
                                    y=float(item["y"]),
                                    yaw=normalize_angle(float(item.get("yaw", screen_up_yaw(doc)))),
                                )
                            )
            except Exception:
                pass

        # 2. Keepout PGM
        kp = paths["keepout_pgm"]
        if kp.is_file():
            try:
                with Image.open(kp) as im:
                    gray = np.asarray(im.convert("L"), dtype=np.uint8)
                if gray.shape == (doc.height, doc.width):
                    ann.keepout_mask = decode_keepout_pgm(gray)
            except Exception:
                pass

        # 3. Speed PGM
        sp = paths["speed_pgm"]
        if sp.is_file():
            try:
                with Image.open(sp) as im:
                    gray = np.asarray(im.convert("L"), dtype=np.uint8)
                if gray.shape == (doc.height, doc.width):
                    ann.speed_mask = decode_speed_pgm(gray)
            except Exception:
                pass

        ann.dirty = False
        return ann

    def save(
        self,
        base_yaml: Path | str,
        metadata: MapMetadata,
        create_backup: bool = True,
    ) -> Tuple[List[Path], List[Path]]:
        """Export annotation layers (Goals YAML, Keepout PGM+YAML, Speed PGM+YAML) with .bak backups.

        Returns (saved_files, backup_files).
        """
        paths = self.sidecar_paths(base_yaml)
        saved: List[Path] = []
        backups: List[Path] = []

        def maybe_bak(p: Path) -> None:
            if create_backup:
                b = _backup_if_exists(p)
                if b is not None:
                    backups.append(b)

        # 1. Goals YAML (save if goals exist or file already existed)
        if self.goals or paths["goals_yaml"].exists():
            gy = paths["goals_yaml"]
            maybe_bak(gy)
            payload = {
                "frame_id": "map",
                "map_file": Path(base_yaml).name,
                "goals": [g.to_dict() for g in self.goals],
            }
            gy.parent.mkdir(parents=True, exist_ok=True)
            gy.write_text(yaml.safe_dump(payload, sort_keys=False, allow_unicode=True), encoding="utf-8")
            saved.append(gy)

        # 2. Keepout Filter Mask (Nav2 trinary keepout)
        if self.has_keepout() or paths["keepout_yaml"].exists():
            ky, kp = paths["keepout_yaml"], paths["keepout_pgm"]
            maybe_bak(ky)
            maybe_bak(kp)
            write_pgm_p5(kp, encode_keepout_pgm(self.keepout_mask))
            kcfg = {
                "image": kp.name,
                "mode": "trinary",
                "resolution": float(metadata.resolution),
                "origin": [float(v) for v in metadata.origin],
                "negate": 0,
                "occupied_thresh": float(DEFAULT_OCCUPIED_THRESH),
                "free_thresh": float(DEFAULT_FREE_THRESH),
            }
            ky.write_text(yaml.safe_dump(kcfg, sort_keys=False), encoding="utf-8")
            saved.extend([ky, kp])

        # 3. Speed Filter Mask (Nav2 scale mode: base=100, multiplier=-1.0)
        if self.has_speed() or paths["speed_yaml"].exists():
            sy, sp = paths["speed_yaml"], paths["speed_pgm"]
            maybe_bak(sy)
            maybe_bak(sp)
            write_pgm_p5(sp, encode_speed_pgm(self.speed_mask))
            scfg = {
                "image": sp.name,
                "mode": "scale",
                "resolution": float(metadata.resolution),
                "origin": [float(v) for v in metadata.origin],
                "negate": 0,
                "occupied_thresh": 1.0,
                "free_thresh": 0.0,
                "base": 100.0,
                "multiplier": -1.0,
            }
            sy.write_text(yaml.safe_dump(scfg, sort_keys=False), encoding="utf-8")
            saved.extend([sy, sp])

        self.dirty = False
        return saved, backups
