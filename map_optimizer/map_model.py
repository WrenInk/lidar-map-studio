"""Core 2D occupancy grid model with strict ROS 2 / Nav2 PGM+YAML I/O."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from pathlib import Path
import shutil
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
from PIL import Image
import yaml

CELL_UNKNOWN = np.int8(-1)   # 灰：未探索 (PGM 默认 205)
CELL_FREE = np.int8(0)       # 白：可通行 (PGM 默认 254)
CELL_OCCUPIED = np.int8(100) # 黑：不可通行 (PGM 默认 0)

DEFAULT_RESOLUTION = 0.05
DEFAULT_OCCUPIED_THRESH = 0.65
DEFAULT_FREE_THRESH = 0.196


def validate_resolution(resolution: float) -> float:
    res = float(resolution)
    if not math.isfinite(res) or res <= 0.0:
        raise ValueError(f"分辨率必须为正有限数，当前为: {resolution}")
    return res


def validate_thresholds(free_thresh: float, occupied_thresh: float) -> Tuple[float, float]:
    ft, ot = float(free_thresh), float(occupied_thresh)
    if not (math.isfinite(ft) and math.isfinite(ot) and 0.0 < ft < ot < 1.0):
        raise ValueError(
            f"阈值必须满足 0 < free_thresh < occupied_thresh < 1，当前为: free={ft}, occupied={ot}"
        )
    return ft, ot


def validate_origin(origin) -> List[float]:
    arr = np.asarray(origin, dtype=float)
    if arr.shape != (3,) or not np.isfinite(arr).all():
        raise ValueError(f"origin 必须为 3 个有限浮点数 [x, y, yaw]，当前为: {origin}")
    return [float(arr[0]), float(arr[1]), float(arr[2])]


def compute_gray_levels(
    free_thresh: float = DEFAULT_FREE_THRESH,
    occupied_thresh: float = DEFAULT_OCCUPIED_THRESH,
    negate: int = 0,
) -> Tuple[int, int, int]:
    """Return (occupied_gray, unknown_gray, free_gray) guaranteed to round-trip in ROS2/Nav2."""
    ft, ot = validate_thresholds(free_thresh, occupied_thresh)
    neg = 1 if int(negate) else 0
    levels = np.arange(256, dtype=np.float64)
    occ_prob = levels / 255.0 if neg else (255.0 - levels) / 255.0

    occ_candidates = np.flatnonzero(occ_prob > ot)
    free_candidates = np.flatnonzero(occ_prob < ft)
    unk_candidates = np.flatnonzero((occ_prob >= ft) & (occ_prob <= ot))
    if not len(occ_candidates) or not len(free_candidates) or not len(unk_candidates):
        raise ValueError("当前阈值无法在 8-bit PGM 中同时编码黑/灰/白三种状态")

    if neg == 0:
        occupied_gray = 0 if 0 in occ_candidates else int(occ_candidates[0])
        free_gray = 254 if 254 in free_candidates else int(free_candidates[-1])
        unknown_gray = (
            205
            if 205 in unk_candidates
            else int(unk_candidates[np.argmin(np.abs(occ_prob[unk_candidates] - 0.5 * (ft + ot)))])
        )
    else:
        occupied_gray = 255 if 255 in occ_candidates else int(occ_candidates[-1])
        free_gray = 0 if 0 in free_candidates else int(free_candidates[0])
        unknown_gray = (
            50
            if 50 in unk_candidates
            else int(unk_candidates[np.argmin(np.abs(occ_prob[unk_candidates] - 0.5 * (ft + ot)))])
        )
    return occupied_gray, unknown_gray, free_gray


def decode_grayscale_to_trinary(
    gray: np.ndarray,
    free_thresh: float = DEFAULT_FREE_THRESH,
    occupied_thresh: float = DEFAULT_OCCUPIED_THRESH,
    negate: int = 0,
) -> np.ndarray:
    """Decode an 8-bit grayscale image into trinary int8 grid (-1, 0, 100) using ROS2/Nav2 rules."""
    ft, ot = validate_thresholds(free_thresh, occupied_thresh)
    neg = 1 if int(negate) else 0
    arr = np.asarray(gray, dtype=np.float64)
    occ = arr / 255.0 if neg else (255.0 - arr) / 255.0
    grid = np.full(arr.shape, CELL_UNKNOWN, dtype=np.int8)
    grid[occ < ft] = CELL_FREE
    grid[occ > ot] = CELL_OCCUPIED
    return grid


def encode_trinary_to_grayscale(
    grid: np.ndarray,
    free_thresh: float = DEFAULT_FREE_THRESH,
    occupied_thresh: float = DEFAULT_OCCUPIED_THRESH,
    negate: int = 0,
) -> np.ndarray:
    """Encode a trinary int8 grid (-1, 0, 100) into strict 8-bit PGM grayscale values."""
    occ_g, unk_g, free_g = compute_gray_levels(free_thresh, occupied_thresh, negate)
    arr = np.asarray(grid)
    out = np.full(arr.shape, unk_g, dtype=np.uint8)
    out[arr == CELL_FREE] = free_g
    out[arr > 50] = occ_g
    return out


def write_pgm_p5(path: Path, gray: np.ndarray) -> None:
    """Write a strict 8-bit binary P5 PGM file compatible with nav2_map_server and PIL."""
    arr = np.ascontiguousarray(gray, dtype=np.uint8)
    if arr.ndim != 2 or arr.size == 0:
        raise ValueError("PGM 图像必须为非空二维 uint8 数组")
    h, w = arr.shape
    header = f"P5\n{w} {h}\n255\n".encode("ascii")
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        f.write(header)
        f.write(arr.tobytes())


def verify_saved_map(yaml_path: Path | str, expected_grid: Optional[np.ndarray] = None) -> None:
    """Verify saved .yaml + P5 .pgm pair decodes cleanly and identically under ROS 2 rules."""
    yp = Path(yaml_path).resolve()
    cfg = yaml.safe_load(yp.read_text(encoding="utf-8"))
    if not isinstance(cfg, dict):
        raise ValueError("YAML 格式错误")
    neg = cfg.get("negate", 0)
    if isinstance(neg, bool) or neg not in (0, 1):
        raise ValueError(f"negate 必须为整数 0 或 1，当前为: {neg!r}")

    img_path = Path(cfg["image"])
    if not img_path.is_absolute():
        img_path = (yp.parent / img_path).resolve()
    raw = img_path.read_bytes()
    parts = raw.split(b"\n", 3)
    if len(parts) < 4 or parts[0].strip() != b"P5":
        raise ValueError("PGM 文件头不是标准二进制 P5")
    w_str, h_str = parts[1].decode("ascii").split()
    w, h = int(w_str), int(h_str)
    maxval = int(parts[2].decode("ascii").strip())
    if maxval != 255 or len(parts[3]) != w * h:
        raise ValueError("PGM 像素字节数与宽高不匹配")

    gray = np.frombuffer(parts[3], dtype=np.uint8).reshape((h, w))
    if len(np.unique(gray)) > 3:
        raise ValueError("PGM 包含超过 3 种灰度值")

    decoded = decode_grayscale_to_trinary(
        gray,
        free_thresh=cfg["free_thresh"],
        occupied_thresh=cfg["occupied_thresh"],
        negate=neg,
    )
    if expected_grid is not None and not np.array_equal(decoded, expected_grid):
        raise ValueError("保存后的 PGM 回读解码结果与内存中栅格不一致")


# ------------------------------------------------------------------
# Crisp Pixel Brush Primitives (Zero Anti-Aliasing)
# ------------------------------------------------------------------
def brush_offsets(size: int, shape: str = "square") -> Tuple[np.ndarray, np.ndarray]:
    """Return integer (dy, dx) offsets for a pixel brush of width `size` (size=1 -> exact 1x1)."""
    s = max(1, int(size))
    if s == 1:
        return np.array([0], dtype=np.int32), np.array([0], dtype=np.int32)
    start = -(s // 2)
    end = start + s
    ys, xs = np.mgrid[start:end, start:end]
    if shape == "circle" and s >= 3:
        center = (start + end - 1) * 0.5
        r = s * 0.5
        mask = ((xs - center) ** 2 + (ys - center) ** 2) <= (r * r)
    else:
        mask = np.ones_like(xs, dtype=bool)
    return ys[mask].astype(np.int32), xs[mask].astype(np.int32)


def bresenham_line(c0: int, r0: int, c1: int, r1: int) -> List[Tuple[int, int]]:
    x0, y0, x1, y1 = int(c0), int(r0), int(c1), int(r1)
    pts: List[Tuple[int, int]] = []
    dx = abs(x1 - x0)
    dy = -abs(y1 - y0)
    sx = 1 if x0 < x1 else -1
    sy = 1 if y0 < y1 else -1
    err = dx + dy
    while True:
        pts.append((x0, y0))
        if x0 == x1 and y0 == y1:
            break
        e2 = 2 * err
        if e2 >= dy:
            err += dy
            x0 += sx
        if e2 <= dx:
            err += dx
            y0 += sy
    return pts


def paint_brush(
    grid: np.ndarray,
    col: int,
    row: int,
    size: int,
    value: np.int8,
    shape: str = "square",
) -> None:
    h, w = grid.shape
    dy, dx = brush_offsets(size, shape)
    rs = int(row) + dy
    cs = int(col) + dx
    valid = (rs >= 0) & (rs < h) & (cs >= 0) & (cs < w)
    grid[rs[valid], cs[valid]] = np.int8(value)


def paint_stroke(
    grid: np.ndarray,
    c0: int,
    r0: int,
    c1: int,
    r1: int,
    size: int,
    value: np.int8,
    shape: str = "square",
) -> None:
    for c, r in bresenham_line(c0, r0, c1, r1):
        paint_brush(grid, c, r, size, value, shape=shape)


def paint_rect(
    grid: np.ndarray,
    c0: int,
    r0: int,
    c1: int,
    r1: int,
    value: np.int8,
) -> int:
    """In-place crisp filled axis-aligned rectangle (zero anti-aliasing). Returns painted cells."""
    h, w = grid.shape
    x0, x1 = sorted((int(c0), int(c1)))
    y0, y1 = sorted((int(r0), int(r1)))
    if x1 < 0 or y1 < 0 or x0 >= w or y0 >= h:
        return 0
    x0 = max(0, x0)
    x1 = min(w - 1, x1)
    y0 = max(0, y0)
    y1 = min(h - 1, y1)
    grid[y0 : y1 + 1, x0 : x1 + 1] = np.int8(value)
    return int((y1 - y0 + 1) * (x1 - x0 + 1))


def flood_fill(
    grid: np.ndarray,
    col: int,
    row: int,
    new_value: np.int8,
    connectivity: int = 4,
) -> int:
    """In-place 4-connected region fill at (col, row). Returns modified pixel count."""
    h, w = grid.shape
    c, r = int(col), int(row)
    if not (0 <= r < h and 0 <= c < w):
        return 0
    target = grid[r, c]
    nv = np.int8(new_value)
    if target == nv:
        return 0
    same = (grid == target).astype(np.uint8)
    _, labels = cv2.connectedComponents(same, connectivity=connectivity)
    lbl = labels[r, c]
    if lbl == 0:
        return 0
    mask = labels == lbl
    grid[mask] = nv
    return int(np.count_nonzero(mask))


def paint_polygon(
    grid: np.ndarray,
    vertices: Sequence[Tuple[int, int]],
    cell_value: np.int8,
) -> int:
    """In-place crisp integer-pixel polygon fill (zero anti-aliasing). Returns painted pixel count."""
    if len(vertices) < 3:
        return 0
    h, w = grid.shape
    pts = np.array([[int(round(c)), int(round(r))] for c, r in vertices], dtype=np.int32)
    mask = np.zeros((h, w), dtype=np.uint8)
    cv2.fillPoly(mask, [pts.reshape((-1, 1, 2))], 1, lineType=cv2.LINE_8)
    filled = mask > 0
    cnt = int(np.count_nonzero(filled))
    if cnt > 0:
        grid[filled] = np.int8(cell_value)
    return cnt


def restore_brush(
    grid: np.ndarray,
    original_grid: np.ndarray,
    col: int,
    row: int,
    size: int,
    shape: str = "square",
) -> int:
    """Restore pixels under the brush footprint from `original_grid` into `grid` (zero anti-aliasing)."""
    if original_grid.shape != grid.shape:
        raise ValueError("original_grid 尺寸与当前 grid 不一致")
    h, w = grid.shape
    dy, dx = brush_offsets(size, shape)
    rs = int(row) + dy
    cs = int(col) + dx
    valid = (rs >= 0) & (rs < h) & (cs >= 0) & (cs < w)
    vr, vc = rs[valid], cs[valid]
    if vr.size == 0:
        return 0
    changed = int(np.count_nonzero(grid[vr, vc] != original_grid[vr, vc]))
    grid[vr, vc] = original_grid[vr, vc]
    return changed


def restore_stroke(
    grid: np.ndarray,
    original_grid: np.ndarray,
    c0: int,
    r0: int,
    c1: int,
    r1: int,
    size: int,
    shape: str = "square",
) -> int:
    """Restore pixels along a Bresenham stroke from `original_grid` into `grid`."""
    total = 0
    for c, r in bresenham_line(c0, r0, c1, r1):
        total += restore_brush(grid, original_grid, c, r, size, shape=shape)
    return total


def remove_isolated_grid_noise(
    grid: np.ndarray,
    max_area_px: int = 4,
    replacement: np.int8 = CELL_FREE,
) -> int:
    """Remove 8-connected isolated CELL_OCCUPIED speckles with area <= max_area_px in-place.

    Returns the number of modified pixels.
    """
    max_area = int(max_area_px)
    if max_area <= 0:
        return 0
    occ = (grid == CELL_OCCUPIED).astype(np.uint8)
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(occ, connectivity=8)
    if num_labels <= 1:
        return 0
    areas = stats[1:, cv2.CC_STAT_AREA]
    small_labels = np.flatnonzero(areas <= max_area) + 1
    if len(small_labels) == 0:
        return 0
    remove_lut = np.zeros(num_labels, dtype=bool)
    remove_lut[small_labels] = True
    mask = remove_lut[labels]
    cnt = int(np.count_nonzero(mask))
    if cnt > 0:
        grid[mask] = np.int8(replacement)
    return cnt


def solidify_hollow_obstacles(
    grid: np.ndarray,
    max_hole_area_px: Optional[int] = 256,
) -> int:
    """Fill enclosed CELL_UNKNOWN / CELL_FREE cavities completely surrounded by CELL_OCCUPIED.

    A 4-connected non-occupied component that does not touch any grid border is guaranteed
    to be completely enclosed by CELL_OCCUPIED. If `max_hole_area_px` is given, only cavities
    with area <= max_hole_area_px are filled (preserving large navigable rooms).
    Returns the number of modified pixels.
    """
    h, w = grid.shape
    non_occ = (grid != CELL_OCCUPIED).astype(np.uint8)
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(non_occ, connectivity=4)
    if num_labels <= 1:
        return 0

    fill_lut = np.zeros(num_labels, dtype=bool)
    for lbl in range(1, num_labels):
        left = int(stats[lbl, cv2.CC_STAT_LEFT])
        top = int(stats[lbl, cv2.CC_STAT_TOP])
        comp_w = int(stats[lbl, cv2.CC_STAT_WIDTH])
        comp_h = int(stats[lbl, cv2.CC_STAT_HEIGHT])
        area = int(stats[lbl, cv2.CC_STAT_AREA])
        # Components touching the image border are exterior, not enclosed cavities
        if left == 0 or top == 0 or (left + comp_w) >= w or (top + comp_h) >= h:
            continue
        if max_hole_area_px is not None and area > int(max_hole_area_px):
            continue
        fill_lut[lbl] = True

    if not np.any(fill_lut):
        return 0
    mask = fill_lut[labels]
    cnt = int(np.count_nonzero(mask))
    if cnt > 0:
        grid[mask] = CELL_OCCUPIED
    return cnt


def compute_clearance_map(grid: np.ndarray, resolution: float) -> np.ndarray:
    """Euclidean distance (in meters) from every cell to the nearest occupied cell."""
    non_occ = (grid != CELL_OCCUPIED).astype(np.uint8)
    dist_px = cv2.distanceTransform(non_occ, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    return dist_px * float(resolution)


# ------------------------------------------------------------------
# Read-Only 3D PCD Reference Loader & 2D Grid Projection
# ------------------------------------------------------------------
def load_pcd_xyz(path: Path | str) -> np.ndarray:
    """Strictly read-only loader returning finite (N, 3) float32 XYZ points from a .pcd file.

    Supports standard binary and ascii PCD files natively (matching slam_study/nav_stack),
    with open3d fallback for binary_compressed files. Never modifies the source file.
    """
    p = Path(path).resolve()
    if not p.is_file():
        raise FileNotFoundError(f"找不到点云文件: {p}")

    with open(p, "rb") as f:
        header_lines: List[str] = []
        data_type = ""
        while True:
            raw_line = f.readline()
            if not raw_line:
                break
            line = raw_line.decode("ascii", errors="ignore").strip()
            header_lines.append(line)
            if line.upper().startswith("DATA"):
                parts = line.split()
                data_type = parts[1].lower() if len(parts) >= 2 else ""
                break
        payload = f.read()

    fields_map: Dict[str, List[str]] = {}
    for h in header_lines:
        if not h or h.startswith("#"):
            continue
        parts = h.split()
        if len(parts) >= 2:
            fields_map[parts[0].upper()] = parts[1:]

    if data_type == "binary_compressed":
        try:
            import open3d as o3d  # type: ignore

            pcd = o3d.io.read_point_cloud(str(p))
            pts = np.asarray(pcd.points, dtype=np.float32)
        except Exception as exc:
            raise ValueError(f"无法解析 binary_compressed PCD 文件: {exc}") from exc
    elif data_type == "ascii":
        field_names = [s.lower() for s in fields_map.get("FIELDS", ["x", "y", "z"])]
        ix, iy, iz = field_names.index("x"), field_names.index("y"), field_names.index("z")
        rows = np.loadtxt(payload.decode("ascii", errors="ignore").splitlines(), dtype=np.float32)
        if rows.ndim == 1:
            rows = rows.reshape(1, -1)
        pts = np.ascontiguousarray(rows[:, [ix, iy, iz]], dtype=np.float32)
    elif data_type == "binary":
        field_names = [s.lower() for s in fields_map.get("FIELDS", ["x", "y", "z"])]
        sizes = [int(s) for s in fields_map.get("SIZE", ["4"] * len(field_names))]
        types = [s.upper() for s in fields_map.get("TYPE", ["F"] * len(field_names))]
        counts = [int(c) for c in fields_map.get("COUNT", ["1"] * len(field_names))]
        n_points = int(fields_map.get("POINTS", ["0"])[0])

        dtype_fields = []
        type_lut = {
            ("F", 4): "<f4",
            ("F", 8): "<f8",
            ("I", 1): "<i1",
            ("I", 2): "<i2",
            ("I", 4): "<i4",
            ("U", 1): "<u1",
            ("U", 2): "<u2",
            ("U", 4): "<u4",
        }
        for idx, (fname, sz, tp, cnt) in enumerate(zip(field_names, sizes, types, counts)):
            dt = type_lut.get((tp, sz), f"V{sz}")
            uniq_name = fname if fname not in [d[0] for d in dtype_fields] else f"{fname}_{idx}"
            if cnt == 1:
                dtype_fields.append((uniq_name, dt))
            else:
                dtype_fields.append((uniq_name, dt, (cnt,)))

        struct_dt = np.dtype(dtype_fields)
        max_pts = len(payload) // struct_dt.itemsize
        count = min(n_points, max_pts) if n_points > 0 else max_pts
        structured = np.frombuffer(payload, dtype=struct_dt, count=count)
        pts = np.column_stack(
            [
                structured["x"].astype(np.float32, copy=False),
                structured["y"].astype(np.float32, copy=False),
                structured["z"].astype(np.float32, copy=False),
            ]
        )
    else:
        raise ValueError(f"不支持的 PCD 数据格式: {data_type!r}")

    if pts.size == 0:
        return np.empty((0, 3), dtype=np.float32)
    finite = np.isfinite(pts).all(axis=1)
    return np.ascontiguousarray(pts[finite], dtype=np.float32)


def project_pcd_to_grid(
    points: np.ndarray,
    height: int,
    width: int,
    resolution: float,
    origin: List[float],
    z_min: Optional[float] = None,
    z_max: Optional[float] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Project 3D XYZ points onto 2D image grid (row, col) respecting origin [x, y, yaw] & resolution.

    Returns (has_points_mask, cell_z_min, cell_z_max) of shape (height, width).
    """
    h, w = int(height), int(width)
    mask = np.zeros((h, w), dtype=bool)
    zmin_grid = np.full((h, w), np.nan, dtype=np.float32)
    zmax_grid = np.full((h, w), np.nan, dtype=np.float32)
    if points is None or len(points) == 0:
        return mask, zmin_grid, zmax_grid

    pts = points
    if z_min is not None or z_max is not None:
        z = pts[:, 2]
        sel = np.ones(len(pts), dtype=bool)
        if z_min is not None:
            sel &= z >= float(z_min)
        if z_max is not None:
            sel &= z <= float(z_max)
        pts = pts[sel]
        if len(pts) == 0:
            return mask, zmin_grid, zmax_grid

    ox, oy, yaw = float(origin[0]), float(origin[1]), float(origin[2])
    res = float(resolution)
    dx = pts[:, 0].astype(np.float64) - ox
    dy = pts[:, 1].astype(np.float64) - oy
    if abs(yaw) > 1e-9:
        c, s = math.cos(-yaw), math.sin(-yaw)
        lx = c * dx - s * dy
        ly = s * dx + c * dy
    else:
        lx, ly = dx, dy

    cols = np.floor(lx / res).astype(np.int32)
    rows = (h - 1) - np.floor(ly / res).astype(np.int32)
    valid = (cols >= 0) & (cols < w) & (rows >= 0) & (rows < h)
    if not np.any(valid):
        return mask, zmin_grid, zmax_grid

    vr = rows[valid]
    vc = cols[valid]
    vz = pts[valid, 2].astype(np.float32)

    mask[vr, vc] = True
    tmp_min = np.full((h, w), np.inf, dtype=np.float32)
    tmp_max = np.full((h, w), -np.inf, dtype=np.float32)
    np.minimum.at(tmp_min, (vr, vc), vz)
    np.maximum.at(tmp_max, (vr, vc), vz)
    zmin_grid[mask] = tmp_min[mask]
    zmax_grid[mask] = tmp_max[mask]
    return mask, zmin_grid, zmax_grid


@dataclass
class MapMetadata:
    """Metadata corresponding to a ROS 2 map.yaml file."""

    image: str = "map.pgm"
    resolution: float = DEFAULT_RESOLUTION
    origin: List[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])
    negate: int = 0
    occupied_thresh: float = DEFAULT_OCCUPIED_THRESH
    free_thresh: float = DEFAULT_FREE_THRESH
    mode: Optional[str] = None
    extra: Dict = field(default_factory=dict)

    def copy(self) -> "MapMetadata":
        return MapMetadata(
            image=self.image,
            resolution=float(self.resolution),
            origin=[float(v) for v in self.origin],
            negate=int(self.negate),
            occupied_thresh=float(self.occupied_thresh),
            free_thresh=float(self.free_thresh),
            mode=self.mode,
            extra=dict(self.extra),
        )

    def to_yaml_dict(self, image_name: Optional[str] = None) -> Dict:
        data: Dict = {
            "image": image_name if image_name is not None else self.image,
            "resolution": float(validate_resolution(self.resolution)),
            "origin": validate_origin(self.origin),
            "negate": 1 if int(self.negate) else 0,
            "occupied_thresh": float(self.occupied_thresh),
            "free_thresh": float(self.free_thresh),
        }
        if self.mode is not None:
            data["mode"] = self.mode
        for k, v in self.extra.items():
            if k not in data:
                data[k] = v
        return data


class MapDocument:
    """Editable 2D occupancy grid document with undo/redo and safe ROS 2 I/O."""

    MAX_HISTORY = 80

    def __init__(
        self,
        grid: np.ndarray,
        metadata: MapMetadata,
        yaml_path: Optional[Path] = None,
        image_path: Optional[Path] = None,
    ) -> None:
        arr = np.asarray(grid, dtype=np.int8)
        if arr.ndim != 2 or arr.size == 0:
            raise ValueError("栅格地图必须为非空二维数组")
        self.grid: np.ndarray = arr.copy()
        self.original_grid: np.ndarray = arr.copy()
        self._initial_original_grid: np.ndarray = arr.copy()
        self.metadata: MapMetadata = metadata.copy()
        self._initial_origin: List[float] = list(self.metadata.origin)
        self.yaml_path: Optional[Path] = Path(yaml_path).resolve() if yaml_path else None
        self.image_path: Optional[Path] = Path(image_path).resolve() if image_path else None
        self._undo_stack: List[Tuple[np.ndarray, List[float], Optional[np.ndarray]]] = []
        self._redo_stack: List[Tuple[np.ndarray, List[float], Optional[np.ndarray]]] = []
        self.dirty: bool = False

    @property
    def height(self) -> int:
        return int(self.grid.shape[0])

    @property
    def width(self) -> int:
        return int(self.grid.shape[1])

    @property
    def shape(self) -> Tuple[int, int]:
        return (self.height, self.width)

    @property
    def can_undo(self) -> bool:
        return len(self._undo_stack) > 0

    @property
    def can_redo(self) -> bool:
        return len(self._redo_stack) > 0

    @classmethod
    def load(cls, path: Path | str) -> "MapDocument":
        """Load a map from .yaml (preferred) or .pgm/.png (auto-detects sibling .yaml)."""
        p = Path(path).resolve()
        if not p.is_file():
            raise FileNotFoundError(f"找不到地图文件: {p}")

        if p.suffix.lower() in (".yaml", ".yml"):
            raw_cfg = yaml.safe_load(p.read_text(encoding="utf-8"))
            if not isinstance(raw_cfg, dict):
                raise ValueError(f"YAML 格式无效: {p}")
            for req_key in ("image", "resolution", "origin"):
                if req_key not in raw_cfg:
                    raise ValueError(f"YAML 缺少必需字段 '{req_key}': {p}")

            resolution = validate_resolution(raw_cfg["resolution"])
            origin = validate_origin(raw_cfg["origin"])
            free_thresh, occupied_thresh = validate_thresholds(
                raw_cfg.get("free_thresh", DEFAULT_FREE_THRESH),
                raw_cfg.get("occupied_thresh", DEFAULT_OCCUPIED_THRESH),
            )
            negate = 1 if int(raw_cfg.get("negate", 0)) else 0
            mode = raw_cfg.get("mode")
            known = {"image", "resolution", "origin", "negate", "occupied_thresh", "free_thresh", "mode"}
            extra = {k: v for k, v in raw_cfg.items() if k not in known}

            img_path = Path(str(raw_cfg["image"]))
            if not img_path.is_absolute():
                img_path = (p.parent / img_path).resolve()
            if not img_path.is_file():
                raise FileNotFoundError(f"YAML 指向的图像不存在: {img_path}")

            with Image.open(img_path) as im:
                gray = np.asarray(im.convert("L"), dtype=np.uint8)

            grid = decode_grayscale_to_trinary(
                gray, free_thresh=free_thresh, occupied_thresh=occupied_thresh, negate=negate
            )
            meta = MapMetadata(
                image=img_path.name,
                resolution=resolution,
                origin=origin,
                negate=negate,
                occupied_thresh=occupied_thresh,
                free_thresh=free_thresh,
                mode=mode,
                extra=extra,
            )
            return cls(grid=grid, metadata=meta, yaml_path=p, image_path=img_path)

        sibling_yaml = p.with_suffix(".yaml")
        if sibling_yaml.is_file():
            return cls.load(sibling_yaml)

        with Image.open(p) as im:
            gray = np.asarray(im.convert("L"), dtype=np.uint8)
        grid = decode_grayscale_to_trinary(gray)
        return cls(grid=grid, metadata=MapMetadata(image=p.name), yaml_path=None, image_path=p)

    def save(
        self,
        yaml_path: Optional[Path | str] = None,
        create_backup: bool = True,
    ) -> Tuple[Path, Path, Optional[Tuple[Path, Path]]]:
        """Save strict ROS 2 / Nav2 compatible .yaml + P5 .pgm pair and verify on disk."""
        target_yaml = (
            Path(yaml_path).resolve()
            if yaml_path is not None
            else (
                self.yaml_path
                if self.yaml_path is not None
                else (self.image_path.with_suffix(".yaml") if self.image_path is not None else None)
            )
        )
        if target_yaml is None:
            raise ValueError("未指定保存路径")
        if target_yaml.suffix.lower() not in (".yaml", ".yml"):
            target_yaml = target_yaml.with_suffix(".yaml")
        target_pgm = target_yaml.with_suffix(".pgm")

        backups: Optional[Tuple[Path, Path]] = None
        if create_backup and (target_yaml.exists() or target_pgm.exists()):
            bak_yaml = target_yaml.with_name(target_yaml.name + ".bak")
            bak_pgm = target_pgm.with_name(target_pgm.name + ".bak")
            if target_yaml.exists() and not bak_yaml.exists():
                shutil.copy2(target_yaml, bak_yaml)
            if target_pgm.exists() and not bak_pgm.exists():
                shutil.copy2(target_pgm, bak_pgm)
            backups = (bak_yaml, bak_pgm)

        gray = encode_trinary_to_grayscale(
            self.grid,
            free_thresh=self.metadata.free_thresh,
            occupied_thresh=self.metadata.occupied_thresh,
            negate=self.metadata.negate,
        )
        write_pgm_p5(target_pgm, gray)

        cfg = self.metadata.to_yaml_dict(image_name=target_pgm.name)
        target_yaml.parent.mkdir(parents=True, exist_ok=True)
        target_yaml.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")

        # Guarantee the saved files are strictly ROS 2 / Nav2 compliant
        verify_saved_map(target_yaml, expected_grid=self.grid)

        self.yaml_path = target_yaml
        self.image_path = target_pgm
        self.metadata.image = target_pgm.name
        self.dirty = False
        return target_yaml, target_pgm, backups

    def commit_change(
        self,
        before_grid: np.ndarray,
        before_origin: Optional[List[float]] = None,
        before_original_grid: Optional[np.ndarray] = None,
    ) -> bool:
        """Record a completed edit into undo history if pixels or origin actually changed."""
        prev_origin = list(before_origin) if before_origin is not None else list(self.metadata.origin)
        origin_changed = not np.allclose(prev_origin, self.metadata.origin, atol=1e-12)
        if np.array_equal(before_grid, self.grid) and not origin_changed:
            return False
        prev_orig = before_original_grid.copy() if before_original_grid is not None else None
        self._undo_stack.append((before_grid.copy(), prev_origin, prev_orig))
        if len(self._undo_stack) > self.MAX_HISTORY:
            self._undo_stack.pop(0)
        self._redo_stack.clear()
        self.dirty = True
        return True

    def undo(self) -> bool:
        if not self._undo_stack:
            return False
        prev_grid, prev_origin, prev_orig = self._undo_stack.pop()
        redo_orig = self.original_grid.copy() if prev_orig is not None else None
        self._redo_stack.append((self.grid.copy(), list(self.metadata.origin), redo_orig))
        self.grid = prev_grid
        self.metadata.origin = list(prev_origin)
        if prev_orig is not None:
            self.original_grid = prev_orig
        self.dirty = True
        return True

    def redo(self) -> bool:
        if not self._redo_stack:
            return False
        next_grid, next_origin, next_orig = self._redo_stack.pop()
        undo_orig = self.original_grid.copy() if next_orig is not None else None
        self._undo_stack.append((self.grid.copy(), list(self.metadata.origin), undo_orig))
        self.grid = next_grid
        self.metadata.origin = list(next_origin)
        if next_orig is not None:
            self.original_grid = next_orig
        self.dirty = True
        return True

    def reset_to_original(self) -> bool:
        origin_same = np.allclose(self.metadata.origin, self._initial_origin, atol=1e-12)
        if np.array_equal(self.grid, self._initial_original_grid) and origin_same:
            return False
        before_grid = self.grid.copy()
        before_origin = list(self.metadata.origin)
        before_orig = (
            self.original_grid.copy()
            if not np.array_equal(self.original_grid, self._initial_original_grid)
            else None
        )
        self.grid = self._initial_original_grid.copy()
        self.original_grid = self._initial_original_grid.copy()
        self.metadata.origin = list(self._initial_origin)
        return self.commit_change(
            before_grid,
            before_origin=before_origin,
            before_original_grid=before_orig,
        )

    def pixel_to_world(self, col: int, row: int) -> Tuple[float, float]:
        res = self.metadata.resolution
        ox, oy, yaw = self.metadata.origin
        lx = (float(col) + 0.5) * res
        ly = (float(self.height - 1 - row) + 0.5) * res
        c, s = math.cos(yaw), math.sin(yaw)
        return ox + c * lx - s * ly, oy + s * lx + c * ly

    def to_ros_grid(self) -> np.ndarray:
        """Return occupancy grid in ROS row-major order (y=0 at bottom)."""
        return np.flipud(self.grid)


def crop_and_pad_grid(doc: MapDocument, pad_px: int = 10) -> bool:
    """Trim outer CELL_UNKNOWN margins, add `pad_px` border, and recompute ROS metadata.origin.

    Accurately preserves world coordinates of every retained pixel including non-zero yaw rotation,
    and records the edit in `doc`'s undo stack. Returns True if the document changed.
    """
    known_mask = doc.grid != CELL_UNKNOWN
    if not np.any(known_mask):
        return False

    rows = np.flatnonzero(np.any(known_mask, axis=1))
    cols = np.flatnonzero(np.any(known_mask, axis=0))
    r_min, r_max = int(rows[0]), int(rows[-1])
    c_min, c_max = int(cols[0]), int(cols[-1])

    pad = max(0, int(pad_px))
    h_old, w_old = doc.grid.shape
    sub_h = r_max - r_min + 1
    sub_w = c_max - c_min + 1
    h_new = sub_h + 2 * pad
    w_new = sub_w + 2 * pad

    new_grid = np.full((h_new, w_new), CELL_UNKNOWN, dtype=np.int8)
    new_grid[pad : pad + sub_h, pad : pad + sub_w] = doc.grid[r_min : r_max + 1, c_min : c_max + 1]

    new_orig = np.full((h_new, w_new), CELL_UNKNOWN, dtype=np.int8)
    if doc.original_grid.shape == doc.grid.shape:
        new_orig[pad : pad + sub_h, pad : pad + sub_w] = doc.original_grid[
            r_min : r_max + 1, c_min : c_max + 1
        ]
    else:
        new_orig[:, :] = new_grid

    res = float(doc.metadata.resolution)
    ox_old, oy_old, yaw = [float(v) for v in doc.metadata.origin]
    dlx = float(c_min - pad) * res
    dly = float(h_old - 1 - r_max - pad) * res
    c_yaw, s_yaw = math.cos(yaw), math.sin(yaw)
    ox_new = ox_old + c_yaw * dlx - s_yaw * dly
    oy_new = oy_old + s_yaw * dlx + c_yaw * dly
    new_origin = [ox_new, oy_new, yaw]

    if (
        new_grid.shape == doc.grid.shape
        and np.array_equal(new_grid, doc.grid)
        and np.allclose(new_origin, doc.metadata.origin, atol=1e-12)
    ):
        return False

    before_grid = doc.grid.copy()
    before_origin = list(doc.metadata.origin)
    before_orig = doc.original_grid.copy()

    doc.grid = new_grid
    doc.original_grid = new_orig
    doc.metadata.origin = new_origin
    return doc.commit_change(
        before_grid,
        before_origin=before_origin,
        before_original_grid=before_orig,
    )
