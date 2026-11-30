"""PCD optimization model: vectorized filters, manual top-down ghost removal, and 2D grid rasterization."""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
import shutil
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import yaml

from .map_model import (
    CELL_FREE,
    CELL_OCCUPIED,
    CELL_UNKNOWN,
    MapDocument,
    MapMetadata,
    load_pcd_xyz,
)


def write_pcd_binary(path: Path | str, points: np.ndarray) -> Path:
    """Write an (N, 3) float32 XYZ array to a standard binary PCD v0.7 file."""
    p = Path(path).resolve()
    pts = np.ascontiguousarray(points, dtype=np.float32)
    if pts.ndim != 2 or pts.shape[1] != 3:
        raise ValueError("点云数组必须为 (N, 3) 形状")
    n = int(pts.shape[0])
    header = (
        "# .PCD v0.7 - Point Cloud Data file format\n"
        "VERSION 0.7\n"
        "FIELDS x y z\n"
        "SIZE 4 4 4\n"
        "TYPE F F F\n"
        "COUNT 1 1 1\n"
        f"WIDTH {n}\n"
        "HEIGHT 1\n"
        "VIEWPOINT 0 0 0 1 0 0 0\n"
        f"POINTS {n}\n"
        "DATA binary\n"
    ).encode("ascii")
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "wb") as f:
        f.write(header)
        if n > 0:
            f.write(pts.tobytes())
    return p


def voxel_downsample(points: np.ndarray, voxel_size: float) -> np.ndarray:
    """Fast vectorized voxel-grid centroid downsampling."""
    vs = float(voxel_size)
    if points is None or len(points) == 0 or vs <= 1e-6:
        return np.ascontiguousarray(points, dtype=np.float32)

    pts = np.asarray(points, dtype=np.float64)
    coords = np.floor(pts / vs).astype(np.int64)
    # Shift to non-negative for packed 1D key hashing
    mins = coords.min(axis=0)
    shifted = coords - mins
    dims = shifted.max(axis=0) + 1
    # Use structured void view when grid is huge to avoid int64 overflow
    if int(dims[0]) * int(dims[1]) * int(dims[2]) < (1 << 60):
        keys = shifted[:, 0] + dims[0] * (shifted[:, 1] + dims[1] * shifted[:, 2])
        _, inv, counts = np.unique(keys, return_inverse=True, return_counts=True)
    else:
        view = np.ascontiguousarray(shifted).view(np.dtype((np.void, shifted.dtype.itemsize * 3))).ravel()
        _, inv, counts = np.unique(view, return_inverse=True, return_counts=True)

    n_vox = len(counts)
    out = np.empty((n_vox, 3), dtype=np.float32)
    c_f = counts.astype(np.float64)
    out[:, 0] = (np.bincount(inv, weights=pts[:, 0], minlength=n_vox) / c_f).astype(np.float32)
    out[:, 1] = (np.bincount(inv, weights=pts[:, 1], minlength=n_vox) / c_f).astype(np.float32)
    out[:, 2] = (np.bincount(inv, weights=pts[:, 2], minlength=n_vox) / c_f).astype(np.float32)
    return out


def remove_isolated_outliers(
    points: np.ndarray,
    cell_size: float = 0.20,
    min_neighbors: int = 4,
) -> np.ndarray:
    """Fast pure-NumPy spatial-grid outlier removal (keeps points with >= min_neighbors in 3x3x3 cells)."""
    cs = float(cell_size)
    min_nb = int(min_neighbors)
    if points is None or len(points) == 0 or cs <= 1e-6 or min_nb <= 1:
        return np.ascontiguousarray(points, dtype=np.float32)

    pts = np.asarray(points, dtype=np.float32)
    coords = np.floor(pts.astype(np.float64) / cs).astype(np.int64)
    mins = coords.min(axis=0) - 1  # +1 margin for -1 neighbor offsets
    shifted = coords - mins
    dims = shifted.max(axis=0) + 3
    s0 = int(dims[0])
    s1 = int(dims[1])
    stride1 = s0
    stride2 = s0 * s1

    keys = shifted[:, 0] + stride1 * shifted[:, 1] + stride2 * shifted[:, 2]
    uniq_keys, inv, cell_counts = np.unique(keys, return_inverse=True, return_counts=True)

    # Accumulate counts from 27-connected neighboring voxel cells via binary search
    nb_counts = np.zeros(len(uniq_keys), dtype=np.int64)
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            for dz in (-1, 0, 1):
                offset = dx + stride1 * dy + stride2 * dz
                if offset == 0:
                    nb_counts += cell_counts
                    continue
                target = uniq_keys + offset
                idx = np.searchsorted(uniq_keys, target)
                in_bounds = idx < len(uniq_keys)
                matched = np.zeros(len(uniq_keys), dtype=bool)
                matched[in_bounds] = uniq_keys[idx[in_bounds]] == target[in_bounds]
                nb_counts[matched] += cell_counts[idx[matched]]

    keep_mask = nb_counts[inv] >= min_nb
    return np.ascontiguousarray(pts[keep_mask], dtype=np.float32)


def rotate_points_yaw(points: np.ndarray, yaw_deg: float) -> np.ndarray:
    """Rotate point cloud around Z axis by yaw_deg (degrees) around its XY centroid."""
    if points is None or len(points) == 0 or abs(float(yaw_deg)) < 1e-6:
        return np.ascontiguousarray(points, dtype=np.float32)
    pts = np.asarray(points, dtype=np.float64)
    cx = float(pts[:, 0].mean())
    cy = float(pts[:, 1].mean())
    rad = math.radians(float(yaw_deg))
    c, s = math.cos(rad), math.sin(rad)
    dx = pts[:, 0] - cx
    dy = pts[:, 1] - cy
    out = pts.copy()
    out[:, 0] = cx + c * dx - s * dy
    out[:, 1] = cy + s * dx + c * dy
    return np.ascontiguousarray(out, dtype=np.float32)


def remove_sparse_ghosts(
    points: np.ndarray,
    z_min: float = 0.10,
    z_max: float = 1.60,
    voxel_size: float = 0.15,
    min_points_per_voxel: int = 5,
) -> np.ndarray:
    """Suppress low-density dynamic ghost trails within [z_min, z_max] while preserving floor & dense walls."""
    if points is None or len(points) == 0 or voxel_size <= 1e-6 or min_points_per_voxel <= 1:
        return np.ascontiguousarray(points, dtype=np.float32)

    pts = np.asarray(points, dtype=np.float32)
    lo_z, hi_z = sorted((float(z_min), float(z_max)))
    in_band = (pts[:, 2] >= lo_z) & (pts[:, 2] <= hi_z)
    if not np.any(in_band):
        return pts

    band_pts = pts[in_band]
    coords = np.floor(band_pts.astype(np.float64) / float(voxel_size)).astype(np.int64)
    mins = coords.min(axis=0)
    shifted = coords - mins
    dims = shifted.max(axis=0) + 1
    if int(dims[0]) * int(dims[1]) * int(dims[2]) < (1 << 60):
        keys = shifted[:, 0] + dims[0] * (shifted[:, 1] + dims[1] * shifted[:, 2])
        _, inv, counts = np.unique(keys, return_inverse=True, return_counts=True)
    else:
        view = np.ascontiguousarray(shifted).view(np.dtype((np.void, shifted.dtype.itemsize * 3))).ravel()
        _, inv, counts = np.unique(view, return_inverse=True, return_counts=True)

    keep_band = counts[inv] >= int(min_points_per_voxel)
    keep_all = np.ones(len(pts), dtype=bool)
    keep_all[in_band] = keep_band
    return np.ascontiguousarray(pts[keep_all], dtype=np.float32)


def _try_import_open3d():
    try:
        import open3d as o3d  # type: ignore

        return o3d
    except Exception:
        return None


def statistical_outlier_removal(
    points: np.ndarray,
    nb_neighbors: int = 20,
    std_ratio: float = 2.0,
) -> np.ndarray:
    """PCL StatisticalOutlierRemoval (SOR) equivalent via Open3D C++ KDTree (with NumPy fallback)."""
    if points is None or len(points) < max(5, int(nb_neighbors)):
        return np.ascontiguousarray(points, dtype=np.float32)
    o3d = _try_import_open3d()
    if o3d is not None:
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(np.asarray(points, dtype=np.float64))
        _, ind = pcd.remove_statistical_outlier(
            nb_neighbors=max(2, int(nb_neighbors)),
            std_ratio=max(0.1, float(std_ratio)),
        )
        return np.ascontiguousarray(points[np.asarray(ind, dtype=np.int64)], dtype=np.float32)
    return remove_isolated_outliers(points, cell_size=0.20, min_neighbors=max(2, int(nb_neighbors // 4)))


def radius_outlier_removal(
    points: np.ndarray,
    radius: float = 0.20,
    min_neighbors: int = 5,
) -> np.ndarray:
    """PCL RadiusOutlierRemoval (ROR) equivalent via Open3D C++ KDTree (with NumPy fallback)."""
    if points is None or len(points) == 0 or radius <= 1e-6 or min_neighbors <= 1:
        return np.ascontiguousarray(points, dtype=np.float32)
    o3d = _try_import_open3d()
    if o3d is not None:
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(np.asarray(points, dtype=np.float64))
        _, ind = pcd.remove_radius_outlier(
            nb_points=max(1, int(min_neighbors)),
            radius=float(radius),
        )
        return np.ascontiguousarray(points[np.asarray(ind, dtype=np.int64)], dtype=np.float32)
    return remove_isolated_outliers(points, cell_size=float(radius), min_neighbors=int(min_neighbors))


def remove_small_clusters_in_band(
    points: np.ndarray,
    z_min: float = 0.10,
    z_max: float = 1.80,
    eps: float = 0.20,
    min_cluster_pts: int = 30,
) -> np.ndarray:
    """PCL EuclideanClusterExtraction equivalent (DBSCAN) removing small floating ghost blobs in [z_min, z_max]."""
    if points is None or len(points) == 0 or min_cluster_pts <= 1 or eps <= 1e-6:
        return np.ascontiguousarray(points, dtype=np.float32)

    pts = np.asarray(points, dtype=np.float32)
    lo_z, hi_z = sorted((float(z_min), float(z_max)))
    in_band = (pts[:, 2] >= lo_z) & (pts[:, 2] <= hi_z)
    if int(np.count_nonzero(in_band)) < 5:
        return pts

    o3d = _try_import_open3d()
    if o3d is not None:
        band_pts = pts[in_band]
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(band_pts.astype(np.float64))
        labels = np.asarray(
            pcd.cluster_dbscan(eps=float(eps), min_points=3, print_progress=False),
            dtype=np.int32,
        )
        keep_band = np.zeros(len(band_pts), dtype=bool)
        valid_lbls = labels[labels >= 0]
        if len(valid_lbls) > 0:
            uniq, counts = np.unique(valid_lbls, return_counts=True)
            large_clusters = set(uniq[counts >= int(min_cluster_pts)].tolist())
            if large_clusters:
                keep_band = np.isin(labels, list(large_clusters))
        keep_all = np.ones(len(pts), dtype=bool)
        keep_all[in_band] = keep_band
        return np.ascontiguousarray(pts[keep_all], dtype=np.float32)

    return remove_sparse_ghosts(pts, z_min=lo_z, z_max=hi_z, voxel_size=float(eps), min_points_per_voxel=max(3, min_cluster_pts // 5))


@dataclass
class PcdPipelineConfig:
    """Non-destructive PCL-aligned PCD preprocessing pipeline configuration."""

    voxel_enabled: bool = True
    voxel_size: float = 0.05
    level_ground_enabled: bool = False
    ground_dist_thresh: float = 0.05
    rotate_enabled: bool = False
    yaw_deg: float = 0.0
    outlier_mode: str = "none"  # "none" | "sor" | "ror"
    sor_nb_k: int = 20
    sor_std_ratio: float = 2.0
    ror_radius: float = 0.20
    ror_min_pts: int = 5
    cluster_ghost_enabled: bool = False
    cluster_eps: float = 0.20
    cluster_min_pts: int = 30
    cluster_z_min: float = 0.10
    cluster_z_max: float = 1.80


def run_pcd_pipeline(
    raw_points: np.ndarray,
    cfg: PcdPipelineConfig,
) -> Tuple[np.ndarray, List[str]]:
    """Run the full PCL-aligned filter chain non-destructively from `raw_points`."""
    pts = np.ascontiguousarray(raw_points, dtype=np.float32).copy()
    steps: List[str] = []
    if len(pts) == 0:
        return pts, steps

    # 1. pcl::VoxelGrid
    if cfg.voxel_enabled and cfg.voxel_size > 1e-4:
        pts = voxel_downsample(pts, cfg.voxel_size)
        steps.append(f"Voxel({cfg.voxel_size:.2f}m)")

    # 2. pcl::SACSegmentation (RANSAC ground leveling)
    if cfg.level_ground_enabled:
        pts, tilt = auto_level_ground(pts, dist_thresh=cfg.ground_dist_thresh)
        steps.append(f"校平({tilt:.1f}°)")

    # 3. pcl::transformPointCloud (Yaw rotation)
    if cfg.rotate_enabled and abs(cfg.yaw_deg) > 1e-4:
        pts = rotate_points_yaw(pts, cfg.yaw_deg)
        steps.append(f"旋转({cfg.yaw_deg:+.1f}°)")

    # 4. pcl::StatisticalOutlierRemoval (SOR) or RadiusOutlierRemoval (ROR)
    if cfg.outlier_mode == "sor":
        pts = statistical_outlier_removal(pts, nb_neighbors=cfg.sor_nb_k, std_ratio=cfg.sor_std_ratio)
        steps.append(f"SOR(k={cfg.sor_nb_k},σ={cfg.sor_std_ratio:.1f})")
    elif cfg.outlier_mode == "ror":
        pts = radius_outlier_removal(pts, radius=cfg.ror_radius, min_neighbors=cfg.ror_min_pts)
        steps.append(f"ROR(r={cfg.ror_radius:.2f}m,n={cfg.ror_min_pts})")

    # 5. pcl::EuclideanClusterExtraction (ghost blob removal in active Z band)
    if cfg.cluster_ghost_enabled:
        pts = remove_small_clusters_in_band(
            pts,
            z_min=cfg.cluster_z_min,
            z_max=cfg.cluster_z_max,
            eps=cfg.cluster_eps,
            min_cluster_pts=cfg.cluster_min_pts,
        )
        steps.append(f"去鬼影(≥{cfg.cluster_min_pts}点)")

    return pts, steps


def auto_level_ground(
    points: np.ndarray,
    dist_thresh: float = 0.06,
    max_tilt_deg: float = 25.0,
    iterations: int = 120,
) -> Tuple[np.ndarray, float]:
    """Fit dominant floor plane via RANSAC on lower-Z points, align normal to +Z, and shift floor to Z=0.

    Returns (leveled_points, tilt_angle_deg).
    """
    if points is None or len(points) < 20:
        return np.ascontiguousarray(points, dtype=np.float32), 0.0

    pts = np.asarray(points, dtype=np.float64)
    # Candidate floor points: lowest 45% by Z
    z_cut = float(np.percentile(pts[:, 2], 45))
    cand = pts[pts[:, 2] <= z_cut]
    if len(cand) < 10:
        cand = pts
    # Subsample candidates for fast RANSAC
    if len(cand) > 15_000:
        cand = cand[:: max(1, len(cand) // 15_000)]

    rng = np.random.default_rng(42)
    min_nz = math.cos(math.radians(float(max_tilt_deg)))
    best_normal = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    best_inliers = None
    best_count = 0

    n_cand = len(cand)
    for _ in range(int(iterations)):
        idx = rng.choice(n_cand, size=3, replace=False)
        p0, p1, p2 = cand[idx[0]], cand[idx[1]], cand[idx[2]]
        normal = np.cross(p1 - p0, p2 - p0)
        norm = float(np.linalg.norm(normal))
        if norm < 1e-6:
            continue
        normal /= norm
        if normal[2] < 0.0:
            normal = -normal
        if normal[2] < min_nz:
            continue
        d = -float(np.dot(normal, p0))
        dists = np.abs(cand @ normal + d)
        inliers = dists <= float(dist_thresh)
        cnt = int(np.count_nonzero(inliers))
        if cnt > best_count:
            best_count = cnt
            best_normal = normal
            best_inliers = inliers

    if best_inliers is None or best_count < 10:
        return np.ascontiguousarray(points, dtype=np.float32), 0.0

    # Refine normal via SVD on inliers
    inlier_pts = cand[best_inliers]
    centroid = inlier_pts.mean(axis=0)
    _, _, vh = np.linalg.svd(inlier_pts - centroid, full_matrices=False)
    normal = vh[-1]
    if normal[2] < 0.0:
        normal = -normal

    z_axis = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    cos_a = float(np.clip(np.dot(normal, z_axis), -1.0, 1.0))
    tilt_deg = math.degrees(math.acos(cos_a))

    # Rodrigues rotation from `normal` to `+Z`
    v = np.cross(normal, z_axis)
    s = float(np.linalg.norm(v))
    if s > 1e-7:
        vx = np.array([[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]], dtype=np.float64)
        R = np.eye(3) + vx + (vx @ vx) * ((1.0 - cos_a) / (s * s))
    else:
        R = np.eye(3)

    rotated = (pts - centroid) @ R.T + centroid
    # Shift median floor Z to 0.0
    floor_z = float(np.median(((inlier_pts - centroid) @ R.T + centroid)[:, 2]))
    rotated[:, 2] -= floor_z
    return np.ascontiguousarray(rotated, dtype=np.float32), tilt_deg


def delete_points_in_world_rect(
    points: np.ndarray,
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    z_min: Optional[float] = None,
    z_max: Optional[float] = None,
) -> Tuple[np.ndarray, int]:
    """Delete points inside [min(x), max(x)] x [min(y), max(y)] (optionally restricted to Z band)."""
    if points is None or len(points) == 0:
        return np.empty((0, 3), dtype=np.float32), 0
    lo_x, hi_x = sorted((float(x0), float(x1)))
    lo_y, hi_y = sorted((float(y0), float(y1)))
    hit = (
        (points[:, 0] >= lo_x)
        & (points[:, 0] <= hi_x)
        & (points[:, 1] >= lo_y)
        & (points[:, 1] <= hi_y)
    )
    if z_min is not None:
        hit &= points[:, 2] >= float(z_min)
    if z_max is not None:
        hit &= points[:, 2] <= float(z_max)
    removed = int(np.count_nonzero(hit))
    if removed == 0:
        return points, 0
    return np.ascontiguousarray(points[~hit], dtype=np.float32), removed


def delete_points_in_world_circle(
    points: np.ndarray,
    wx: float,
    wy: float,
    radius_m: float,
    z_min: Optional[float] = None,
    z_max: Optional[float] = None,
) -> Tuple[np.ndarray, int]:
    """Delete points within radius_m of (wx, wy) (optionally restricted to Z band)."""
    if points is None or len(points) == 0 or radius_m <= 0.0:
        return points, 0
    dx = points[:, 0] - float(wx)
    dy = points[:, 1] - float(wy)
    hit = (dx * dx + dy * dy) <= float(radius_m) ** 2
    if z_min is not None:
        hit &= points[:, 2] >= float(z_min)
    if z_max is not None:
        hit &= points[:, 2] <= float(z_max)
    removed = int(np.count_nonzero(hit))
    if removed == 0:
        return points, 0
    return np.ascontiguousarray(points[~hit], dtype=np.float32), removed


def crop_points_to_world_rect(
    points: np.ndarray,
    x0: float,
    y0: float,
    x1: float,
    y1: float,
) -> Tuple[np.ndarray, int]:
    """Keep ONLY points inside the world XY rectangle."""
    if points is None or len(points) == 0:
        return np.empty((0, 3), dtype=np.float32), 0
    lo_x, hi_x = sorted((float(x0), float(x1)))
    lo_y, hi_y = sorted((float(y0), float(y1)))
    keep = (
        (points[:, 0] >= lo_x)
        & (points[:, 0] <= hi_x)
        & (points[:, 1] >= lo_y)
        & (points[:, 1] <= hi_y)
    )
    removed = int(len(points) - np.count_nonzero(keep))
    if removed == 0:
        return points, 0
    return np.ascontiguousarray(points[keep], dtype=np.float32), removed


def rasterize_pcd_to_map(
    points: np.ndarray,
    resolution: float = 0.05,
    z_min: float = 0.10,
    z_max: float = 1.20,
    min_points_per_cell: int = 2,
    padding_m: float = 0.50,
) -> MapDocument:
    """Convert 3D XYZ points into a ROS 2 / Nav2 trinary MapDocument.

    - Cells with >= `min_points_per_cell` points inside `[z_min, z_max]` -> CELL_OCCUPIED
    - Cells with ground/floor points below `z_min` (and not occupied) -> CELL_FREE
    - Remaining cells -> CELL_UNKNOWN
    """
    if points is None or len(points) == 0:
        raise ValueError("点云为空，无法生成 2D 栅格地图")
    res = float(resolution)
    if not math.isfinite(res) or res <= 0.0:
        raise ValueError(f"分辨率必须大于 0，当前为: {resolution}")
    lo_z, hi_z = sorted((float(z_min), float(z_max)))
    min_cnt = max(1, int(min_points_per_cell))
    pad = max(0.0, float(padding_m))

    xs = points[:, 0].astype(np.float64)
    ys = points[:, 1].astype(np.float64)
    zs = points[:, 2].astype(np.float32)

    min_x = float(xs.min()) - pad
    max_x = float(xs.max()) + pad
    min_y = float(ys.min()) - pad
    max_y = float(ys.max()) + pad

    width = max(4, int(math.ceil((max_x - min_x) / res)))
    height = max(4, int(math.ceil((max_y - min_y) / res)))

    cols = np.clip(np.floor((xs - min_x) / res).astype(np.int32), 0, width - 1)
    rows = np.clip((height - 1) - np.floor((ys - min_y) / res).astype(np.int32), 0, height - 1)

    grid = np.full((height, width), CELL_UNKNOWN, dtype=np.int8)

    # 1. Floor / free region (points below z_min)
    floor_sel = zs < lo_z
    if np.any(floor_sel):
        floor_mask = np.zeros((height, width), dtype=np.uint8)
        floor_mask[rows[floor_sel], cols[floor_sel]] = 1
        # Close tiny 1-cell gaps in sparse floor scans for cleaner navigable space
        kernel = np.ones((3, 3), dtype=np.uint8)
        floor_closed = cv2.morphologyEx(floor_mask, cv2.MORPH_CLOSE, kernel)
        grid[floor_closed > 0] = CELL_FREE

    # 2. Obstacles (points within [z_min, z_max] exceeding min_points_per_cell)
    obs_sel = (zs >= lo_z) & (zs <= hi_z)
    if np.any(obs_sel):
        obs_counts = np.zeros((height, width), dtype=np.int32)
        np.add.at(obs_counts, (rows[obs_sel], cols[obs_sel]), 1)
        grid[obs_counts >= min_cnt] = CELL_OCCUPIED

    meta = MapMetadata(
        image="map.pgm",
        resolution=res,
        origin=[round(min_x, 4), round(min_y, 4), 0.0],
        negate=0,
    )
    return MapDocument(grid=grid, metadata=meta)


def rasterize_pcd_25d(
    points: np.ndarray,
    resolution: float = 0.05,
    max_step_height: float = 0.12,
    clearance_height: float = 1.20,
    min_points_per_cell: int = 2,
    padding_m: float = 0.50,
) -> Tuple[MapDocument, np.ndarray]:
    """Build a non-overlapping 2.5D elevation & slope-traversability grid (handles ramps/uneven floors).

    - Estimates local ground elevation `z_ground(r, c)` per observed cell (lowest point in cell).
    - Cells with local neighbor step/slope > `max_step_height` OR obstacle points in
      `(z_ground + max_step_height, z_ground + clearance_height]` -> CELL_OCCUPIED.
    - Smooth traversable cells -> CELL_FREE; unobserved cells -> CELL_UNKNOWN.
    Returns (MapDocument, elevation_grid_float32_nan_for_unknown).
    """
    if points is None or len(points) == 0:
        raise ValueError("点云为空，无法生成 2.5D 高程栅格")
    res = float(resolution)
    step_h = max(0.02, float(max_step_height))
    clr_h = max(step_h + 0.05, float(clearance_height))
    min_cnt = max(1, int(min_points_per_cell))
    pad = max(0.0, float(padding_m))

    xs = points[:, 0].astype(np.float64)
    ys = points[:, 1].astype(np.float64)
    zs = points[:, 2].astype(np.float32)

    min_x = float(xs.min()) - pad
    max_x = float(xs.max()) + pad
    min_y = float(ys.min()) - pad
    max_y = float(ys.max()) + pad

    width = max(4, int(math.ceil((max_x - min_x) / res)))
    height = max(4, int(math.ceil((max_y - min_y) / res)))

    cols = np.clip(np.floor((xs - min_x) / res).astype(np.int32), 0, width - 1)
    rows = np.clip((height - 1) - np.floor((ys - min_y) / res).astype(np.int32), 0, height - 1)

    has_pts = np.zeros((height, width), dtype=bool)
    has_pts[rows, cols] = True

    # Local ground elevation per cell (minimum Z observed in cell)
    z_ground = np.full((height, width), np.inf, dtype=np.float32)
    np.minimum.at(z_ground, (rows, cols), zs)
    elevation = np.full((height, width), np.nan, dtype=np.float32)
    elevation[has_pts] = z_ground[has_pts]

    grid = np.full((height, width), CELL_UNKNOWN, dtype=np.int8)
    grid[has_pts] = CELL_FREE

    # 1. Local slope / step check against 4-neighbors
    z_safe = np.where(has_pts, z_ground, 0.0)
    for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
        r0 = max(0, -dr)
        r1 = height - max(0, dr)
        c0 = max(0, -dc)
        c1 = width - max(0, dc)
        nr0, nr1 = r0 + dr, r1 + dr
        nc0, nc1 = c0 + dc, c1 + dc
        both = has_pts[r0:r1, c0:c1] & has_pts[nr0:nr1, nc0:nc1]
        dz = np.abs(z_safe[r0:r1, c0:c1] - z_safe[nr0:nr1, nc0:nc1])
        steep = both & (dz > step_h)
        grid[r0:r1, c0:c1][steep] = CELL_OCCUPIED

    # 2. Vertical obstacle points above local ground within robot clearance height
    rel_z = zs - z_ground[rows, cols]
    obs_sel = (rel_z > step_h) & (rel_z <= clr_h)
    if np.any(obs_sel):
        obs_counts = np.zeros((height, width), dtype=np.int32)
        np.add.at(obs_counts, (rows[obs_sel], cols[obs_sel]), 1)
        grid[obs_counts >= min_cnt] = CELL_OCCUPIED

    meta = MapMetadata(
        image="map_25d.pgm",
        resolution=res,
        origin=[round(min_x, 4), round(min_y, 4), 0.0],
        negate=0,
    )
    return MapDocument(grid=grid, metadata=meta), elevation


@dataclass
class SliceLayer:
    """Definition of one vertical slice layer for overlapping multi-floor environments."""

    name: str
    z_min: float
    z_max: float


def rasterize_pcd_multilayer(
    points: np.ndarray,
    layers: List[SliceLayer],
    resolution: float = 0.05,
    min_points_per_cell: int = 2,
    padding_m: float = 0.50,
    floor_band_m: float = 0.35,
) -> List[Tuple[SliceLayer, MapDocument]]:
    """Rasterize vertically overlapping multi-floor point clouds into independent per-layer MapDocuments.

    Each layer uses `[z_min - floor_band_m, z_min)` for that floor's navigable free space and
    `[z_min, z_max]` for that floor's obstacles, sharing a consistent global XY origin.
    """
    if points is None or len(points) == 0:
        raise ValueError("点云为空，无法生成多层栅格")
    if not layers:
        raise ValueError("请至少定义一个高度层")

    res = float(resolution)
    min_cnt = max(1, int(min_points_per_cell))
    pad = max(0.0, float(padding_m))

    xs = points[:, 0].astype(np.float64)
    ys = points[:, 1].astype(np.float64)
    zs = points[:, 2].astype(np.float32)

    min_x = float(xs.min()) - pad
    max_x = float(xs.max()) + pad
    min_y = float(ys.min()) - pad
    max_y = float(ys.max()) + pad
    width = max(4, int(math.ceil((max_x - min_x) / res)))
    height = max(4, int(math.ceil((max_y - min_y) / res)))

    cols = np.clip(np.floor((xs - min_x) / res).astype(np.int32), 0, width - 1)
    rows = np.clip((height - 1) - np.floor((ys - min_y) / res).astype(np.int32), 0, height - 1)
    kernel = np.ones((3, 3), dtype=np.uint8)

    results: List[Tuple[SliceLayer, MapDocument]] = []
    for layer in layers:
        lo_z, hi_z = sorted((float(layer.z_min), float(layer.z_max)))
        grid = np.full((height, width), CELL_UNKNOWN, dtype=np.int8)

        floor_sel = (zs >= (lo_z - float(floor_band_m))) & (zs < lo_z)
        if np.any(floor_sel):
            fmask = np.zeros((height, width), dtype=np.uint8)
            fmask[rows[floor_sel], cols[floor_sel]] = 1
            fclosed = cv2.morphologyEx(fmask, cv2.MORPH_CLOSE, kernel)
            grid[fclosed > 0] = CELL_FREE

        obs_sel = (zs >= lo_z) & (zs <= hi_z)
        if np.any(obs_sel):
            counts = np.zeros((height, width), dtype=np.int32)
            np.add.at(counts, (rows[obs_sel], cols[obs_sel]), 1)
            grid[counts >= min_cnt] = CELL_OCCUPIED

        meta = MapMetadata(
            image=f"{layer.name}.pgm",
            resolution=res,
            origin=[round(min_x, 4), round(min_y, 4), 0.0],
            negate=0,
        )
        results.append((layer, MapDocument(grid=grid, metadata=meta)))
    return results


def save_multilayer_maps(
    base_dir: Path | str,
    stem: str,
    layer_docs: List[Tuple[SliceLayer, MapDocument]],
    create_backup: bool = True,
) -> Tuple[Path, List[Path]]:
    """Save each layer's .yaml/.pgm and a summary `<stem>_layers.yaml` index."""
    out_dir = Path(base_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    index_entries: List[Dict] = []
    saved_yamls: List[Path] = []

    for idx, (layer, doc) in enumerate(layer_docs, start=1):
        safe = "".join(ch if (ch.isalnum() or ch in ("_", "-")) else "_" for ch in layer.name).strip("_") or f"L{idx}"
        yp = out_dir / f"{stem}_{safe}.yaml"
        saved_yaml, _, _ = doc.save(yp, create_backup=create_backup)
        saved_yamls.append(saved_yaml)
        index_entries.append(
            {
                "name": layer.name,
                "z_min": round(float(layer.z_min), 3),
                "z_max": round(float(layer.z_max), 3),
                "map_yaml": saved_yaml.name,
            }
        )

    idx_path = out_dir / f"{stem}_layers.yaml"
    if create_backup and idx_path.exists():
        bak = idx_path.with_name(idx_path.name + ".bak")
        if not bak.exists():
            shutil.copy2(idx_path, bak)
    idx_path.write_text(
        yaml.safe_dump({"layers": index_entries}, sort_keys=False, allow_unicode=True),
        encoding="utf-8",
    )
    return idx_path, saved_yamls


class PcdDocument:
    """Editable 3D point cloud document with undo/redo, top-down preview, and safe binary PCD I/O."""

    MAX_HISTORY = 30

    def __init__(self, points: np.ndarray, source_path: Optional[Path | str] = None) -> None:
        pts = np.ascontiguousarray(points, dtype=np.float32)
        if pts.ndim != 2 or pts.shape[1] != 3:
            raise ValueError("点云必须为 (N, 3) float32 数组")
        self.points: np.ndarray = pts.copy()
        self.original_points: np.ndarray = pts.copy()
        self.source_path: Optional[Path] = Path(source_path).resolve() if source_path else None
        self._undo_stack: List[np.ndarray] = []
        self._redo_stack: List[np.ndarray] = []
        self.dirty: bool = False

    @classmethod
    def load(cls, path: Path | str) -> "PcdDocument":
        pts = load_pcd_xyz(path)
        return cls(points=pts, source_path=path)

    @property
    def num_points(self) -> int:
        return int(len(self.points))

    @property
    def can_undo(self) -> bool:
        return len(self._undo_stack) > 0

    @property
    def can_redo(self) -> bool:
        return len(self._redo_stack) > 0

    def z_bounds(self) -> Tuple[float, float]:
        if len(self.points) == 0:
            return (-0.2, 1.5)
        z0 = float(self.points[:, 2].min())
        z1 = float(self.points[:, 2].max())
        if z1 - z0 < 0.05:
            z1 = z0 + 0.05
        return z0, z1

    def xy_bounds(self) -> Tuple[float, float, float, float]:
        if len(self.points) == 0:
            return (-5.0, 5.0, -5.0, 5.0)
        return (
            float(self.points[:, 0].min()),
            float(self.points[:, 0].max()),
            float(self.points[:, 1].min()),
            float(self.points[:, 1].max()),
        )

    def commit_points(self, new_points: np.ndarray) -> bool:
        arr = np.ascontiguousarray(new_points, dtype=np.float32)
        if arr.shape == self.points.shape and np.array_equal(arr, self.points):
            return False
        self._undo_stack.append(self.points.copy())
        if len(self._undo_stack) > self.MAX_HISTORY:
            self._undo_stack.pop(0)
        self._redo_stack.clear()
        self.points = arr
        self.dirty = True
        return True

    def undo(self) -> bool:
        if not self._undo_stack:
            return False
        self._redo_stack.append(self.points.copy())
        self.points = self._undo_stack.pop()
        self.dirty = True
        return True

    def redo(self) -> bool:
        if not self._redo_stack:
            return False
        self._undo_stack.append(self.points.copy())
        self.points = self._redo_stack.pop()
        self.dirty = True
        return True

    def reset_to_original(self) -> bool:
        return self.commit_points(self.original_points.copy())

    def save(
        self,
        target_path: Optional[Path | str] = None,
        create_backup: bool = True,
    ) -> Tuple[Path, Optional[Path]]:
        dest = Path(target_path).resolve() if target_path is not None else self.source_path
        if dest is None:
            raise ValueError("未指定 PCD 保存路径")
        if dest.suffix.lower() != ".pcd":
            dest = dest.with_suffix(".pcd")

        backup: Optional[Path] = None
        if create_backup and dest.exists():
            bak = dest.with_name(dest.name + ".bak")
            if not bak.exists():
                shutil.copy2(dest, bak)
            backup = bak

        write_pcd_binary(dest, self.points)
        self.source_path = dest
        self.dirty = False
        return dest, backup
