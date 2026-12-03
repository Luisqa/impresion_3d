"""3D reconstruction via calibrated multi-view Visual Hull (Voxel Carving) + Marching Cubes."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Sequence, Tuple

import cv2
import numpy as np
import trimesh
from scipy.ndimage import gaussian_filter
from skimage.measure import marching_cubes

from .calibration import CameraCalibration


@dataclass
class ViewInput:
    """Calibrated view with its binary foreground silhouette mask."""

    name: str
    calibration: CameraCalibration
    mask: np.ndarray  # uint8 (H, W), foreground > 0


@dataclass
class ReconstructionResult:
    """Reconstructed 3D mesh and printability diagnostics."""

    mesh: trimesh.Trimesh
    voxel_size_mm: float
    grid_shape: Tuple[int, int, int]
    num_views: int
    dimensions_mm: Tuple[float, float, float]
    volume_cm3: float
    surface_area_cm2: float
    is_watertight: bool

    def stats_dict(self) -> dict:
        return {
            "vertices": int(len(self.mesh.vertices)),
            "faces": int(len(self.mesh.faces)),
            "dimensions_mm": [round(float(d), 2) for d in self.dimensions_mm],
            "volume_cm3": round(float(self.volume_cm3), 3),
            "surface_area_cm2": round(float(self.surface_area_cm2), 2),
            "is_watertight": bool(self.is_watertight),
            "voxel_size_mm": round(float(self.voxel_size_mm), 3),
            "grid_shape": [int(x) for x in self.grid_shape],
            "num_views": int(self.num_views),
        }


def _evaluate_voxel_chunk(
    xs: np.ndarray,
    ys: np.ndarray,
    zs: np.ndarray,
    views: Sequence[ViewInput],
    max_misses: int,
    mask_dilate_px: int = 0,
) -> np.ndarray:
    """Evaluate occupancy of a 3D grid (nx, ny, nz) across all views."""
    nx, ny, nz = len(xs), len(ys), len(zs)
    gx, gy, gz = np.meshgrid(xs, ys, zs, indexing="ij")
    pts = np.stack([gx.ravel(), gy.ravel(), gz.ravel()], axis=0)  # (3, N)
    n_pts = pts.shape[1]

    misses = np.zeros(n_pts, dtype=np.uint16)
    in_fov_count = np.zeros(n_pts, dtype=np.uint16)

    prepared_masks: List[np.ndarray] = []
    if mask_dilate_px > 0:
        k = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (2 * mask_dilate_px + 1, 2 * mask_dilate_px + 1)
        )
        for v in views:
            prepared_masks.append(cv2.dilate((v.mask > 0).astype(np.uint8), k) > 0)
    else:
        for v in views:
            prepared_masks.append(v.mask > 0)

    for view, fg in zip(views, prepared_masks):
        cal = view.calibration
        # P * [X; 1] = K @ (R @ X + t)
        cam_pts = cal.R @ pts + cal.t  # (3, N)
        zc = cam_pts[2]
        valid_z = zc > 1.0

        proj = cal.K @ cam_pts  # (3, N)
        inv_z = np.where(valid_z, 1.0 / np.maximum(zc, 1e-6), 0.0)
        u = np.rint(proj[0] * inv_z).astype(np.int32)
        v = np.rint(proj[1] * inv_z).astype(np.int32)

        h, w = fg.shape[:2]
        in_bounds = valid_z & (u >= 0) & (u < w) & (v >= 0) & (v < h)

        in_fov_count += in_bounds
        # Only carve when voxel projects inside image bounds and outside foreground silhouette
        uc = np.clip(u, 0, w - 1)
        vc = np.clip(v, 0, h - 1)
        is_fg = fg[vc, uc]
        misses += in_bounds & (~is_fg)

    min_fov = min(2, len(views))
    occupied = (misses <= max_misses) & (in_fov_count >= min_fov)
    return occupied.reshape(nx, ny, nz)


def reconstruct_visual_hull(
    views: Sequence[ViewInput],
    resolution: int = 160,
    tolerance_views: int = 0,
    smooth_iterations: int = 6,
    flatten_base: bool = True,
) -> ReconstructionResult:
    """Reconstruct a watertight 3D printable mesh (in mm) from calibrated views."""
    if len(views) < 2:
        raise ValueError("Se necesitan al menos 2 vistas calibradas para reconstruir en 3D.")

    resolution = int(np.clip(resolution, 64, 280))
    max_misses = int(np.clip(tolerance_views, 0, max(0, len(views) - 2)))

    max_w = max(v.calibration.mat_width_mm for v in views)
    max_h = max(v.calibration.mat_height_mm for v in views)

    # Pass 1: Coarse voxel carving over the calibrated mat region
    pad_xy = 1.12
    x_lim = (max_w * pad_xy) / 2.0
    y_lim = (max_h * pad_xy) / 2.0
    z_max = max(max_w, max_h) * 1.35

    coarse_n = 72
    cx = np.linspace(-x_lim, x_lim, coarse_n)
    cy = np.linspace(-y_lim, y_lim, coarse_n)
    cz = np.linspace(0.0, z_max, coarse_n)

    # Slight mask dilation in coarse pass ensures thin parts aren't missed between coarse voxels
    coarse_occ = _evaluate_voxel_chunk(
        cx, cy, cz, views, max_misses=max_misses, mask_dilate_px=2
    )

    if not np.any(coarse_occ):
        raise ValueError(
            "No se encontró volumen común entre las siluetas. "
            "Revisa la calibración de las 4 esquinas (mismo orden en todas las fotos) y las máscaras."
        )

    ix, iy, iz = np.where(coarse_occ)
    dx_c = float(cx[1] - cx[0])
    dy_c = float(cy[1] - cy[0])
    dz_c = float(cz[1] - cz[0])

    xmin = float(cx[ix.min()]) - 2.0 * dx_c
    xmax = float(cx[ix.max()]) + 2.0 * dx_c
    ymin = float(cy[iy.min()]) - 2.0 * dy_c
    ymax = float(cy[iy.max()]) + 2.0 * dy_c
    zmin = 0.0
    zmax = min(z_max, float(cz[iz.max()]) + 2.5 * dz_c)

    span_x = max(xmax - xmin, 5.0)
    span_y = max(ymax - ymin, 5.0)
    span_z = max(zmax - zmin, 5.0)

    # Isotropic cubic voxels based on longest span
    max_span = max(span_x, span_y, span_z)
    voxel_size = max_span / float(resolution)

    nx = int(np.clip(np.ceil(span_x / voxel_size) + 1, 24, 300))
    ny = int(np.clip(np.ceil(span_y / voxel_size) + 1, 24, 300))
    nz = int(np.clip(np.ceil(span_z / voxel_size) + 1, 24, 300))

    xs = np.linspace(xmin, xmin + (nx - 1) * voxel_size, nx)
    ys = np.linspace(ymin, ymin + (ny - 1) * voxel_size, ny)
    zs = np.linspace(0.0, (nz - 1) * voxel_size, nz)

    # Pass 2: Fine voxel carving in Z-chunks to keep peak RAM low
    fine_occ = np.zeros((nx, ny, nz), dtype=bool)
    chunk_z = 16
    for z0 in range(0, nz, chunk_z):
        z1 = min(nz, z0 + chunk_z)
        fine_occ[:, :, z0:z1] = _evaluate_voxel_chunk(
            xs, ys, zs[z0:z1], views, max_misses=max_misses, mask_dilate_px=0
        )

    if not np.any(fine_occ):
        raise ValueError(
            "El volumen refinado quedó vacío. Prueba aumentar la tolerancia o revisar las máscaras."
        )

    # Pad with 0 on all 6 sides so Marching Cubes closes the mesh completely (watertight)
    padded = np.pad(fine_occ.astype(np.float32), pad_width=1, mode="constant", constant_values=0.0)

    # Smooth volumetric field slightly to remove jagged voxel steps while preserving base
    field = gaussian_filter(padded, sigma=0.60)
    # Keep bottom padding slice strictly zero so base remains flat and closed
    field[:, :, 0] = 0.0

    verts, faces, _, _ = marching_cubes(
        field,
        level=0.52,
        spacing=(voxel_size, voxel_size, voxel_size),
    )

    # Shift from padded voxel coordinates back to world coordinates (mm)
    verts[:, 0] += xmin - voxel_size
    verts[:, 1] += ymin - voxel_size
    verts[:, 2] += -voxel_size  # z=1 in padded corresponds to world z=0

    mesh = trimesh.Trimesh(vertices=verts, faces=faces, process=True)

    # Keep only significant connected components (removes tiny stray specks)
    components = mesh.split(only_watertight=False)
    if len(components) > 1:
        components.sort(key=lambda m: abs(m.volume) if m.is_volume else m.area, reverse=True)
        main_size = abs(components[0].volume) if components[0].is_volume else components[0].area
        kept = [c for c in components if (abs(c.volume) if c.is_volume else c.area) >= main_size * 0.05]
        mesh = trimesh.util.concatenate(kept) if len(kept) > 1 else components[0]

    # Taubin smoothing reduces stair-stepping without shrinking millimeter dimensions
    if smooth_iterations > 0 and len(mesh.vertices) > 10:
        try:
            trimesh.smoothing.filter_taubin(mesh, lamb=0.5, nu=-0.53, iterations=smooth_iterations)
        except Exception:
            pass

    if flatten_base:
        # Clamp near-mat vertices flat to Z=0 for reliable 3D printer bed adhesion
        z_min = float(mesh.vertices[:, 2].min())
        mesh.vertices[:, 2] -= z_min
        flat_thresh = voxel_size * 0.45
        near_base = mesh.vertices[:, 2] < flat_thresh
        mesh.vertices[near_base, 2] = 0.0
        mesh.update_faces(mesh.nondegenerate_faces())
        mesh.remove_unreferenced_vertices()

    # Center X, Y on the build plate (0, 0) while keeping Z >= 0
    bounds = mesh.bounds
    cx_mesh = 0.5 * (bounds[0, 0] + bounds[1, 0])
    cy_mesh = 0.5 * (bounds[0, 1] + bounds[1, 1])
    mesh.apply_translation([-cx_mesh, -cy_mesh, -float(bounds[0, 2])])

    mesh.fix_normals()

    extents = mesh.extents
    vol_mm3 = abs(float(mesh.volume)) if mesh.is_watertight else abs(float(mesh.volume))
    area_mm2 = float(mesh.area)

    return ReconstructionResult(
        mesh=mesh,
        voxel_size_mm=float(voxel_size),
        grid_shape=(nx, ny, nz),
        num_views=len(views),
        dimensions_mm=(float(extents[0]), float(extents[1]), float(extents[2])),
        volume_cm3=vol_mm3 / 1000.0,
        surface_area_cm2=area_mm2 / 100.0,
        is_watertight=bool(mesh.is_watertight),
    )
