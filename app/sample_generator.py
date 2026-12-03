"""Synthetic multi-view photo generator on a 1 cm cutting mat for testing and demo."""

from __future__ import annotations

from typing import List, Tuple

import cv2
import numpy as np
import trimesh


def build_demo_object() -> trimesh.Trimesh:
    """Create an asymmetric stepped bracket + cylinder turret (50 x 40 x 45 mm)."""
    base = trimesh.creation.box(extents=[50.0, 40.0, 15.0])
    base.apply_translation([0.0, 0.0, 7.5])

    step = trimesh.creation.box(extents=[24.0, 32.0, 22.0])
    step.apply_translation([-10.0, 0.0, 15.0 + 11.0])

    turret = trimesh.creation.cylinder(radius=10.0, height=20.0, sections=28)
    turret.apply_translation([12.0, 6.0, 15.0 + 10.0])

    top_cap = trimesh.creation.cylinder(radius=6.0, height=8.0, sections=24)
    top_cap.apply_translation([-10.0, -4.0, 37.0 + 4.0])

    # Combine via boolean union fallback to concatenate
    parts = [base, step, turret, top_cap]
    return trimesh.util.concatenate(parts)


def _look_at(cam_pos: np.ndarray, target: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Return OpenCV world-to-camera (R, t) looking from cam_pos at target (Z up)."""
    forward = target - cam_pos
    forward = forward / np.linalg.norm(forward)
    world_up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    right = np.cross(forward, world_up)
    if np.linalg.norm(right) < 1e-6:
        right = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    right = right / np.linalg.norm(right)
    down = np.cross(forward, right)
    down = down / np.linalg.norm(down)

    R = np.vstack([right, down, forward])
    t = (-R @ cam_pos.reshape(3, 1)).reshape(3, 1)
    return R, t


def generate_demo_photos(
    num_views: int = 12,
    mat_width_cm: float = 14.0,
    mat_height_cm: float = 14.0,
    img_w: int = 800,
    img_h: int = 600,
) -> List[dict]:
    """Render synthetic BGR images of the demo object on a 1cm green cutting mat.

    Returns a list of dicts with keys:
      'filename', 'image_bgr', 'corners_px', 'mat_width_cm', 'mat_height_cm', 'focal_px'
    """
    mesh = build_demo_object()
    verts = np.asarray(mesh.vertices, dtype=np.float64)
    faces = np.asarray(mesh.faces, dtype=np.int32)
    face_normals = np.asarray(mesh.face_normals, dtype=np.float64)

    focal_px = 900.0
    K = np.array(
        [[focal_px, 0.0, img_w / 2.0], [0.0, focal_px, img_h / 2.0], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )

    hw = (mat_width_cm * 10.0) / 2.0
    hh = (mat_height_cm * 10.0) / 2.0
    ref_corners_3d = np.array(
        [
            [-hw, -hh, 0.0],
            [hw, -hh, 0.0],
            [hw, hh, 0.0],
            [-hw, hh, 0.0],
        ],
        dtype=np.float64,
    )

    # Full mat extent slightly larger than calibrated box (e.g. +3cm margin)
    mat_ext_x = hw + 30.0
    mat_ext_y = hh + 30.0
    mat_border_3d = np.array(
        [
            [-mat_ext_x, -mat_ext_y, 0.0],
            [mat_ext_x, -mat_ext_y, 0.0],
            [mat_ext_x, mat_ext_y, 0.0],
            [-mat_ext_x, mat_ext_y, 0.0],
        ],
        dtype=np.float64,
    )

    # Prebuild 1 cm grid line segments over the full mat
    grid_segs = []
    grid_bold = []
    n_x = int(round(mat_ext_x / 10.0))
    n_y = int(round(mat_ext_y / 10.0))
    for i in range(-n_x, n_x + 1):
        x = i * 10.0
        grid_segs.append([[x, -mat_ext_y, 0.0], [x, mat_ext_y, 0.0]])
        grid_bold.append(abs(x) in (hw, 0.0) or (int(round((x + hw) / 10.0)) % 5 == 0))
    for j in range(-n_y, n_y + 1):
        y = j * 10.0
        grid_segs.append([[-mat_ext_x, y, 0.0], [mat_ext_x, y, 0.0]])
        grid_bold.append(abs(y) in (hh, 0.0) or (int(round((y + hh) / 10.0)) % 5 == 0))
    grid_pts_3d = np.array(grid_segs, dtype=np.float64).reshape(-1, 3)

    light_dir = np.array([0.4, -0.5, 0.77], dtype=np.float64)
    light_dir /= np.linalg.norm(light_dir)

    views = []
    target = np.array([0.0, 0.0, 18.0], dtype=np.float64)
    radius = 285.0

    for idx in range(num_views):
        angle = (2.0 * np.pi * idx) / num_views - np.pi / 2.0
        z_cam = 165.0 + 35.0 * np.sin(2.0 * angle)
        cam_pos = np.array(
            [radius * np.cos(angle), radius * np.sin(angle), z_cam], dtype=np.float64
        )
        R, t = _look_at(cam_pos, target)
        rvec, _ = cv2.Rodrigues(R)
        dist = np.zeros((4, 1), dtype=np.float64)

        # Desk background (neutral dark wood/slate)
        img = np.full((img_h, img_w, 3), (42, 44, 48), dtype=np.uint8)

        # Draw cutting mat polygon (classic self-healing green in BGR)
        mb_2d, _ = cv2.projectPoints(mat_border_3d, rvec, t, K, dist)
        mb_2d = np.round(mb_2d.reshape(-1, 2)).astype(np.int32)
        cv2.fillConvexPoly(img, mb_2d, (68, 124, 44), lineType=cv2.LINE_AA)

        # Draw 1 cm grid lines
        gp_2d, _ = cv2.projectPoints(grid_pts_3d, rvec, t, K, dist)
        gp_2d = np.round(gp_2d.reshape(-1, 2, 2)).astype(np.int32)
        for seg, bold in zip(gp_2d, grid_bold):
            col = (210, 238, 210) if bold else (155, 198, 148)
            th = 2 if bold else 1
            cv2.line(img, tuple(seg[0]), tuple(seg[1]), col, th, cv2.LINE_AA)

        # Project reference corners
        rc_2d, _ = cv2.projectPoints(ref_corners_3d, rvec, t, K, dist)
        corners_px = rc_2d.reshape(4, 2)

        # Draw subtle corner tick markers on the mat at the 4 reference corners
        for c in corners_px:
            ci = tuple(np.round(c).astype(int))
            cv2.circle(img, ci, 3, (235, 248, 235), -1, cv2.LINE_AA)

        # Render 3D object with painter's algorithm (sorted back-to-front by face depth)
        cam_verts = (R @ verts.T + t).T
        proj_verts = (K @ cam_verts.T).T
        uv = proj_verts[:, :2] / proj_verts[:, 2:3]

        face_depths = cam_verts[faces, 2].mean(axis=1)
        order = np.argsort(-face_depths)

        # Object color: warm matte orange/terracotta PLA filament (BGR)
        base_col = np.array([58, 128, 235], dtype=np.float64)
        for fi in order:
            tri_idx = faces[fi]
            # Backface culling relative to camera
            n_world = face_normals[fi]
            tri_center = verts[tri_idx].mean(axis=0)
            if np.dot(n_world, cam_pos - tri_center) <= 0:
                continue
            pts_tri = np.round(uv[tri_idx]).astype(np.int32)
            diff = max(0.0, float(np.dot(n_world, light_dir)))
            shade = 0.42 + 0.58 * diff
            col = tuple(int(np.clip(c * shade, 0, 255)) for c in base_col)
            cv2.fillConvexPoly(img, pts_tri, col, lineType=cv2.LINE_AA)

        views.append(
            {
                "filename": f"vista_{idx + 1:02d}.png",
                "image_bgr": img,
                "corners_px": corners_px.tolist(),
                "mat_width_cm": float(mat_width_cm),
                "mat_height_cm": float(mat_height_cm),
                "focal_px": float(focal_px),
            }
        )

    return views
