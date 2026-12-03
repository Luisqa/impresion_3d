"""Camera calibration from a centimeter-divided cutting mat."""

from __future__ import annotations

import io
from dataclasses import dataclass
from typing import Optional, Sequence, Tuple

import cv2
import numpy as np
from PIL import ExifTags, Image


@dataclass
class CameraCalibration:
    """Calibrated camera parameters relative to the Z=0 mat plane (in mm)."""

    image_width: int
    image_height: int
    K: np.ndarray  # (3, 3) intrinsic matrix
    R: np.ndarray  # (3, 3) world-to-camera rotation
    t: np.ndarray  # (3, 1) world-to-camera translation (mm)
    P: np.ndarray  # (3, 4) projection matrix K @ [R | t]
    camera_center: np.ndarray  # (3,) camera position in world coords (mm)
    reprojection_error_px: float
    focal_length_px: float
    focal_source: str
    corners_px: np.ndarray  # (4, 2)
    mat_width_mm: float
    mat_height_mm: float

    def to_dict(self) -> dict:
        return {
            "image_width": int(self.image_width),
            "image_height": int(self.image_height),
            "focal_length_px": round(float(self.focal_length_px), 2),
            "focal_source": self.focal_source,
            "reprojection_error_px": round(float(self.reprojection_error_px), 3),
            "camera_center_mm": [round(float(v), 2) for v in self.camera_center],
            "corners_px": [[round(float(x), 2), round(float(y), 2)] for x, y in self.corners_px],
            "mat_width_mm": float(self.mat_width_mm),
            "mat_height_mm": float(self.mat_height_mm),
        }


def mat_world_corners(width_cm: float, height_cm: float) -> np.ndarray:
    """Return the 4 mat reference corners in world coordinates (mm, Z=0).

    Order:
      0: Front-Left  (-W/2, -H/2, 0)
      1: Front-Right (+W/2, -H/2, 0)
      2: Back-Right  (+W/2, +H/2, 0)
      3: Back-Left   (-W/2, +H/2, 0)
    """
    hw = (width_cm * 10.0) / 2.0
    hh = (height_cm * 10.0) / 2.0
    return np.array(
        [
            [-hw, -hh, 0.0],
            [hw, -hh, 0.0],
            [hw, hh, 0.0],
            [-hw, hh, 0.0],
        ],
        dtype=np.float64,
    )


def estimate_focal_from_exif(image_bytes: bytes, width: int, height: int) -> Optional[float]:
    """Extract approximate focal length in pixels from JPEG/PNG EXIF tags."""
    try:
        with Image.open(io.BytesIO(image_bytes)) as img:
            exif = img.getexif()
            if not exif:
                return None
            tags = {ExifTags.TAGS.get(k, k): v for k, v in exif.items()}
            # Also inspect Exif IFD (tag 0x8769)
            exif_ifd = exif.get_ifd(0x8769) if hasattr(exif, "get_ifd") else {}
            for k, v in exif_ifd.items():
                tags[ExifTags.TAGS.get(k, k)] = v

            f35 = tags.get("FocalLengthIn35mmFilm")
            if f35 is not None:
                f35_val = float(f35)
                if 10.0 <= f35_val <= 300.0:
                    return (f35_val / 36.0) * float(max(width, height))
    except Exception:
        return None
    return None


def estimate_focal_from_homography(
    corners_px: np.ndarray,
    width_cm: float,
    height_cm: float,
    img_w: int,
    img_h: int,
) -> Optional[float]:
    """Estimate focal length in pixels from planar rectangle homography constraints."""
    world_2d = mat_world_corners(width_cm, height_cm)[:, :2].astype(np.float64)
    pts_px = np.asarray(corners_px, dtype=np.float64)
    H, _ = cv2.findHomography(world_2d, pts_px)
    if H is None:
        return None

    cx, cy = img_w / 2.0, img_h / 2.0
    T_shift = np.array([[1.0, 0.0, -cx], [0.0, 1.0, -cy], [0.0, 0.0, 1.0]], dtype=np.float64)
    Hn = T_shift @ H
    h1 = Hn[:, 0]
    h2 = Hn[:, 1]

    candidates = []
    # Constraint 1: h1^T w h2 = 0 => (h1x*h2x + h1y*h2y)/f^2 + h1z*h2z = 0
    denom1 = h1[2] * h2[2]
    if abs(denom1) > 1e-10:
        f2 = -(h1[0] * h2[0] + h1[1] * h2[1]) / denom1
        if f2 > 0:
            candidates.append(np.sqrt(f2))

    # Constraint 2: h1^T w h1 = h2^T w h2
    denom2 = h1[2] ** 2 - h2[2] ** 2
    if abs(denom2) > 1e-10:
        f2 = -(h1[0] ** 2 + h1[1] ** 2 - h2[0] ** 2 - h2[1] ** 2) / denom2
        if f2 > 0:
            candidates.append(np.sqrt(f2))

    max_dim = float(max(img_w, img_h))
    valid = [float(f) for f in candidates if 0.4 * max_dim <= f <= 4.0 * max_dim]
    if not valid:
        return None
    if len(valid) == 2:
        ratio = max(valid) / min(valid)
        if ratio > 1.35:
            return None
        return float(np.median(valid))
    return valid[0]


def _pick_above_mat_pose(
    rvecs: Sequence[np.ndarray],
    tvecs: Sequence[np.ndarray],
    obj_pts: np.ndarray,
) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Select the physically valid planar pose (camera above Z=0 mat, points in front)."""
    best = None
    best_z = -1e9
    for rvec, tvec in zip(rvecs, tvecs):
        R, _ = cv2.Rodrigues(rvec)
        t = tvec.reshape(3, 1)
        cam_center = (-R.T @ t).reshape(3)
        cam_pts = (R @ obj_pts.T + t).T
        if np.all(cam_pts[:, 2] > 1.0) and cam_center[2] > 0.0:
            if cam_center[2] > best_z:
                best_z = cam_center[2]
                best = (rvec, tvec, cam_center)
    return best


def calibrate_camera_from_mat(
    image_w: int,
    image_h: int,
    corners_px: Sequence[Sequence[float]],
    width_cm: float,
    height_cm: float,
    image_bytes: Optional[bytes] = None,
    focal_length_px: Optional[float] = None,
) -> CameraCalibration:
    """Compute full 3D camera pose (K, R, t) from 4 centimeter-grid corners."""
    pts_px = np.asarray(corners_px, dtype=np.float64).reshape(4, 2)
    obj_pts = mat_world_corners(width_cm, height_cm)

    focal_source = "default"
    f_px = focal_length_px
    if f_px is not None and f_px > 0:
        focal_source = "manual"
    else:
        exif_f = estimate_focal_from_exif(image_bytes, image_w, image_h) if image_bytes else None
        homog_f = estimate_focal_from_homography(pts_px, width_cm, height_cm, image_w, image_h)
        if exif_f is not None:
            f_px = exif_f
            focal_source = "exif"
        elif homog_f is not None:
            f_px = homog_f
            focal_source = "homography"
        else:
            f_px = 1.15 * float(max(image_w, image_h))
            focal_source = "default"

    cx, cy = image_w / 2.0, image_h / 2.0
    K = np.array([[f_px, 0.0, cx], [0.0, f_px, cy], [0.0, 0.0, 1.0]], dtype=np.float64)
    dist = np.zeros((4, 1), dtype=np.float64)

    # IPPE returns the two planar pose candidates; pick the one above Z=0.
    ok, rvecs, tvecs, _ = cv2.solvePnPGeneric(
        obj_pts, pts_px, K, dist, flags=cv2.SOLVEPNP_IPPE
    )
    chosen = _pick_above_mat_pose(rvecs, tvecs, obj_pts) if ok else None

    if chosen is None:
        ok2, rvec2, tvec2 = cv2.solvePnP(
            obj_pts, pts_px, K, dist, flags=cv2.SOLVEPNP_ITERATIVE
        )
        if not ok2:
            raise ValueError("No se pudo calibrar la cámara con las 4 esquinas indicadas.")
        R_tmp, _ = cv2.Rodrigues(rvec2)
        c_tmp = (-R_tmp.T @ tvec2.reshape(3, 1)).reshape(3)
        if c_tmp[2] < 0:
            # Flip normal when camera ended up below plane
            rvec2, tvec2 = -rvec2, -tvec2
        rvec, tvec = rvec2, tvec2
    else:
        rvec, tvec, _ = chosen

    # Refine with Levenberg-Marquardt
    rvec, tvec = cv2.solvePnPRefineLM(obj_pts, pts_px, K, dist, rvec, tvec)

    R, _ = cv2.Rodrigues(rvec)
    t = tvec.reshape(3, 1)
    cam_center = (-R.T @ t).reshape(3)
    if cam_center[2] < 0:
        raise ValueError(
            "La calibración sitúa la cámara por debajo del tapete. "
            "Verifica el orden de las esquinas: 1 Frontal-Izq, 2 Frontal-Der, 3 Trasera-Der, 4 Trasera-Izq."
        )

    P = K @ np.hstack([R, t])
    proj, _ = cv2.projectPoints(obj_pts, rvec, tvec, K, dist)
    proj = proj.reshape(-1, 2)
    reproj_err = float(np.sqrt(np.mean(np.sum((proj - pts_px) ** 2, axis=1))))

    return CameraCalibration(
        image_width=image_w,
        image_height=image_h,
        K=K,
        R=R,
        t=t,
        P=P,
        camera_center=cam_center,
        reprojection_error_px=reproj_err,
        focal_length_px=float(f_px),
        focal_source=focal_source,
        corners_px=pts_px,
        mat_width_mm=width_cm * 10.0,
        mat_height_mm=height_cm * 10.0,
    )


def snap_point_to_grid_intersection(
    image_bgr: np.ndarray,
    x: float,
    y: float,
    search_radius: int = 24,
) -> Tuple[float, float, bool]:
    """Snap a clicked point (x, y) to the nearest 1cm grid intersection locally."""
    h, w = image_bgr.shape[:2]
    r = max(8, int(search_radius))
    x0 = max(0, int(round(x)) - r)
    y0 = max(0, int(round(y)) - r)
    x1 = min(w, int(round(x)) + r + 1)
    y1 = min(h, int(round(y)) + r + 1)

    patch = image_bgr[y0:y1, x0:x1]
    if patch.shape[0] < 10 or patch.shape[1] < 10:
        return float(x), float(y), False

    gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY).astype(np.float32)
    # Grid lines are thin (1-3px) and either brighter or darker than the mat.
    # Opening with an ellipse larger than line width removes lines, so tophat/blackhat isolates them.
    k_sz = max(7, (r // 3) | 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_sz, k_sz))
    tophat = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, kernel)
    blackhat = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, kernel)
    line_resp = np.maximum(tophat, blackhat)

    # Min eigenvalue of the structure tensor peaks sharply at 2D line crossings (0 along straight lines).
    cross_resp = cv2.cornerMinEigenVal(line_resp, blockSize=5, ksize=3)
    cross_resp = cv2.GaussianBlur(cross_resp, (3, 3), 0.7)

    # Bias gently toward the user's click so neighboring 1cm crossings don't steal the snap.
    yy, xx = np.mgrid[0 : patch.shape[0], 0 : patch.shape[1]]
    cx_local = x - x0
    cy_local = y - y0
    dist2 = (xx - cx_local) ** 2 + (yy - cy_local) ** 2
    weight = np.exp(-dist2 / (2.0 * (r * 0.4) ** 2))
    score = cross_resp * weight

    max_val = float(score.max())
    med_val = float(np.median(np.abs(score))) + 1e-6
    if max_val < med_val * 2.5 or max_val <= 0:
        return float(x), float(y), False

    iy, ix = np.unravel_index(np.argmax(score), score.shape)
    return float(x0 + ix), float(y0 + iy), True


def auto_detect_mat_quad(
    image_bgr: np.ndarray,
    width_cm: float,
    height_cm: float,
) -> Optional[np.ndarray]:
    """Best-effort detection of a centered centimeter-grid quad for quick initialization.

    If a clean rectangular mat/grid border isn't obvious, returns a sensible
    perspective trapezoid centered in the lower/middle frame so the user can
    drag the 4 corners immediately without starting from scratch.
    """
    h, w = image_bgr.shape[:2]
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)

    # Try detecting bright/dark cutting mat region via dominant border/lower HSV color
    hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)
    # Sample bottom strip for mat color
    sample = hsv[int(h * 0.72) : int(h * 0.92), int(w * 0.15) : int(w * 0.85)]
    if sample.size > 0:
        med_hsv = np.median(sample.reshape(-1, 3), axis=0)
        diff = np.abs(hsv.astype(np.float32) - med_hsv.astype(np.float32))
        # Circular hue distance
        dh = np.minimum(diff[:, :, 0], 180.0 - diff[:, :, 0])
        mat_mask = ((dh < 18) & (diff[:, :, 1] < 75) & (diff[:, :, 2] < 85)).astype(np.uint8) * 255
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (11, 11))
        mat_mask = cv2.morphologyEx(mat_mask, cv2.MORPH_CLOSE, kernel)
        mat_mask = cv2.morphologyEx(mat_mask, cv2.MORPH_OPEN, kernel)

        contours, _ = cv2.findContours(mat_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if contours:
            largest = max(contours, key=cv2.contourArea)
            if cv2.contourArea(largest) > 0.12 * w * h:
                peri = cv2.arcLength(largest, True)
                approx = cv2.approxPolyDP(largest, 0.03 * peri, True)
                if len(approx) == 4:
                    pts = _order_quad_corners(approx.reshape(4, 2).astype(np.float64))
                    # Inset slightly (15%) inside the mat perimeter to land cleanly on inner grid
                    center = pts.mean(axis=0)
                    pts = center + 0.75 * (pts - center)
                    return pts

    # Fallback: clean perspective trapezoid centered on the image
    aspect = width_cm / max(height_cm, 1.0)
    top_y = h * 0.38
    bot_y = h * 0.82
    bot_half_w = min(w * 0.34, (bot_y - top_y) * 0.85 * aspect)
    top_half_w = bot_half_w * 0.72
    cx = w * 0.5
    return np.array(
        [
            [cx - bot_half_w, bot_y],
            [cx + bot_half_w, bot_y],
            [cx + top_half_w, top_y],
            [cx - top_half_w, top_y],
        ],
        dtype=np.float64,
    )


def _order_quad_corners(pts: np.ndarray) -> np.ndarray:
    """Order 4 image points into [Front-Left, Front-Right, Back-Right, Back-Left]."""
    # Sort by Y descending (bottom two = Front, top two = Back)
    idx_y = np.argsort(pts[:, 1])
    top_two = pts[idx_y[:2]]
    bot_two = pts[idx_y[2:]]

    # Sort each pair by X ascending
    bot_two = bot_two[np.argsort(bot_two[:, 0])]
    top_two = top_two[np.argsort(top_two[:, 0])]
    return np.array([bot_two[0], bot_two[1], top_two[1], top_two[0]], dtype=np.float64)


def render_grid_overlay(
    image_bgr: np.ndarray,
    calib: CameraCalibration,
    width_cm: float,
    height_cm: float,
) -> np.ndarray:
    """Draw the projected 1 cm grid and coordinate axes onto the image for visual verification."""
    out = image_bgr.copy()
    hw = (width_cm * 10.0) / 2.0
    hh = (height_cm * 10.0) / 2.0
    rvec, _ = cv2.Rodrigues(calib.R)
    dist = np.zeros((4, 1), dtype=np.float64)

    n_x = int(round(width_cm))
    n_y = int(round(height_cm))

    lines_3d = []
    is_major = []
    for i in range(n_x + 1):
        x = -hw + i * 10.0
        lines_3d.append([[x, -hh, 0.0], [x, hh, 0.0]])
        is_major.append(i % 5 == 0 or i == n_x)
    for j in range(n_y + 1):
        y = -hh + j * 10.0
        lines_3d.append([[-hw, y, 0.0], [hw, y, 0.0]])
        is_major.append(j % 5 == 0 or j == n_y)

    pts_flat = np.array(lines_3d, dtype=np.float64).reshape(-1, 3)
    proj, _ = cv2.projectPoints(pts_flat, rvec, calib.t, calib.K, dist)
    proj = proj.reshape(-1, 2, 2)

    overlay = out.copy()
    for seg, major in zip(proj, is_major):
        p1 = tuple(np.round(seg[0]).astype(int))
        p2 = tuple(np.round(seg[1]).astype(int))
        color = (0, 255, 255) if major else (255, 210, 60)
        thickness = 2 if major else 1
        cv2.line(overlay, p1, p2, color, thickness, cv2.LINE_AA)

    cv2.addWeighted(overlay, 0.65, out, 0.35, 0, out)

    # Draw 3D coordinate axes at origin (X=red, Y=green, Z=blue, 3 cm long)
    axis_pts = np.array(
        [[0, 0, 0], [30, 0, 0], [0, 30, 0], [0, 0, 30]], dtype=np.float64
    )
    ax_proj, _ = cv2.projectPoints(axis_pts, rvec, calib.t, calib.K, dist)
    ax_proj = np.round(ax_proj.reshape(-1, 2)).astype(int)
    origin = tuple(ax_proj[0])
    cv2.arrowedLine(out, origin, tuple(ax_proj[1]), (0, 0, 255), 3, cv2.LINE_AA)
    cv2.arrowedLine(out, origin, tuple(ax_proj[2]), (0, 220, 0), 3, cv2.LINE_AA)
    cv2.arrowedLine(out, origin, tuple(ax_proj[3]), (255, 100, 0), 3, cv2.LINE_AA)

    # Number the 4 corners
    for idx, pt in enumerate(calib.corners_px):
        c = tuple(np.round(pt).astype(int))
        cv2.circle(out, c, 7, (0, 0, 255), -1, cv2.LINE_AA)
        cv2.circle(out, c, 9, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(
            out,
            str(idx + 1),
            (c[0] + 10, c[1] - 8),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
    return out
