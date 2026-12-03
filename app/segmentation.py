"""Object foreground segmentation on centimeter cutting mats."""

from __future__ import annotations

from typing import Optional, Sequence, Tuple

import cv2
import numpy as np


def _sample_mat_lab(
    image_bgr: np.ndarray,
    corners_px: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Estimate dominant cutting-mat color in CIE Lab space."""
    h, w = image_bgr.shape[:2]
    lab = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2Lab).astype(np.float32)

    sample_mask = np.zeros((h, w), dtype=np.uint8)
    if corners_px is not None and len(corners_px) == 4:
        pts = np.asarray(corners_px, dtype=np.float32)
        center = pts.mean(axis=0)
        outer_poly = np.round(center + 1.05 * (pts - center)).astype(np.int32)
        inner_poly = np.round(center + 0.55 * (pts - center)).astype(np.int32)
        cv2.fillConvexPoly(sample_mask, outer_poly, 255)
        cv2.fillConvexPoly(sample_mask, inner_poly, 0)
    else:
        sample_mask[:, : int(w * 0.14)] = 255
        sample_mask[:, int(w * 0.86) :] = 255
        sample_mask[int(h * 0.82) :, :] = 255

    samples = lab[sample_mask > 0]
    if len(samples) < 50:
        samples = lab.reshape(-1, 3)

    med_lab = np.median(samples, axis=0)
    mad = np.median(np.abs(samples - med_lab), axis=0) * 1.4826
    mad = np.maximum(mad, np.array([10.0, 4.5, 4.5], dtype=np.float32))
    return lab, med_lab, mad


def _sample_outer_bg_mask(
    lab: np.ndarray,
    mat_mask: np.ndarray,
) -> np.ndarray:
    """Identify background desk/wall pixels outside the mat based on outer border colors."""
    h, w = lab.shape[:2]
    border = np.zeros((h, w), dtype=np.uint8)
    bw = max(6, min(h, w) // 25)
    border[:bw, :] = 255
    border[:, :bw] = 255
    border[:, -bw:] = 255
    # Only sample border pixels that are NOT part of the cutting mat
    border[mat_mask > 0] = 0

    samples = lab[border > 0]
    if len(samples) < 50:
        return np.zeros((h, w), dtype=np.uint8)

    med = np.median(samples, axis=0)
    mad = np.median(np.abs(samples - med), axis=0) * 1.4826
    mad = np.maximum(mad, np.array([8.0, 5.0, 5.0], dtype=np.float32))
    dist = np.sqrt(np.sum(((lab - med) / mad) ** 2, axis=2))
    outer_bg = ((dist < 3.2) & (mat_mask == 0)).astype(np.uint8) * 255
    # Keep only outer_bg components that actually touch the outer image border
    num_l, labels, stats, _ = cv2.connectedComponentsWithStats(outer_bg, connectivity=8)
    out = np.zeros((h, w), dtype=np.uint8)
    for idx in range(1, num_l):
        x = int(stats[idx, cv2.CC_STAT_LEFT])
        y = int(stats[idx, cv2.CC_STAT_TOP])
        cw = int(stats[idx, cv2.CC_STAT_WIDTH])
        ch = int(stats[idx, cv2.CC_STAT_HEIGHT])
        if x <= 1 or y <= 1 or (x + cw) >= (w - 2) or (y + ch) >= (h - 2):
            out[labels == idx] = 255
    return out


def _build_mat_roi_mask(
    h: int, w: int, corners_px: Optional[np.ndarray]
) -> Optional[np.ndarray]:
    """Build a generous ROI covering the calibrated mat quad and the 3D space above it."""
    if corners_px is None or len(corners_px) != 4:
        return None
    pts = np.asarray(corners_px, dtype=np.float32)
    center = pts.mean(axis=0)
    expanded = center + 1.18 * (pts - center)
    min_x = max(0, int(np.floor(expanded[:, 0].min())) - int(0.06 * w))
    max_x = min(w - 1, int(np.ceil(expanded[:, 0].max())) + int(0.06 * w))
    max_y = min(h - 1, int(np.ceil(expanded[:, 1].max())) + int(0.03 * h))

    roi = np.zeros((h, w), dtype=np.uint8)
    poly_pts = np.vstack(
        [
            expanded,
            np.array([[min_x, 0], [max_x, 0], [max_x, max_y], [min_x, max_y]], dtype=np.float32),
        ]
    )
    hull = cv2.convexHull(np.round(poly_pts).astype(np.int32))
    cv2.fillConvexPoly(roi, hull, 255)
    below_mask = np.zeros((h, w), dtype=np.uint8)
    cv2.fillConvexPoly(below_mask, np.round(expanded).astype(np.int32), 255)
    back_y = int(np.ceil(expanded[:, 1].max()))
    roi[back_y + 1 :, :] = cv2.bitwise_and(roi[back_y + 1 :, :], below_mask[back_y + 1 :, :])
    return roi


def segment_object(
    image_bgr: np.ndarray,
    corners_px: Optional[Sequence[Sequence[float]]] = None,
    mode: str = "auto",
    sensitivity: float = 0.5,
    fg_strokes: Optional[np.ndarray] = None,
    bg_strokes: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Segment the object silhouette (returns uint8 binary mask with values 0 or 255)."""
    h, w = image_bgr.shape[:2]
    pts = np.asarray(corners_px, dtype=np.float32) if corners_px is not None else None
    lab, med_lab, mad = _sample_mat_lab(image_bgr, pts)
    roi_mask = _build_mat_roi_mask(h, w, pts)

    da = (lab[:, :, 1] - med_lab[1]) / mad[1]
    db = (lab[:, :, 2] - med_lab[2]) / mad[2]
    dl = (lab[:, :, 0] - med_lab[0]) / mad[0]

    chroma_dist = np.sqrt(da ** 2 + db ** 2)
    full_dist = np.sqrt((0.45 * dl) ** 2 + da ** 2 + db ** 2)

    sens = float(np.clip(sensitivity, 0.05, 0.95))
    thresh = 3.2 * (1.45 - sens)

    is_mat = (np.maximum(chroma_dist * 1.15, full_dist) <= thresh).astype(np.uint8) * 255
    outer_bg = _sample_outer_bg_mask(lab, is_mat)

    raw_fg = np.where((is_mat == 0) & (outer_bg == 0), 255, 0).astype(np.uint8)
    if roi_mask is not None:
        raw_fg = cv2.bitwise_and(raw_fg, roi_mask)

    k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    cleaned_fg = cv2.morphologyEx(raw_fg, cv2.MORPH_OPEN, k_open)

    if mode == "chroma" and fg_strokes is None and bg_strokes is None:
        mask = _keep_relevant_components(cleaned_fg, pts)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k_close)
        return _fill_small_holes(mask)

    cleaned_fg = cv2.morphologyEx(cleaned_fg, cv2.MORPH_CLOSE, k_close)

    gc_mask = np.full((h, w), cv2.GC_PR_BGD, dtype=np.uint8)

    sure_mat_bg = (chroma_dist < thresh * 0.55) & (full_dist < thresh * 0.75)
    gc_mask[sure_mat_bg] = cv2.GC_BGD
    gc_mask[outer_bg > 0] = cv2.GC_BGD
    if roi_mask is not None:
        gc_mask[roi_mask == 0] = cv2.GC_BGD

    edge = max(4, min(h, w) // 45)
    gc_mask[:edge, :] = cv2.GC_BGD
    gc_mask[-edge:, :] = cv2.GC_BGD
    gc_mask[:, :edge] = cv2.GC_BGD
    gc_mask[:, -edge:] = cv2.GC_BGD

    gc_mask[cleaned_fg > 0] = cv2.GC_PR_FGD

    # Definite foreground seed from eroded foreground strictly inside the mat area
    core = cv2.erode(cleaned_fg, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
    if pts is not None:
        mat_poly = np.zeros((h, w), dtype=np.uint8)
        cv2.fillConvexPoly(mat_poly, np.round(pts).astype(np.int32), 255)
        core_on_mat = cv2.bitwise_and(core, mat_poly)
        if np.count_nonzero(core_on_mat) > 60:
            gc_mask[core_on_mat > 0] = cv2.GC_FGD
    elif np.count_nonzero(core) > 100:
        gc_mask[core > 0] = cv2.GC_FGD

    if fg_strokes is not None:
        gc_mask[fg_strokes > 0] = cv2.GC_FGD
    if bg_strokes is not None:
        gc_mask[bg_strokes > 0] = cv2.GC_BGD

    scale = min(1.0, 900.0 / max(h, w))
    if scale < 1.0:
        sw, sh = max(32, int(round(w * scale))), max(32, int(round(h * scale)))
        img_small = cv2.resize(image_bgr, (sw, sh), interpolation=cv2.INTER_AREA)
        gc_small = cv2.resize(gc_mask, (sw, sh), interpolation=cv2.INTER_NEAREST)
    else:
        img_small = image_bgr
        gc_small = gc_mask

    has_fg = np.any((gc_small == cv2.GC_FGD) | (gc_small == cv2.GC_PR_FGD))
    has_bg = np.any((gc_small == cv2.GC_BGD) | (gc_small == cv2.GC_PR_BGD))

    if has_fg and has_bg:
        bgd_model = np.zeros((1, 65), np.float64)
        fgd_model = np.zeros((1, 65), np.float64)
        try:
            cv2.grabCut(img_small, gc_small, None, bgd_model, fgd_model, 4, cv2.GC_INIT_WITH_MASK)
            fg_small = np.where(
                (gc_small == cv2.GC_FGD) | (gc_small == cv2.GC_PR_FGD), 255, 0
            ).astype(np.uint8)
            if scale < 1.0:
                mask = cv2.resize(fg_small, (w, h), interpolation=cv2.INTER_NEAREST)
            else:
                mask = fg_small
        except cv2.error:
            mask = cleaned_fg
    else:
        mask = cleaned_fg

    if fg_strokes is not None:
        mask[fg_strokes > 0] = 255
    if bg_strokes is not None:
        mask[bg_strokes > 0] = 0

    mask = _keep_relevant_components(mask, pts)
    mask = _fill_small_holes(mask)
    return mask


def _keep_relevant_components(
    mask: np.ndarray,
    corners_px: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Keep the main object component(s) near the mat center and reject outer desk borders."""
    h, w = mask.shape[:2]
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if num_labels <= 1:
        return mask

    ref_pt = (
        corners_px.mean(axis=0)
        if corners_px is not None and len(corners_px) == 4
        else np.array([w * 0.5, h * 0.5])
    )

    mat_poly_mask = np.zeros((h, w), dtype=np.uint8)
    inner_mat_mask = np.zeros((h, w), dtype=np.uint8)
    if corners_px is not None and len(corners_px) == 4:
        pts_f = np.asarray(corners_px, dtype=np.float32)
        c_f = pts_f.mean(axis=0)
        cv2.fillConvexPoly(mat_poly_mask, np.round(pts_f).astype(np.int32), 255)
        cv2.fillConvexPoly(
            inner_mat_mask, np.round(c_f + 0.9 * (pts_f - c_f)).astype(np.int32), 255
        )

    candidates = []
    for idx in range(1, num_labels):
        area = float(stats[idx, cv2.CC_STAT_AREA])
        if area < 64.0:
            continue
        x = int(stats[idx, cv2.CC_STAT_LEFT])
        y = int(stats[idx, cv2.CC_STAT_TOP])
        bw = int(stats[idx, cv2.CC_STAT_WIDTH])
        bh = int(stats[idx, cv2.CC_STAT_HEIGHT])

        touches_left = x <= 1
        touches_right = (x + bw) >= (w - 2)
        touches_top = y <= 1
        touches_bot = (y + bh) >= (h - 2)
        border_edges = int(touches_left) + int(touches_right) + int(touches_top) + int(touches_bot)
        if border_edges >= 2 or (touches_left and touches_right and area > 0.2 * w * h):
            continue

        comp_mask = labels == idx
        if corners_px is not None:
            overlap_inner = float(np.count_nonzero(comp_mask & (inner_mat_mask > 0)))
            overlap_mat = float(np.count_nonzero(comp_mask & (mat_poly_mask > 0)))
            if overlap_inner < 25.0:
                continue
        else:
            overlap_mat = area

        dist = float(np.linalg.norm(centroids[idx] - ref_pt))
        border_penalty = 0.25 if border_edges > 0 else 1.0
        score = border_penalty * (area + 2.0 * overlap_mat) / (1.0 + (dist / max(w, h)) * 4.0)
        candidates.append((score, area, idx))

    if not candidates:
        return np.zeros_like(mask)

    candidates.sort(reverse=True)
    best_score, best_area, best_idx = candidates[0]
    out = np.zeros_like(mask)
    out[labels == best_idx] = 255

    for score, area, idx in candidates[1:]:
        if area >= best_area * 0.25 and score >= best_score * 0.2:
            out[labels == idx] = 255
    return out


def _fill_small_holes(mask: np.ndarray) -> np.ndarray:
    """Fill enclosed background holes inside the object silhouette."""
    h, w = mask.shape[:2]
    padded = cv2.copyMakeBorder(mask, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
    ff_mask = np.zeros((h + 4, w + 4), dtype=np.uint8)
    cv2.floodFill(padded, ff_mask, (0, 0), 128)
    holes = (padded[1:-1, 1:-1] == 0).astype(np.uint8) * 255
    return cv2.bitwise_or(mask, holes)
