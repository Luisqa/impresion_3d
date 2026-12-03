"""FastAPI web server for 3D reconstruction from centimeter-mat photos."""

from __future__ import annotations

import base64
import io
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

import cv2
import numpy as np
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageOps
from pydantic import BaseModel

from .calibration import (
    CameraCalibration,
    auto_detect_mat_quad,
    calibrate_camera_from_mat,
    snap_point_to_grid_intersection,
)
from .exporter import SUPPORTED_FORMATS, export_mesh
from .reconstruction import ReconstructionResult, ViewInput, reconstruct_visual_hull
from .sample_generator import generate_demo_photos
from .segmentation import segment_object

STATIC_DIR = Path(__file__).parent / "static"
MAX_IMAGE_DIM = 1400


@dataclass
class PhotoView:
    view_id: str
    filename: str
    image_bgr: np.ndarray
    image_bytes: bytes
    corners_px: np.ndarray
    mat_width_cm: float
    mat_height_cm: float
    calibration: Optional[CameraCalibration]
    mask: np.ndarray
    seg_mode: str = "auto"
    seg_sensitivity: float = 0.5
    focal_override_px: Optional[float] = None


@dataclass
class ProjectState:
    project_id: str
    views: Dict[str, PhotoView] = field(default_factory=dict)
    view_order: List[str] = field(default_factory=list)
    reconstruction: Optional[ReconstructionResult] = None


PROJECTS: Dict[str, ProjectState] = {}

app = FastAPI(title="Impresión 3D desde Tapete en Centímetros")
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


def _get_project(pid: str) -> ProjectState:
    proj = PROJECTS.get(pid)
    if proj is None:
        raise HTTPException(status_code=404, detail="Proyecto no encontrado.")
    return proj


def _get_view(proj: ProjectState, vid: str) -> PhotoView:
    view = proj.views.get(vid)
    if view is None:
        raise HTTPException(status_code=404, detail="Vista no encontrada.")
    return view


def _decode_uploaded_image(raw_bytes: bytes) -> np.ndarray:
    """Decode image with EXIF orientation normalized and downscale if huge."""
    with Image.open(io.BytesIO(raw_bytes)) as pil_img:
        pil_img = ImageOps.exif_transpose(pil_img)
        rgb = pil_img.convert("RGB")
        w, h = rgb.size
        if max(w, h) > MAX_IMAGE_DIM:
            scale = MAX_IMAGE_DIM / float(max(w, h))
            rgb = rgb.resize(
                (max(32, int(round(w * scale))), max(32, int(round(h * scale)))),
                Image.Resampling.LANCZOS,
            )
        arr = np.asarray(rgb, dtype=np.uint8)
    return cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)


def _compute_projected_grid_lines(calib: CameraCalibration, width_cm: float, height_cm: float) -> dict:
    """Project the 1cm grid and axes into 2D image coordinates for canvas rendering."""
    hw = (width_cm * 10.0) / 2.0
    hh = (height_cm * 10.0) / 2.0
    rvec, _ = cv2.Rodrigues(calib.R)
    dist = np.zeros((4, 1), dtype=np.float64)

    n_x = int(round(width_cm))
    n_y = int(round(height_cm))
    segs = []
    major_flags = []
    for i in range(n_x + 1):
        x = -hw + i * 10.0
        segs.append([[x, -hh, 0.0], [x, hh, 0.0]])
        major_flags.append(i == 0 or i == n_x or i % 5 == 0)
    for j in range(n_y + 1):
        y = -hh + j * 10.0
        segs.append([[-hw, y, 0.0], [hw, y, 0.0]])
        major_flags.append(j == 0 or j == n_y or j % 5 == 0)

    pts_3d = np.array(segs, dtype=np.float64).reshape(-1, 3)
    proj, _ = cv2.projectPoints(pts_3d, rvec, calib.t, calib.K, dist)
    proj = proj.reshape(-1, 2, 2)

    lines = []
    for seg, maj in zip(proj, major_flags):
        lines.append(
            {
                "x1": round(float(seg[0, 0]), 1),
                "y1": round(float(seg[0, 1]), 1),
                "x2": round(float(seg[1, 0]), 1),
                "y2": round(float(seg[1, 1]), 1),
                "major": bool(maj),
            }
        )

    axis_3d = np.array([[0, 0, 0], [30, 0, 0], [0, 30, 0], [0, 0, 30]], dtype=np.float64)
    ax_2d, _ = cv2.projectPoints(axis_3d, rvec, calib.t, calib.K, dist)
    ax_2d = ax_2d.reshape(-1, 2)
    axes = {
        "origin": [round(float(ax_2d[0, 0]), 1), round(float(ax_2d[0, 1]), 1)],
        "x": [round(float(ax_2d[1, 0]), 1), round(float(ax_2d[1, 1]), 1)],
        "y": [round(float(ax_2d[2, 0]), 1), round(float(ax_2d[2, 1]), 1)],
        "z": [round(float(ax_2d[3, 0]), 1), round(float(ax_2d[3, 1]), 1)],
    }
    return {"lines": lines, "axes": axes}


def _view_summary(view: PhotoView) -> dict:
    h, w = view.image_bgr.shape[:2]
    fg_pct = 100.0 * float(np.count_nonzero(view.mask)) / float(max(1, h * w))
    grid_overlay = (
        _compute_projected_grid_lines(view.calibration, view.mat_width_cm, view.mat_height_cm)
        if view.calibration is not None
        else None
    )
    return {
        "view_id": view.view_id,
        "filename": view.filename,
        "width": int(w),
        "height": int(h),
        "mat_width_cm": float(view.mat_width_cm),
        "mat_height_cm": float(view.mat_height_cm),
        "corners_px": [[round(float(x), 2), round(float(y), 2)] for x, y in view.corners_px],
        "calibrated": view.calibration is not None,
        "calibration": view.calibration.to_dict() if view.calibration else None,
        "grid_overlay": grid_overlay,
        "seg_mode": view.seg_mode,
        "seg_sensitivity": float(view.seg_sensitivity),
        "fg_percent": round(fg_pct, 2),
    }


def _decode_b64_mask(b64_str: str, target_w: int, target_h: int) -> np.ndarray:
    """Decode a base64 PNG data URL or raw base64 image into a single-channel uint8 mask."""
    if "," in b64_str:
        b64_str = b64_str.split(",", 1)[1]
    raw = base64.b64decode(b64_str)
    arr = np.frombuffer(raw, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_UNCHANGED)
    if img is None:
        raise HTTPException(status_code=400, detail="No se pudo decodificar la máscara enviada.")
    if img.ndim == 3:
        if img.shape[2] == 4:
            gray = img[:, :, 3]
        else:
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    else:
        gray = img
    if gray.shape[1] != target_w or gray.shape[0] != target_h:
        gray = cv2.resize(gray, (target_w, target_h), interpolation=cv2.INTER_NEAREST)
    return np.where(gray > 127, 255, 0).astype(np.uint8)


class SnapCornerRequest(BaseModel):
    x: float
    y: float
    radius: int = 24


class CalibrateRequest(BaseModel):
    corners_px: List[List[float]]
    mat_width_cm: float
    mat_height_cm: float
    focal_length_px: Optional[float] = None


class SegmentRequest(BaseModel):
    mode: str = "auto"
    sensitivity: float = 0.5
    fg_strokes_b64: Optional[str] = None
    bg_strokes_b64: Optional[str] = None
    direct_mask_b64: Optional[str] = None


class ReconstructRequest(BaseModel):
    resolution: int = 160
    tolerance_views: int = 0
    smooth_iterations: int = 6
    flatten_base: bool = True


@app.get("/")
def index():
    return FileResponse(str(STATIC_DIR / "index.html"))


@app.post("/api/projects")
def create_project():
    pid = uuid.uuid4().hex[:12]
    PROJECTS[pid] = ProjectState(project_id=pid)
    return {"project_id": pid}


@app.get("/api/projects/{pid}")
def get_project(pid: str):
    proj = _get_project(pid)
    return {
        "project_id": pid,
        "views": [_view_summary(proj.views[vid]) for vid in proj.view_order],
        "reconstruction": proj.reconstruction.stats_dict() if proj.reconstruction else None,
    }


@app.post("/api/projects/{pid}/photos")
async def upload_photos(
    pid: str,
    files: List[UploadFile] = File(...),
    mat_width_cm: float = Query(14.0, gt=1.0, le=200.0),
    mat_height_cm: float = Query(14.0, gt=1.0, le=200.0),
):
    proj = _get_project(pid)
    added = []
    for f in files:
        raw = await f.read()
        try:
            img_bgr = _decode_uploaded_image(raw)
        except Exception as exc:
            raise HTTPException(
                status_code=400, detail=f"Archivo de imagen inválido ({f.filename}): {exc}"
            )

        h, w = img_bgr.shape[:2]
        quad = auto_detect_mat_quad(img_bgr, mat_width_cm, mat_height_cm)
        if quad is None:
            quad = np.array(
                [[w * 0.2, h * 0.8], [w * 0.8, h * 0.8], [w * 0.7, h * 0.35], [w * 0.3, h * 0.35]],
                dtype=np.float64,
            )

        calib: Optional[CameraCalibration] = None
        try:
            calib = calibrate_camera_from_mat(
                w, h, quad, mat_width_cm, mat_height_cm, image_bytes=raw
            )
        except Exception:
            calib = None

        mask = segment_object(img_bgr, corners_px=quad, mode="auto", sensitivity=0.5)
        vid = uuid.uuid4().hex[:10]
        pv = PhotoView(
            view_id=vid,
            filename=f.filename or f"foto_{len(proj.view_order) + 1}.jpg",
            image_bgr=img_bgr,
            image_bytes=raw,
            corners_px=quad,
            mat_width_cm=mat_width_cm,
            mat_height_cm=mat_height_cm,
            calibration=calib,
            mask=mask,
        )
        proj.views[vid] = pv
        proj.view_order.append(vid)
        added.append(_view_summary(pv))

    return {"views": added}


@app.post("/api/projects/{pid}/demo")
def load_demo_dataset(pid: str):
    proj = _get_project(pid)
    proj.views.clear()
    proj.view_order.clear()
    proj.reconstruction = None

    demo_items = generate_demo_photos(num_views=12, mat_width_cm=14.0, mat_height_cm=14.0)
    summaries = []
    for item in demo_items:
        img_bgr = item["image_bgr"]
        h, w = img_bgr.shape[:2]
        corners = np.asarray(item["corners_px"], dtype=np.float64)
        calib = calibrate_camera_from_mat(
            w,
            h,
            corners,
            item["mat_width_cm"],
            item["mat_height_cm"],
        )
        mask = segment_object(img_bgr, corners_px=corners, mode="auto", sensitivity=0.5)
        vid = uuid.uuid4().hex[:10]
        pv = PhotoView(
            view_id=vid,
            filename=item["filename"],
            image_bgr=img_bgr,
            image_bytes=b"",
            corners_px=corners,
            mat_width_cm=item["mat_width_cm"],
            mat_height_cm=item["mat_height_cm"],
            calibration=calib,
            mask=mask,
            seg_mode="auto",
            seg_sensitivity=0.5,
        )
        proj.views[vid] = pv
        proj.view_order.append(vid)
        summaries.append(_view_summary(pv))

    return {"views": summaries}


@app.delete("/api/projects/{pid}/photos/{vid}")
def delete_photo(pid: str, vid: str):
    proj = _get_project(pid)
    if vid not in proj.views:
        raise HTTPException(status_code=404, detail="Vista no encontrada.")
    del proj.views[vid]
    proj.view_order = [v for v in proj.view_order if v != vid]
    return {"ok": True}


@app.get("/api/projects/{pid}/photos/{vid}/image")
def get_photo_image(pid: str, vid: str):
    proj = _get_project(pid)
    view = _get_view(proj, vid)
    ok, buf = cv2.imencode(".jpg", view.image_bgr, [cv2.IMWRITE_JPEG_QUALITY, 92])
    if not ok:
        raise HTTPException(status_code=500, detail="Error codificando imagen.")
    return Response(content=buf.tobytes(), media_type="image/jpeg")


@app.get("/api/projects/{pid}/photos/{vid}/mask")
def get_photo_mask(pid: str, vid: str):
    proj = _get_project(pid)
    view = _get_view(proj, vid)
    h, w = view.mask.shape[:2]
    # Encode RGBA PNG where foreground is translucent cyan and background is transparent
    rgba = np.zeros((h, w, 4), dtype=np.uint8)
    fg = view.mask > 0
    rgba[fg] = [34, 211, 238, 125]  # cyan RGBA
    ok, buf = cv2.imencode(".png", cv2.cvtColor(rgba, cv2.COLOR_RGBA2BGRA))
    if not ok:
        raise HTTPException(status_code=500, detail="Error codificando máscara.")
    return Response(content=buf.tobytes(), media_type="image/png")


@app.post("/api/projects/{pid}/photos/{vid}/snap-corner")
def snap_corner(pid: str, vid: str, req: SnapCornerRequest):
    proj = _get_project(pid)
    view = _get_view(proj, vid)
    sx, sy, snapped = snap_point_to_grid_intersection(
        view.image_bgr, req.x, req.y, search_radius=req.radius
    )
    return {"x": round(sx, 2), "y": round(sy, 2), "snapped": snapped}


@app.post("/api/projects/{pid}/photos/{vid}/calibrate")
def calibrate_photo(pid: str, vid: str, req: CalibrateRequest):
    proj = _get_project(pid)
    view = _get_view(proj, vid)
    if len(req.corners_px) != 4:
        raise HTTPException(status_code=400, detail="Se requieren exactamente 4 esquinas.")
    if req.mat_width_cm <= 0 or req.mat_height_cm <= 0:
        raise HTTPException(status_code=400, detail="Las dimensiones del tapete deben ser positivas.")

    h, w = view.image_bgr.shape[:2]
    try:
        calib = calibrate_camera_from_mat(
            w,
            h,
            req.corners_px,
            req.mat_width_cm,
            req.mat_height_cm,
            image_bytes=view.image_bytes,
            focal_length_px=req.focal_length_px,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    view.corners_px = np.asarray(req.corners_px, dtype=np.float64).reshape(4, 2)
    view.mat_width_cm = float(req.mat_width_cm)
    view.mat_height_cm = float(req.mat_height_cm)
    view.focal_override_px = req.focal_length_px
    view.calibration = calib
    return _view_summary(view)


@app.post("/api/projects/{pid}/photos/{vid}/segment")
def segment_photo(pid: str, vid: str, req: SegmentRequest):
    proj = _get_project(pid)
    view = _get_view(proj, vid)
    h, w = view.image_bgr.shape[:2]

    if req.direct_mask_b64:
        view.mask = _decode_b64_mask(req.direct_mask_b64, w, h)
        view.seg_mode = "manual"
    else:
        fg_s = _decode_b64_mask(req.fg_strokes_b64, w, h) if req.fg_strokes_b64 else None
        bg_s = _decode_b64_mask(req.bg_strokes_b64, w, h) if req.bg_strokes_b64 else None
        view.mask = segment_object(
            view.image_bgr,
            corners_px=view.corners_px,
            mode=req.mode,
            sensitivity=req.sensitivity,
            fg_strokes=fg_s,
            bg_strokes=bg_s,
        )
        view.seg_mode = req.mode
        view.seg_sensitivity = float(req.sensitivity)

    return _view_summary(view)


@app.post("/api/projects/{pid}/reconstruct")
def reconstruct_project(pid: str, req: ReconstructRequest):
    proj = _get_project(pid)
    calibrated_views: List[ViewInput] = []
    for vid in proj.view_order:
        v = proj.views[vid]
        if v.calibration is not None and np.count_nonzero(v.mask) > 20:
            calibrated_views.append(
                ViewInput(name=v.filename, calibration=v.calibration, mask=v.mask)
            )

    if len(calibrated_views) < 2:
        raise HTTPException(
            status_code=400,
            detail="Se necesitan al menos 2 fotos calibradas con silueta válida para generar el modelo 3D.",
        )

    try:
        res = reconstruct_visual_hull(
            calibrated_views,
            resolution=req.resolution,
            tolerance_views=req.tolerance_views,
            smooth_iterations=req.smooth_iterations,
            flatten_base=req.flatten_base,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    proj.reconstruction = res

    # Prepare flat triangle vertex + normal arrays for zero-dependency WebGL viewer
    mesh = res.mesh
    tri_verts = np.asarray(mesh.vertices[mesh.faces], dtype=np.float32).reshape(-1)
    face_normals = np.repeat(np.asarray(mesh.face_normals, dtype=np.float32), 3, axis=0).reshape(-1)

    return {
        "stats": res.stats_dict(),
        "mesh": {
            "triangle_count": int(len(mesh.faces)),
            "positions_b64": base64.b64encode(tri_verts.tobytes()).decode("ascii"),
            "normals_b64": base64.b64encode(face_normals.tobytes()).decode("ascii"),
            "bounds_mm": mesh.bounds.tolist(),
        },
    }


@app.get("/api/projects/{pid}/download/{fmt}")
def download_model(
    pid: str,
    fmt: str,
    scale: float = Query(1.0, gt=0.01, le=50.0),
    name: str = Query("objeto_3d"),
):
    proj = _get_project(pid)
    if proj.reconstruction is None:
        raise HTTPException(status_code=400, detail="Primero debes generar el modelo 3D.")
    if fmt.lower() not in SUPPORTED_FORMATS:
        raise HTTPException(status_code=400, detail=f"Formato no soportado: {fmt}")

    raw, filename, media_type = export_mesh(
        proj.reconstruction.mesh, fmt=fmt, scale_factor=scale, name=name
    )
    return Response(
        content=raw,
        media_type=media_type,
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )
