"""End-to-end tests for centimeter-mat calibration, segmentation, 3D reconstruction, and export."""

from __future__ import annotations

import io
import struct
import unittest
import xml.etree.ElementTree as ET
import zipfile

import cv2
import numpy as np
import trimesh
from fastapi.testclient import TestClient

from app.calibration import calibrate_camera_from_mat, snap_point_to_grid_intersection
from app.exporter import export_mesh
from app.reconstruction import ViewInput, reconstruct_visual_hull
from app.sample_generator import build_demo_object, generate_demo_photos
from app.segmentation import segment_object
from app.server import app


class PipelineTests(unittest.TestCase):
    def test_calibration_segmentation_reconstruction_and_exports(self):
        gt_mesh = build_demo_object()
        gt_extents = gt_mesh.extents  # Expected ~ [50, 40, 45] mm

        demo_views = generate_demo_photos(
            num_views=12, mat_width_cm=14.0, mat_height_cm=14.0, img_w=800, img_h=600
        )

        inputs = []
        for dv in demo_views:
            img = dv["image_bgr"]
            h, w = img.shape[:2]
            calib = calibrate_camera_from_mat(
                w,
                h,
                dv["corners_px"],
                dv["mat_width_cm"],
                dv["mat_height_cm"],
            )
            self.assertLess(calib.reprojection_error_px, 1.5)
            self.assertGreater(calib.camera_center[2], 50.0)

            mask = segment_object(
                img, corners_px=dv["corners_px"], mode="auto", sensitivity=0.5
            )
            fg_pixels = int(np.count_nonzero(mask))
            self.assertGreater(fg_pixels, 1500)
            inputs.append(ViewInput(name=dv["filename"], calibration=calib, mask=mask))

        # Verify local grid intersection snapping on the first demo view
        c0 = demo_views[0]["corners_px"][0]
        sx, sy, snapped = snap_point_to_grid_intersection(
            demo_views[0]["image_bgr"], c0[0] + 5.0, c0[1] - 4.0, search_radius=20
        )
        self.assertTrue(snapped)
        self.assertLess(np.hypot(sx - c0[0], sy - c0[1]), 6.0)

        res = reconstruct_visual_hull(
            inputs, resolution=130, tolerance_views=0, smooth_iterations=5, flatten_base=True
        )
        self.assertTrue(res.is_watertight)
        self.assertGreater(len(res.mesh.faces), 500)
        self.assertAlmostEqual(float(res.mesh.bounds[0, 2]), 0.0, places=3)

        # Check millimeter dimensions match ground truth (50 x 40 x 45 mm) within tolerance
        for dim_rec, dim_gt in zip(sorted(res.dimensions_mm), sorted(gt_extents)):
            self.assertAlmostEqual(dim_rec, dim_gt, delta=4.5)

        # Test all export formats
        stl_bytes, stl_name, _ = export_mesh(res.mesh, "stl", scale_factor=1.0, name="pieza")
        self.assertTrue(stl_name.endswith(".stl"))
        tri_count = struct.unpack("<I", stl_bytes[80:84])[0]
        self.assertEqual(tri_count, len(res.mesh.faces))
        reloaded_stl = trimesh.load(io.BytesIO(stl_bytes), file_type="stl")
        self.assertTrue(reloaded_stl.is_watertight)

        stl_ascii, _, _ = export_mesh(res.mesh, "stl_ascii")
        self.assertIn(b"solid", stl_ascii[:64])

        mf_bytes, mf_name, _ = export_mesh(res.mesh, "3mf", scale_factor=1.0, name="pieza")
        self.assertTrue(mf_name.endswith(".3mf"))
        with zipfile.ZipFile(io.BytesIO(mf_bytes), "r") as zf:
            names = set(zf.namelist())
            self.assertIn("[Content_Types].xml", names)
            self.assertIn("_rels/.rels", names)
            self.assertIn("3D/3dmodel.model", names)
            root = ET.fromstring(zf.read("3D/3dmodel.model"))
            self.assertEqual(root.attrib.get("unit"), "millimeter")

        obj_bytes, obj_name, _ = export_mesh(res.mesh, "obj", scale_factor=2.0, name="pieza_2x")
        self.assertTrue(obj_name.endswith(".obj"))
        self.assertIn(b"v ", obj_bytes)
        reloaded_obj = trimesh.load(io.BytesIO(obj_bytes), file_type="obj")
        self.assertAlmostEqual(float(reloaded_obj.extents[2]), res.dimensions_mm[2] * 2.0, delta=0.2)

        ply_bytes, ply_name, _ = export_mesh(res.mesh, "ply")
        self.assertTrue(ply_name.endswith(".ply"))
        self.assertIn(b"ply", ply_bytes[:16])

    def test_fastapi_endpoints_end_to_end(self):
        client = TestClient(app)

        r = client.get("/")
        self.assertEqual(r.status_code, 200)

        r_proj = client.post("/api/projects")
        self.assertEqual(r_proj.status_code, 200)
        pid = r_proj.json()["project_id"]

        r_demo = client.post(f"/api/projects/{pid}/demo")
        self.assertEqual(r_demo.status_code, 200)
        views = r_demo.json()["views"]
        self.assertEqual(len(views), 12)
        vid = views[0]["view_id"]

        # Verify image and mask endpoints
        self.assertEqual(client.get(f"/api/projects/{pid}/photos/{vid}/image").status_code, 200)
        self.assertEqual(client.get(f"/api/projects/{pid}/photos/{vid}/mask").status_code, 200)

        # Reconstruct via HTTP
        r_rec = client.post(
            f"/api/projects/{pid}/reconstruct",
            json={"resolution": 120, "tolerance_views": 0, "smooth_iterations": 4, "flatten_base": True},
        )
        self.assertEqual(r_rec.status_code, 200)
        data = r_rec.json()
        self.assertTrue(data["stats"]["is_watertight"])
        self.assertGreater(data["mesh"]["triangle_count"], 500)

        # Download STL, 3MF, OBJ via HTTP
        for fmt in ("stl", "3mf", "obj", "stl_ascii", "ply"):
            dl = client.get(f"/api/projects/{pid}/download/{fmt}?scale=1.0&name=test_pieza")
            self.assertEqual(dl.status_code, 200)
            self.assertGreater(len(dl.content), 200)


if __name__ == "__main__":
    unittest.main()
