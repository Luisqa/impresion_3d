"""Exporters for common 3D printing formats: STL, 3MF, OBJ, PLY."""

from __future__ import annotations

import io
import zipfile
from typing import Tuple

import numpy as np
import trimesh


SUPPORTED_FORMATS = {
    "stl": ("modelo.stl", "application/sla"),
    "stl_ascii": ("modelo_ascii.stl", "text/plain"),
    "3mf": ("modelo.3mf", "application/vnd.ms-package.3dmanufacturing-3dmodel+xml"),
    "obj": ("modelo.obj", "text/plain"),
    "ply": ("modelo.ply", "application/octet-stream"),
}


def _scaled_mesh(mesh: trimesh.Trimesh, scale_factor: float = 1.0) -> trimesh.Trimesh:
    if abs(scale_factor - 1.0) < 1e-6:
        return mesh
    m = mesh.copy()
    m.apply_scale(float(scale_factor))
    # Keep bottom on Z=0 print bed
    z_min = float(m.bounds[0, 2])
    m.apply_translation([0.0, 0.0, -z_min])
    return m


def export_3mf_bytes(mesh: trimesh.Trimesh, title: str = "Modelo Reconstruido") -> bytes:
    """Create a 3MF Core Spec compliant archive in millimeter units."""
    verts = np.asarray(mesh.vertices, dtype=np.float64)
    faces = np.asarray(mesh.faces, dtype=np.int64)

    content_types_xml = (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">\n'
        '  <Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>\n'
        '  <Default Extension="model" ContentType="application/vnd.ms-package.3dmanufacturing-3dmodel+xml"/>\n'
        '</Types>\n'
    )

    rels_xml = (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">\n'
        '  <Relationship Target="/3D/3dmodel.model" Id="rel0" '
        'Type="http://schemas.microsoft.com/3dmanufacturing/2013/01/3dmodel"/>\n'
        '</Relationships>\n'
    )

    vert_lines = [
        f'          <vertex x="{v[0]:.4f}" y="{v[1]:.4f}" z="{v[2]:.4f}" />'
        for v in verts
    ]
    tri_lines = [
        f'          <triangle v1="{f[0]}" v2="{f[1]}" v3="{f[2]}" />'
        for f in faces
    ]

    safe_title = (
        title.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
    )

    model_xml = (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<model unit="millimeter" xml:lang="es-ES" '
        'xmlns="http://schemas.microsoft.com/3dmanufacturing/core/2015/02">\n'
        f'  <metadata name="Title">{safe_title}</metadata>\n'
        '  <metadata name="Application">Impresion3D Tapete</metadata>\n'
        '  <resources>\n'
        '    <object id="1" type="model">\n'
        '      <mesh>\n'
        '        <vertices>\n'
        + "\n".join(vert_lines)
        + "\n        </vertices>\n"
        '        <triangles>\n'
        + "\n".join(tri_lines)
        + "\n        </triangles>\n"
        '      </mesh>\n'
        '    </object>\n'
        '  </resources>\n'
        '  <build>\n'
        '    <item objectid="1" />\n'
        '  </build>\n'
        '</model>\n'
    )

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("[Content_Types].xml", content_types_xml.encode("utf-8"))
        zf.writestr("_rels/.rels", rels_xml.encode("utf-8"))
        zf.writestr("3D/3dmodel.model", model_xml.encode("utf-8"))
    return buf.getvalue()


def export_mesh(
    mesh: trimesh.Trimesh,
    fmt: str,
    scale_factor: float = 1.0,
    name: str = "modelo_3d",
) -> Tuple[bytes, str, str]:
    """Export mesh to bytes in the requested 3D printing format.

    Returns: (file_bytes, filename, media_type)
    """
    fmt_key = fmt.lower().strip()
    if fmt_key not in SUPPORTED_FORMATS:
        raise ValueError(f"Formato no soportado: {fmt}. Usa stl, stl_ascii, 3mf, obj o ply.")

    m = _scaled_mesh(mesh, scale_factor)
    safe_base = "".join(c if c.isalnum() or c in "-_" else "_" for c in name).strip("_") or "modelo_3d"

    if fmt_key == "stl":
        data = m.export(file_type="stl")
        return bytes(data), f"{safe_base}.stl", SUPPORTED_FORMATS["stl"][1]
    if fmt_key == "stl_ascii":
        data = m.export(file_type="stl_ascii")
        raw = data.encode("utf-8") if isinstance(data, str) else bytes(data)
        return raw, f"{safe_base}_ascii.stl", SUPPORTED_FORMATS["stl_ascii"][1]
    if fmt_key == "3mf":
        data = export_3mf_bytes(m, title=safe_base)
        return data, f"{safe_base}.3mf", SUPPORTED_FORMATS["3mf"][1]
    if fmt_key == "obj":
        obj_text = m.export(file_type="obj")
        header = "# Exportado por Impresion3D Tapete - Unidades: milimetros (mm)\n"
        raw = (header + obj_text).encode("utf-8") if isinstance(obj_text, str) else bytes(obj_text)
        return raw, f"{safe_base}.obj", SUPPORTED_FORMATS["obj"][1]
    if fmt_key == "ply":
        data = m.export(file_type="ply")
        raw = data.encode("utf-8") if isinstance(data, str) else bytes(data)
        return raw, f"{safe_base}.ply", SUPPORTED_FORMATS["ply"][1]

    raise ValueError(f"Formato no manejado: {fmt}")
