"""Procedural colored geometry built directly with Panda3D Geom objects.

Building geometry this way avoids any dependency on external model files and
needs no graphics context, only the CPU side of Panda3D. Each primitive
carries a flat vertex color so the segmentation pass can render a category in
a single unique color with no lighting. Z is up to match the arena
convention.
"""

from __future__ import annotations

from panda3d.core import (
    Geom,
    GeomNode,
    GeomTriangles,
    GeomVertexData,
    GeomVertexFormat,
    GeomVertexWriter,
    LColor,
)


def _make_geom_node(name: str, vertices, faces, color: LColor) -> GeomNode:
    """Assemble a GeomNode from vertex positions and triangle indices."""
    fmt = GeomVertexFormat.getV3n3c4()
    vdata = GeomVertexData(name, fmt, Geom.UHStatic)
    vdata.setNumRows(len(vertices))

    vwriter = GeomVertexWriter(vdata, "vertex")
    nwriter = GeomVertexWriter(vdata, "normal")
    cwriter = GeomVertexWriter(vdata, "color")
    for (px, py, pz, nx, ny, nz) in vertices:
        vwriter.addData3(px, py, pz)
        nwriter.addData3(nx, ny, nz)
        cwriter.addData4(color)

    tris = GeomTriangles(Geom.UHStatic)
    for (a, b, c) in faces:
        tris.addVertices(a, b, c)

    geom = Geom(vdata)
    geom.addPrimitive(tris)
    node = GeomNode(name)
    node.addGeom(geom)
    return node


def make_box(name: str, sx: float, sy: float, sz: float, color: LColor) -> GeomNode:
    """Axis aligned box centered on the origin with full extents sx, sy, sz."""
    hx, hy, hz = sx / 2.0, sy / 2.0, sz / 2.0
    # Eight corners.
    corners = [
        (-hx, -hy, -hz),
        (hx, -hy, -hz),
        (hx, hy, -hz),
        (-hx, hy, -hz),
        (-hx, -hy, hz),
        (hx, -hy, hz),
        (hx, hy, hz),
        (-hx, hy, hz),
    ]
    # Six faces, each as four corner indices and an outward normal.
    faces_def = [
        ((0, 1, 2, 3), (0, 0, -1)),
        ((4, 7, 6, 5), (0, 0, 1)),
        ((0, 4, 5, 1), (0, -1, 0)),
        ((2, 6, 7, 3), (0, 1, 0)),
        ((1, 5, 6, 2), (1, 0, 0)),
        ((0, 3, 7, 4), (-1, 0, 0)),
    ]
    vertices = []
    faces = []
    idx = 0
    for (quad, normal) in faces_def:
        for ci in quad:
            cx, cy, cz = corners[ci]
            vertices.append((cx, cy, cz, normal[0], normal[1], normal[2]))
        faces.append((idx, idx + 1, idx + 2))
        faces.append((idx, idx + 2, idx + 3))
        idx += 4
    return _make_geom_node(name, vertices, faces, color)


def make_quad(name: str, sx: float, sy: float, color: LColor) -> GeomNode:
    """Flat quad in the XY plane centered on the origin, normal pointing up."""
    hx, hy = sx / 2.0, sy / 2.0
    vertices = [
        (-hx, -hy, 0.0, 0.0, 0.0, 1.0),
        (hx, -hy, 0.0, 0.0, 0.0, 1.0),
        (hx, hy, 0.0, 0.0, 0.0, 1.0),
        (-hx, hy, 0.0, 0.0, 0.0, 1.0),
    ]
    faces = [(0, 1, 2), (0, 2, 3)]
    return _make_geom_node(name, vertices, faces, color)
