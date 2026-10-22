"""Helpers for pure tests: build LogicalFace objects without OCCT."""
from __future__ import annotations

import numpy as np

from automate.geometry import analytic_normals, perpendicular_basis, unit
from automate.model import LogicalFace, Surface


def plane_patch(point, normal, size_u: float, size_v: float, u_dir=None, lid: int = 0, members=(0,)) -> LogicalFace:
    """Rectangular planar patch centred at `point`, outward normal `normal`."""
    n = unit(np.asarray(normal, float))
    p = np.asarray(point, float)
    if u_dir is None:
        u, v = perpendicular_basis(n)
    else:
        u = unit(np.asarray(u_dir, float) - n * (np.asarray(u_dir, float) @ n))
        v = np.cross(n, u)
    corners = np.array([p + su * size_u / 2 * u + sv * size_v / 2 * v for su, sv in [(-1, -1), (1, -1), (1, 1), (-1, 1)]])
    tris = np.array([[0, 1, 2], [0, 2, 3]])
    if np.cross(corners[1] - corners[0], corners[2] - corners[0]) @ n < 0:
        tris = tris[:, [0, 2, 1]]
    g = np.linspace(-0.45, 0.45, 8)
    samples = np.array([p + a * size_u * u + b * size_v * v for a in g for b in g])
    s = Surface("plane", p, n, None, 0)
    return _lf(s, corners, tris, samples, size_u * size_v, lid, members)


def cylinder_patch(point, axis, radius: float, length: float, convexity: int, lid: int = 0, members=(0,),
                   phi0: float = 0.0, phi1: float = 2 * np.pi) -> LogicalFace:
    a = unit(np.asarray(axis, float))
    p = np.asarray(point, float)
    e1, e2 = perpendicular_basis(a)
    phis = np.linspace(phi0, phi1, 25)
    ts = np.linspace(-length / 2, length / 2, 9)
    ring = [p + t * a + radius * (np.cos(f) * e1 + np.sin(f) * e2) for t in ts for f in phis]
    verts = np.array(ring)
    tris = []
    nf = len(phis)
    for i in range(len(ts) - 1):
        for j in range(nf - 1):
            k = i * nf + j
            tris += [[k, k + 1, k + nf + 1], [k, k + nf + 1, k + nf]]
    tris = np.array(tris)
    s = Surface("cylinder", p, a, float(radius), int(convexity))
    area = radius * (phi1 - phi0) * length
    lf = _lf(s, verts, tris, verts, area, lid, members)
    # orient triangles outward
    c = verts[tris].mean(axis=1)
    tn = np.cross(verts[tris[:, 1]] - verts[tris[:, 0]], verts[tris[:, 2]] - verts[tris[:, 0]])
    flip = (tn * analytic_normals(s, c)).sum(axis=1) < 0
    tris[flip] = tris[flip][:, [0, 2, 1]]
    return lf


def sphere_patch(center, radius: float, convexity: int, lid: int = 0, members=(0,)) -> LogicalFace:
    c = np.asarray(center, float)
    th, ph = np.meshgrid(np.linspace(0.1, np.pi - 0.1, 10), np.linspace(0, 2 * np.pi, 20))
    pts = np.stack([np.sin(th) * np.cos(ph), np.sin(th) * np.sin(ph), np.cos(th)], -1).reshape(-1, 3) * radius + c
    s = Surface("sphere", c, None, float(radius), int(convexity))
    return _lf(s, pts, np.zeros((0, 3), int), pts, 4 * np.pi * radius**2, lid, members)


def _lf(s: Surface, verts, tris, samples, area, lid, members) -> LogicalFace:
    samples = np.asarray(samples, float)
    w = np.full(len(samples), area / len(samples))
    return LogicalFace(
        lid=lid, members=tuple(members), surface=s, area=float(area), verts=np.asarray(verts, float),
        tris=np.asarray(tris, int), samples=samples, weights=w, normals=analytic_normals(s, samples),
        lo=np.asarray(verts, float).min(axis=0), hi=np.asarray(verts, float).max(axis=0),
    )


def lf_from_surface(s: Surface, lid: int = 0) -> LogicalFace:
    if s.stype == "plane":
        lf = plane_patch(s.point, s.direction, 4.0, 4.0, lid=lid)
        return lf
    if s.stype == "cylinder":
        return cylinder_patch(s.point, s.direction, s.size, 4.0, s.convexity, lid=lid)
    if s.stype == "sphere":
        return sphere_patch(s.point, s.size, s.convexity, lid=lid)
    raise ValueError(s.stype)


def square_peg(width: float = 7.8, height: float = 13.0, z0: float = 0.0, spin: float = 0.0) -> list[LogicalFace]:
    """Four outward-facing flats of a square peg along +z (like the lathe key tip)."""
    out = []
    for k in range(4):
        ang = spin + k * np.pi / 2
        n = np.array([np.cos(ang), np.sin(ang), 0.0])
        out.append(plane_patch(n * width / 2 + np.array([0, 0, z0 + height / 2]), n, height, width * 0.8,
                               u_dir=np.array([0, 0, 1.0]), lid=k, members=(k,)))
    return out


def square_socket(width: float = 8.2, depth: float = 11.0, center=(0, 0, 0), spin: float = 0.0,
                  lid0: int = 0) -> list[LogicalFace]:
    """Four inward-facing walls of a square socket opening towards +z, floor at center z."""
    c = np.asarray(center, float)
    out = []
    for k in range(4):
        ang = spin + k * np.pi / 2
        d = np.array([np.cos(ang), np.sin(ang), 0.0])
        out.append(plane_patch(c + d * width / 2 + np.array([0, 0, depth / 2]), -d, depth, width * 0.8,
                               u_dir=np.array([0, 0, 1.0]), lid=lid0 + k, members=(lid0 + k,)))
    return out
