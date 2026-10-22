"""Pure-numpy geometry on analytic surfaces and logical faces. No OCP imports."""
from __future__ import annotations

from dataclasses import replace

import numpy as np

from automate.model import LogicalFace, Surface


def unit(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, dtype=float)
    n = np.linalg.norm(v)
    return v / n if n > 0 else v


def make_T(R: np.ndarray, p: np.ndarray) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = p
    return T


def transform_points(T: np.ndarray, pts: np.ndarray) -> np.ndarray:
    pts = np.atleast_2d(np.asarray(pts, dtype=float))
    return pts @ T[:3, :3].T + T[:3, 3]


def transform_dirs(T: np.ndarray, dirs: np.ndarray) -> np.ndarray:
    return np.atleast_2d(np.asarray(dirs, dtype=float)) @ T[:3, :3].T


def rotation_about(axis: np.ndarray, angle: float) -> np.ndarray:
    """Rodrigues rotation matrix."""
    k = unit(axis)
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(angle) * K + (1 - np.cos(angle)) * K @ K


def perpendicular_basis(a: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Two unit vectors orthogonal to `a` and to each other (deterministic)."""
    a = unit(a)
    helper = np.array([1.0, 0, 0]) if abs(a[0]) < 0.9 else np.array([0, 1.0, 0])
    e1 = unit(np.cross(a, helper))
    return e1, np.cross(a, e1)


def line_distance(p1: np.ndarray, a1: np.ndarray, p2: np.ndarray, a2: np.ndarray) -> float:
    """Distance between two infinite lines (parallel-aware)."""
    a1, a2 = unit(a1), unit(a2)
    w = np.asarray(p2, float) - np.asarray(p1, float)
    c = np.cross(a1, a2)
    if np.linalg.norm(c) < 1e-9:
        return float(np.linalg.norm(w - a1 * (w @ a1)))
    return float(abs(w @ c) / np.linalg.norm(c))


def _radial(s: Surface, pts: np.ndarray):
    a = s.direction
    w = pts - s.point
    t = w @ a
    r = w - np.outer(t, a)
    rho = np.linalg.norm(r, axis=1)
    rhat = r / np.where(rho > 1e-12, rho, 1.0)[:, None]
    return t, rho, rhat


def surface_distance(s: Surface, pts: np.ndarray) -> np.ndarray:
    """Signed distance of points to the surface, positive on the OUTWARD-normal side
    (i.e. outside the material the surface bounds)."""
    pts = np.atleast_2d(np.asarray(pts, dtype=float))
    if s.stype == "plane":
        return (pts - s.point) @ s.direction
    if s.stype == "cylinder":
        _, rho, _ = _radial(s, pts)
        return s.convexity * (rho - s.size)
    if s.stype == "cone":
        t, rho, _ = _radial(s, pts)
        return s.convexity * (rho * np.cos(s.size) - t * np.sin(s.size))
    if s.stype == "sphere":
        return s.convexity * (np.linalg.norm(pts - s.point, axis=1) - s.size)
    raise ValueError(f"no analytic distance for {s.stype}")


def analytic_normals(s: Surface, pts: np.ndarray) -> np.ndarray:
    """Outward unit normals of the surface at (or near) the given points."""
    pts = np.atleast_2d(np.asarray(pts, dtype=float))
    if s.stype == "plane":
        return np.tile(s.direction, (len(pts), 1))
    if s.stype == "cylinder":
        _, _, rhat = _radial(s, pts)
        return s.convexity * rhat
    if s.stype == "cone":
        _, _, rhat = _radial(s, pts)
        return s.convexity * (rhat * np.cos(s.size) - np.outer(np.ones(len(pts)), s.direction) * np.sin(s.size))
    if s.stype == "sphere":
        d = pts - s.point
        return s.convexity * d / np.linalg.norm(d, axis=1)[:, None]
    raise ValueError(f"no analytic normal for {s.stype}")


def project_to_surface(s: Surface, pts: np.ndarray) -> np.ndarray:
    pts = np.atleast_2d(np.asarray(pts, dtype=float))
    return pts - surface_distance(s, pts)[:, None] * analytic_normals(s, pts)


def transform_surface(s: Surface, T: np.ndarray) -> Surface:
    point = transform_points(T, s.point)[0]
    direction = None if s.direction is None else unit(transform_dirs(T, s.direction)[0])
    return Surface(s.stype, point, direction, s.size, s.convexity)


def complement_surface(s: Surface) -> Surface:
    """The surface a mating counterpart must have: flipped normal / inverted convexity."""
    if s.stype == "plane":
        return Surface("plane", s.point, -s.direction, None, 0)
    return Surface(s.stype, s.point, s.direction, s.size, -s.convexity)


def _bbox(verts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    if len(verts) == 0:
        return np.zeros(3), np.zeros(3)
    return verts.min(axis=0), verts.max(axis=0)


def transform_lf(lf: LogicalFace, T: np.ndarray) -> LogicalFace:
    verts = transform_points(T, lf.verts) if len(lf.verts) else lf.verts
    lo, hi = _bbox(verts)
    return replace(
        lf,
        surface=transform_surface(lf.surface, T),
        verts=verts,
        samples=transform_points(T, lf.samples),
        normals=transform_dirs(T, lf.normals),
        lo=lo,
        hi=hi,
    )


def complement_lf(lf: LogicalFace) -> LogicalFace:
    return replace(
        lf,
        surface=complement_surface(lf.surface),
        tris=lf.tris[:, [0, 2, 1]] if len(lf.tris) else lf.tris,
        normals=-lf.normals,
    )
