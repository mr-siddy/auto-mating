"""Stages 2–3: featurise faces (type, params, outward normals, convexity, mesh, samples) and merge
edge-adjacent faces lying on the same analytic surface into logical faces."""
from __future__ import annotations

import math

import numpy as np

from automate import occ
from automate.config import Config
from automate.geometry import analytic_normals, line_distance, unit
from automate.model import ANALYTIC, FaceFeature, LogicalFace, Surface


def make_surface(stype: str, prm: dict, P: np.ndarray, N: np.ndarray, centroid: np.ndarray) -> Surface:
    """Build a Surface from occ.face_surface params plus a point P on the face with outward normal N."""
    P, N, centroid = (np.asarray(x, dtype=float) for x in (P, N, centroid))
    if stype == "plane":
        n = unit(prm["normal"])
        if n @ N < 0:
            n = -n
        return Surface("plane", np.asarray(prm["point"], float), n, None, 0)
    if stype in ("cylinder", "cone"):
        origin = np.asarray(prm["apex"] if stype == "cone" else prm["point"], float)
        a = unit(prm["axis"])
        if stype == "cone" and (centroid - origin) @ a < 0:
            a = -a
        foot = origin + a * ((P - origin) @ a)
        cvx = 1 if N @ (P - foot) >= 0 else -1
        size = float(prm["half_angle"] if stype == "cone" else prm["radius"])
        return Surface(stype, origin, a, size, cvx)
    if stype == "sphere":
        c = np.asarray(prm["center"], float)
        return Surface("sphere", c, None, float(prm["radius"]), 1 if N @ (P - c) >= 0 else -1)
    return Surface(stype, centroid, None, None, 0)


def same_surface(a: Surface, b: Surface, lin_tol: float, ang_tol_rad: float) -> bool:
    if a.stype != b.stype or a.stype not in ANALYTIC or a.convexity != b.convexity:
        return False
    cos_tol = math.cos(ang_tol_rad)
    if a.stype == "plane":
        return a.direction @ b.direction >= cos_tol and abs(a.direction @ (b.point - a.point)) <= lin_tol
    if a.stype == "cylinder":
        return (abs(a.direction @ b.direction) >= cos_tol
                and line_distance(a.point, a.direction, b.point, b.direction) <= lin_tol
                and abs(a.size - b.size) <= lin_tol)
    if a.stype == "cone":
        return (a.direction @ b.direction >= cos_tol and np.linalg.norm(a.point - b.point) <= lin_tol
                and abs(a.size - b.size) <= ang_tol_rad)
    return np.linalg.norm(a.point - b.point) <= lin_tol and abs(a.size - b.size) <= lin_tol
