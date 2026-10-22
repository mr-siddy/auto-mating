"""Stage 4: the selection descriptor — complement, pose-invariant pairwise relations, symmetries,
anchor choice (design 5)."""
from __future__ import annotations

import math

import numpy as np

from automate.config import Bands
from automate.geometry import line_distance
from automate.model import ANALYTIC, Relation, Surface

AXIAL = ("cylinder", "cone")


class SelectionError(ValueError):
    pass


def _skew_distance(p1, a1, p2, a2) -> float:
    return line_distance(p1, a1, p2, a2)


def relation(a: Surface, b: Surface, bands: Bands) -> Relation:
    """Pose-invariant relation of the ORDERED pair (a, b)."""
    ta, tb = a.stype, b.stype
    par = math.cos(bands.ang_tol)
    perp = math.sin(bands.ang_tol)
    if ta == "plane" and tb == "plane":
        c = float(a.direction @ b.direction)
        d = float(a.direction @ (b.point - a.point)) if abs(c) >= par else None
        return Relation("plane-plane", c, d)
    if "plane" in (ta, tb) and (ta in AXIAL or tb in AXIAL):
        p, x = (a, b) if ta == "plane" else (b, a)
        c = float(abs(p.direction @ x.direction))
        d = float(p.direction @ (x.point - p.point)) if c <= perp else None
        return Relation("axis-plane", c, d)
    if ta in AXIAL and tb in AXIAL:
        c = float(abs(a.direction @ b.direction))
        d = _skew_distance(a.point, a.direction, b.point, b.direction)
        apex = None
        if ta == "cone" and tb == "cone" and c >= par and d <= bands.lin_tol + 2 * bands.g_max:
            apex = float(a.direction @ (b.point - a.point))
        return Relation("axis-axis", c, float(d), apex)
    if "sphere" in (ta, tb):
        s, o = (a, b) if ta == "sphere" else (b, a)
        if o.stype == "plane":
            return Relation("sphere-plane", 1.0, float(o.direction @ (s.point - o.point)))
        if o.stype in AXIAL:
            return Relation("sphere-axis", 1.0, line_distance(o.point, o.direction, s.point, o.direction))
        return Relation("sphere-sphere", 1.0, float(np.linalg.norm(s.point - o.point)))
    return Relation(f"unsupported:{ta}-{tb}", 0.0, None)


def _angle(c: float, signed: bool) -> float:
    return math.acos(max(-1.0, min(1.0, c if signed else abs(c))))


def relations_consistent(r_sel: Relation, r_tgt: Relation, bands: Bands) -> bool:
    if r_sel.kind != r_tgt.kind or r_sel.kind.startswith("unsupported"):
        return False
    signed = r_sel.kind == "plane-plane"
    if abs(_angle(r_sel.cos, signed) - _angle(r_tgt.cos, signed)) > bands.ang_tol:
        return False
    if (r_sel.dist is None) != (r_tgt.dist is None):
        return False
    tol = 2 * max(bands.g_max, bands.i_max) + bands.lin_tol
    if r_sel.dist is not None and abs(r_sel.dist - r_tgt.dist) > tol:
        return False
    if r_sel.apex is not None and r_tgt.apex is not None and abs(r_sel.apex - r_tgt.apex) > tol:
        return False
    return True


def node_gap(sel: Surface, tgt: Surface) -> float | None:
    """Radial gap of a COMPLEMENTED selected node against a target (positive = clearance)."""
    if sel.stype in ("cylinder", "sphere"):
        return float(-sel.convexity * (tgt.size - sel.size))
    return None


def node_compatible(sel: Surface, tgt: Surface, bands: Bands) -> bool:
    if sel.stype != tgt.stype or sel.stype not in ANALYTIC or sel.convexity != tgt.convexity:
        return False
    if sel.stype == "cone":
        return abs(sel.size - tgt.size) <= bands.ang_tol
    g = node_gap(sel, tgt)
    return g is None or -bands.i_max <= g <= bands.g_max
