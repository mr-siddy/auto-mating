"""Stage 4: the selection descriptor — complement, pose-invariant pairwise relations, symmetries,
anchor choice (design 5)."""
from __future__ import annotations

import math
from typing import Callable

import numpy as np

from automate.config import Bands, Config
from automate.geometry import complement_lf, line_distance
from automate.model import ANALYTIC, Descriptor, Instance, LogicalFace, Relation, Surface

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


def _same_node(a: Surface, b: Surface, bands: Bands) -> bool:
    """Exact (self) equivalence of two selection nodes, used for symmetries."""
    if a.stype != b.stype or a.convexity != b.convexity:
        return False
    if a.size is None or b.size is None:
        return a.size is None and b.size is None
    return abs(a.size - b.size) <= (bands.ang_tol if a.stype == "cone" else bands.lin_tol)


def find_symmetries(nodes: list[LogicalFace], bands: Bands, cap: int = 5000) -> list[tuple[int, ...]]:
    """Permutations of nodes that preserve every node type/size and every pairwise relation."""
    n = len(nodes)
    surf = [x.surface for x in nodes]
    rel = {(i, j): relation(surf[i], surf[j], bands) for i in range(n) for j in range(n) if i != j}
    out: list[tuple[int, ...]] = []

    def extend(perm: list[int]) -> None:
        if len(out) >= cap:
            return
        k = len(perm)
        if k == n:
            out.append(tuple(perm))
            return
        for c in range(n):
            if c in perm or not _same_node(surf[k], surf[c], bands):
                continue
            if all(relations_consistent(rel[(i, k)], rel[(perm[i], c)], bands)
                   and relations_consistent(rel[(k, i)], rel[(c, perm[i])], bands) for i in range(k)):
                extend(perm + [c])

    extend([])
    return out


def selection_size(selected: list[LogicalFace]) -> float:
    """L: bounding-box diagonal of the selected faces (mesh vertices, else samples)."""
    V = np.vstack([l.verts if len(l.verts) else l.samples for l in selected])
    return float(np.linalg.norm(V.max(axis=0) - V.min(axis=0)))


def fixes_rotation(a: Surface, b: Surface, bands: Bands) -> bool:
    """True if the two directions are not parallel, so together they fix the rotation."""
    if a.direction is None or b.direction is None:
        return False
    return abs(float(a.direction @ b.direction)) < math.cos(bands.ang_tol)


def build_descriptor(part: Instance, face_ids: list[int], cfg: Config) -> Descriptor:
    if not face_ids:
        raise SelectionError("no faces selected")
    bad = [f for f in face_ids if f not in part.face_to_lid]
    if bad:
        raise SelectionError(f"face ids not in part (0..{len(part.face_to_lid) - 1}): {bad}")
    lids = sorted({part.face_to_lid[f] for f in face_ids})
    chosen = [part.logical[l] for l in lids]
    supported = [l for l in chosen if l.surface.stype in ANALYTIC]
    skipped = sorted(f for l in chosen if l.surface.stype not in ANALYTIC for f in l.members if f in face_ids)
    if not supported:
        raise SelectionError(f"no supported faces selected (planes, cylinders, cones, spheres); skipped {skipped}")
    L = selection_size(supported)
    bands = cfg.bands(L, part.model_tol)
    nodes = [complement_lf(l) for l in supported]
    surf = [x.surface for x in nodes]
    rels = {(i, j): relation(surf[i], surf[j], bands)
            for i in range(len(nodes)) for j in range(len(nodes)) if i != j}
    rotation_fixable = any(fixes_rotation(surf[i], surf[j], bands)
                           for i in range(len(nodes)) for j in range(i + 1, len(nodes)))
    degenerate = (len(nodes) == 1 and surf[0].stype == "plane") or (
        all(s.stype == "plane" for s in surf) and not rotation_fixable)
    return Descriptor(
        selected=supported, nodes=nodes,
        node_face_ids=[[f for f in l.members if f in face_ids] or list(l.members) for l in supported],
        relations=rels, symmetries=find_symmetries(nodes, bands), L=L, skipped_face_ids=skipped,
        degenerate=degenerate,
    )


def choose_anchor(desc: Descriptor, bands: Bands, count: Callable[[int, int], int]) -> tuple[int, ...]:
    """Most selective node pair, preferring pairs that fix rotation (design 5, step 5)."""
    n = len(desc.nodes)
    if n == 1:
        return (0,)
    pairs = [(i, j) for i in range(n) for j in range(i + 1, n)]
    fixing = [p for p in pairs if fixes_rotation(desc.nodes[p[0]].surface, desc.nodes[p[1]].surface, bands)]
    pool = fixing or pairs
    return min(pool, key=lambda p: (count(*p), p))
