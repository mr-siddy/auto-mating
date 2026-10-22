"""Stage 7: verification — analytic overlap, signed gaps, normal opposition, interference (design 7)."""
from __future__ import annotations

import math

import numpy as np
import shapely
from scipy.spatial import cKDTree
from shapely.geometry import Polygon

from automate import occ
from automate.config import Bands, Config
from automate.geometry import analytic_normals, perpendicular_basis, surface_distance, transform_points
from automate.model import FaceEvidence, Instance, LogicalFace, ReasonCode

N_BINS = 72                 # 5-degree angular bins for cylinder/cone overlap
_BIN = 2 * math.pi / N_BINS


# ---------------------------------------------------------------- overlap

def _plane_frame(lf: LogicalFace):
    n = lf.surface.direction
    u, v = perpendicular_basis(n)
    return lf.surface.point, u, v


def _polygon(lf: LogicalFace, origin, u, v):
    """Union of the face's triangles projected into the (origin, u, v) plane frame."""
    if len(lf.tris) == 0 or len(lf.verts) == 0:
        return Polygon()
    rel = lf.verts - origin
    xy = np.stack([rel @ u, rel @ v], axis=1)[lf.tris]                         # (m,3,2)
    e1, e2 = xy[:, 1] - xy[:, 0], xy[:, 2] - xy[:, 0]
    keep = np.abs(e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0]) > 2e-12           # drop degenerate triangles
    if not keep.any():
        return Polygon()
    return shapely.union_all(shapely.polygons(xy[keep]))


def plane_overlap(sel: LogicalFace, targets: list[LogicalFace]) -> float:
    """area(sel ∩ ∪targets) / area(sel), all projected into the first target's plane frame."""
    if not targets:
        return 0.0
    origin, u, v = _plane_frame(targets[0])
    sp = _polygon(sel, origin, u, v)
    if sp.is_empty or sp.area <= 0:
        return 0.0
    tp = shapely.union_all([_polygon(t, origin, u, v) for t in targets])
    return float(sp.intersection(tp).area / sp.area)


def _cyl_coords(pts: np.ndarray, point: np.ndarray, a: np.ndarray, e1: np.ndarray, e2: np.ndarray):
    w = pts - point
    t = w @ a
    phi = np.mod(np.arctan2(w @ e2, w @ e1), 2 * math.pi)
    return t, phi


def _bins_of_triangles(phis_tri: np.ndarray) -> np.ndarray:
    """Angular bins covered by triangles given their vertex angles (m,3); each triangle covers the
    shortest arc through its three angles (the complement of the largest gap)."""
    covered = np.zeros(N_BINS, dtype=bool)
    if len(phis_tri) == 0:
        return covered
    s = np.sort(phis_tri, axis=1)
    gaps = np.diff(np.concatenate([s, s[:, :1] + 2 * math.pi], axis=1), axis=1)    # (m,3)
    k = np.argmax(gaps, axis=1)                                                     # largest gap NOT covered
    rows = np.arange(len(s))
    start = s[rows, (k + 1) % 3]
    span = 2 * math.pi - gaps[rows, k]
    b0 = (start // _BIN).astype(int)
    nb = np.ceil(span / _BIN).astype(int) + 1
    q = np.arange(N_BINS + 1)
    mask = q[None, :] < nb[:, None]
    covered[((b0[:, None] + q[None, :]) % N_BINS)[mask]] = True
    return covered


def axial_overlap(sel: LogicalFace, targets: list[LogicalFace], lin_tol: float = 1e-3) -> float:
    """Cylinders/cones: covered fraction of the selected samples by (axial interval x angular bins)."""
    if not targets or len(sel.samples) == 0:
        return 0.0
    ref = targets[0].surface
    a = ref.direction
    e1, e2 = perpendicular_basis(a)
    ts, phis = _cyl_coords(sel.samples, ref.point, a, e1, e2)
    bins = (phis // _BIN).astype(int) % N_BINS
    covered = np.zeros(len(ts), dtype=bool)
    for tg in targets:
        if len(tg.verts) == 0:
            continue
        tv, pv = _cyl_coords(tg.verts, ref.point, a, e1, e2)
        t0, t1 = tv.min() - lin_tol, tv.max() + lin_tol
        cov = _bins_of_triangles(pv[tg.tris]) if len(tg.tris) else np.ones(N_BINS, bool)
        covered |= (ts >= t0) & (ts <= t1) & cov[bins]
    return float(sel.weights[covered].sum() / sel.weights.sum())


def sphere_overlap(sel: LogicalFace, targets: list[LogicalFace], max_angle: float = 0.15) -> float:
    """A selected sample is covered if its direction from the target centre is within `max_angle`
    of some target sample direction."""
    if not targets or len(sel.samples) == 0:
        return 0.0
    c = targets[0].surface.point
    tdirs = np.vstack([t.samples - c for t in targets])
    tdirs /= np.linalg.norm(tdirs, axis=1)[:, None]
    sdirs = (sel.samples - c) / np.linalg.norm(sel.samples - c, axis=1)[:, None]
    d, _ = cKDTree(tdirs).query(sdirs)
    covered = 2 * np.arcsin(np.clip(d / 2, 0, 1)) <= max_angle
    return float(sel.weights[covered].sum() / sel.weights.sum())


def overlap(sel: LogicalFace, targets: list[LogicalFace]) -> float:
    if sel.surface.stype == "plane":
        return plane_overlap(sel, targets)
    if sel.surface.stype in ("cylinder", "cone"):
        return axial_overlap(sel, targets)
    if sel.surface.stype == "sphere":
        return sphere_overlap(sel, targets)
    return 0.0


# ---------------------------------------------------------------- gaps, normals, reasons

def face_evidence(sel: LogicalFace, targets: list[LogicalFace], bands: Bands) -> FaceEvidence:
    """Signed gap per selected sample to the nearest (by |distance|) target surface, + = clearance;
    normal opposition = weighted mean of -(n_sel . n_tgt); overlap by surface type."""
    x, w = sel.samples, sel.weights
    D = np.stack([surface_distance(t.surface, x) for t in targets], axis=1)        # (k, n_targets)
    pick = np.argmin(np.abs(D), axis=1)
    gaps = D[np.arange(len(x)), pick]
    nt = np.zeros_like(x)
    for k, t in enumerate(targets):
        m = pick == k
        if m.any():
            nt[m] = analytic_normals(t.surface, x[m])
    opp = -(sel.normals * nt).sum(axis=1)
    W = w.sum()
    mean = float((gaps * w).sum() / W)
    std = float(math.sqrt(max(((gaps - mean) ** 2 * w).sum() / W, 0.0)))
    return FaceEvidence(overlap=overlap(sel, targets), gap_mean=mean, gap_std=std, gap_min=float(gaps.min()),
                        gap_max=float(gaps.max()), normal_opposition=float((opp * w).sum() / W))


def evaluate_contacts(selected_world: list[LogicalFace], targets_per_node: list[list[LogicalFace]],
                      bands: Bands) -> tuple[dict[int, FaceEvidence], ReasonCode | None, dict]:
    """Evidence per node and the first failing check: GAP_OUT_OF_BAND (gap_max > g_max),
    INTERFERENCE (gap_min < -i_max), NORMALS_NOT_OPPOSED (opposition < cos(2 ang_tol)),
    LOW_OVERLAP (overlap < overlap_min)."""
    ev = {k: face_evidence(s, t, bands) for k, (s, t) in enumerate(zip(selected_world, targets_per_node))}
    if not ev:
        return ev, None, {}
    gmax = max(e.gap_max for e in ev.values())
    gmin = min(e.gap_min for e in ev.values())
    if gmax > bands.g_max:
        return ev, ReasonCode.GAP_OUT_OF_BAND, {"gap_max": gmax, "g_max": bands.g_max}
    if gmin < -bands.i_max:
        return ev, ReasonCode.INTERFERENCE, {"gap_min": gmin, "i_max": bands.i_max}
    opp = min(e.normal_opposition for e in ev.values())
    if opp < math.cos(2 * bands.ang_tol):
        return ev, ReasonCode.NORMALS_NOT_OPPOSED, {"normal_opposition": opp,
                                                    "min_opposition": math.cos(2 * bands.ang_tol)}
    ov = min(e.overlap for e in ev.values())
    if ov < bands.overlap_min:
        return ev, ReasonCode.LOW_OVERLAP, {"overlap": ov, "overlap_min": bands.overlap_min}
    return ev, None, {}
