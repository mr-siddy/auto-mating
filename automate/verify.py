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
_CLASSIFY_BATCH = 16        # probes classified per OCCT batch while searching the deepest one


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


# ---------------------------------------------------------------- interference (solids)

def _point_triangle_distance(p: np.ndarray, a: np.ndarray, b: np.ndarray, c: np.ndarray) -> np.ndarray:
    """Exact distance from points p (n,3) to triangles (a,b,c) (n,3 each), row-wise (Ericson 5.1.5)."""
    ab, ac, ap = b - a, c - a, p - a
    d1, d2 = (ab * ap).sum(1), (ac * ap).sum(1)
    bp = p - b
    d3, d4 = (ab * bp).sum(1), (ac * bp).sum(1)
    cp = p - c
    d5, d6 = (ab * cp).sum(1), (ac * cp).sum(1)
    va = d3 * d6 - d5 * d4
    vb = d5 * d2 - d1 * d6
    vc = d1 * d4 - d3 * d2
    with np.errstate(divide="ignore", invalid="ignore"):
        denom = va + vb + vc
        v = np.where(denom != 0, vb / denom, 0.0)
        w = np.where(denom != 0, vc / denom, 0.0)
        q = a + ab * v[:, None] + ac * w[:, None]                                   # interior
        # edges
        t_ab = np.where(d1 - d3 != 0, d1 / (d1 - d3), 0.0)
        t_ac = np.where(d2 - d6 != 0, d2 / (d2 - d6), 0.0)
        t_bc = np.where((d4 - d3) + (d5 - d6) != 0, (d4 - d3) / ((d4 - d3) + (d5 - d6)), 0.0)
    e_bc = (va <= 0) & (d4 - d3 >= 0) & (d5 - d6 >= 0)
    q = np.where(e_bc[:, None], b + (c - b) * t_bc[:, None], q)
    e_ac = (vb <= 0) & (d2 >= 0) & (d6 <= 0)
    q = np.where(e_ac[:, None], a + ac * t_ac[:, None], q)
    e_ab = (vc <= 0) & (d1 >= 0) & (d3 <= 0)
    q = np.where(e_ab[:, None], a + ab * t_ab[:, None], q)
    # vertices (checked last so they take precedence)
    q = np.where(((d6 >= 0) & (d5 <= d6))[:, None], c, q)
    q = np.where(((d3 >= 0) & (d4 <= d3))[:, None], b, q)
    q = np.where(((d1 <= 0) & (d2 <= 0))[:, None], a, q)
    return np.linalg.norm(p - q, axis=1)


class _MeshDistance:
    """Unsigned distance from points to a triangle mesh (exact on the mesh), pruned with KD-trees."""

    def __init__(self, verts: np.ndarray, tris: np.ndarray) -> None:
        self.A, self.Bv, self.C = verts[tris[:, 0]], verts[tris[:, 1]], verts[tris[:, 2]]
        self.cen = cen = (self.A + self.Bv + self.C) / 3
        self.rad = np.max(np.stack([np.linalg.norm(x - cen, axis=1) for x in (self.A, self.Bv, self.C)]), axis=0)
        self.rmax = float(self.rad.max()) if len(self.rad) else 0.0
        self.ctree = cKDTree(cen)
        self.vtree = cKDTree(verts)

    def __call__(self, pts: np.ndarray) -> np.ndarray:
        ub, _ = self.vtree.query(pts)                      # nearest mesh vertex bounds the distance from above
        lists = self.ctree.query_ball_point(pts, ub + self.rmax)
        counts = np.array([len(c) for c in lists], dtype=int)
        out = ub.astype(float).copy()
        if counts.sum() == 0:
            return out
        tri = np.concatenate([np.asarray(c, dtype=int) for c in lists if len(c)])
        pid = np.repeat(np.arange(len(pts)), counts)
        lb = np.linalg.norm(pts[pid] - self.cen[tri], axis=1) - self.rad[tri]     # per-triangle lower bound
        keep = lb <= ub[pid]
        tri, pid = tri[keep], pid[keep]
        d = _point_triangle_distance(pts[pid], self.A[tri], self.Bv[tri], self.C[tri])
        np.minimum.at(out, pid, d)
        return out


class InterferenceChecker:
    """Exact interference of the moved selected part against target instances' solids.

    check(T, ids): bounding boxes first, then the OCCT common volume. A volume above
    common_volume_rel * part.volume triggers probing: part mesh vertices + face samples moved by T
    that lie inside a target give depth = max distance to that target's boundary; fail if > i_max.
    Sheet targets are skipped and reported as unverified.

    Empty-boolean guard: BRepAlgoAPI_Common occasionally returns an empty result (IsDone, volume 0)
    for a deeply interfering pose (measured on the lathe: the flipped key ~1.4 mm into a pinion, volume
    0 at one position and ~3700-3900 mm3 at its 0.85 mm neighbours). So a negligible volume is
    confirmed by a second boolean at the pose translated by lin_tol, unless the two bounding boxes
    overlap too thinly to hide a penetration deeper than i_max. If the second volume is not negligible,
    the depth is measured by probing at T itself (the point classifier does not use the boolean), so a
    genuine touching contact that the nudge pushes into still passes.
    """

    def __init__(self, part: Instance, instances: dict[str, Instance], cfg: Config, bands: Bands,
                 max_probes: int = 1500) -> None:
        self.part, self.instances, self.cfg, self.bands = part, instances, cfg, bands
        pts = [f.verts for f in part.faces if len(f.verts)] + [f.samples for f in part.faces if len(f.samples)]
        P = np.vstack(pts) if pts else np.zeros((0, 3))
        if len(P) > max_probes:
            P = P[np.unique(np.linspace(0, len(P) - 1, max_probes).round().astype(int))]
        self.probes = P
        self.nudge = np.array([1.0, 2.0 ** 0.5, 3.0 ** 0.5]) / 6.0 ** 0.5 * bands.lin_tol
        self.rechecks = 0           # second booleans run to confirm a negligible volume
        self.empty_booleans = 0     # negligible volume at T contradicted by the probes (bogus empty result)
        self._world: dict[str, object] = {}
        self._boxes: dict[str, tuple[np.ndarray, np.ndarray] | None] = {}
        self._dist: dict[str, _MeshDistance | None] = {}       # per shape_key, in the target's part frame
        self._faces: dict[str, object] = {}                    # per instance, world-located face compound

    def _target(self, iid: str):
        if iid not in self._world:
            inst = self.instances[iid]
            self._world[iid] = occ.transform_shape(inst.shape, inst.world)
            self._boxes[iid] = occ.bbox(self._world[iid])
        return self._world[iid], self._boxes[iid]

    def _boundary_distance(self, inst: Instance, pts_world: np.ndarray) -> np.ndarray:
        # occ.distance_to(solid, p) returns 0 for points inside a solid (BRepExtrema inner solution),
        # so the distance to the boundary is measured on the target's face mesh instead.
        if inst.shape_key not in self._dist:
            vs, ts, off = [], [], 0
            for f in inst.faces:
                if len(f.verts) and len(f.tris):
                    vs.append(f.verts)
                    ts.append(f.tris + off)
                    off += len(f.verts)
            self._dist[inst.shape_key] = _MeshDistance(np.vstack(vs), np.vstack(ts)) if vs else None
        md = self._dist[inst.shape_key]
        if md is None:
            return occ.distance_to(occ.transform_shape(inst.shape, inst.world), pts_world)
        return md(transform_points(np.linalg.inv(inst.world), pts_world))

    def may_hide(self, mbox: tuple[np.ndarray, np.ndarray], box: tuple[np.ndarray, np.ndarray]) -> bool:
        """Can the bounding-box overlap contain a penetration deeper than i_max? A probe at depth d
        has a ball of radius d inside the target's box and lies in the part's box, so along every axis
        the overlap is at least min(part extent, d) long."""
        ext = np.minimum(mbox[1], box[1]) - np.maximum(mbox[0], box[0])
        return bool(np.all(ext >= np.minimum(mbox[1] - mbox[0], self.bands.i_max)))

    def _faces_of(self, iid: str):
        if iid not in self._faces:
            self._faces[iid] = occ.face_compound(self._target(iid)[0])
        return self._faces[iid]

    def _probe_depth(self, iid: str, cand: np.ndarray, floor: float, exact: bool) -> float:
        """Max boundary distance over the probes in `cand` that lie inside target iid. Probes are
        classified (the costly OCCT call) in order of decreasing mesh boundary distance and the first
        batch with an inside probe gives the answer; probes not deeper than `floor` are skipped.
        exact: the inside probes' distances are measured on the B-rep faces instead of the mesh (the
        mesh sags by up to mesh_linear_deflection on curved faces, too coarse at the lin_tol scale)."""
        if len(cand) == 0:
            return 0.0
        inst = self.instances[iid]
        dist = self._boundary_distance(inst, cand)
        order = np.argsort(-dist)
        order = order[dist[order] > floor]
        for s in range(0, len(order), _CLASSIFY_BATCH):
            idx = order[s:s + _CLASSIFY_BATCH]
            inside = occ.points_inside(self._target(iid)[0], cand[idx])
            if inside.any():
                if exact:
                    return float(occ.distance_to(self._faces_of(iid), cand[idx][inside]).max())
                return float(dist[idx][inside].max())
        return 0.0

    def check(self, T: np.ndarray, target_ids: list[str]) -> tuple[bool, float | None, float | None, bool]:
        """(ok, common volume, penetration depth, unverified).

        ok: every target's common volume is negligible (<= common_volume_rel * part volume) or its
        depth is <= i_max. depth: the deepest probe over all targets; for a negligible but non-empty
        common it is still measured (exactly, on the B-rep), so callers can tell a touching contact
        (depth ~0) from a shallow penetration without it affecting `ok`."""
        moved = occ.transform_shape(self.part.shape, T)
        mbox = occ.bbox(moved)
        thr = self.cfg.common_volume_rel * max(self.part.volume, 1e-12)
        tol = self.bands.lin_tol
        probes, nudged = None, None
        total, depth, fail_depth, unverified, checked = 0.0, 0.0, 0.0, False, False
        for iid in target_ids:
            inst = self.instances[iid]
            if inst.is_sheet:
                unverified = True
                continue
            shape, box = self._target(iid)
            checked = True
            if box is None or mbox is None or np.any(mbox[0] > box[1]) or np.any(box[0] > mbox[1]):
                continue
            vol, cbox = occ.common(moved, shape)
            suspect, vol2 = False, 0.0
            if vol <= thr and cbox is None and self.may_hide(mbox, box):
                if nudged is None:
                    T2 = np.array(T, float).copy()
                    T2[:3, 3] += self.nudge
                    nudged = occ.transform_shape(self.part.shape, T2)
                self.rechecks += 1
                vol2 = occ.common(nudged, shape)[0]
                suspect = vol2 > thr               # then measure the depth at T itself, by probing
            total += vol
            if cbox is None and not suspect:
                continue
            if probes is None:
                probes = transform_points(T, self.probes) if len(self.probes) else np.zeros((0, 3))
            # an inside probe lies on the part's surface inside the target, i.e. in the common solid
            lo, hi = (np.maximum(box[0], cbox[0] - tol), np.minimum(box[1], cbox[1] + tol)) if cbox else box
            cand = probes[np.all((probes >= lo) & (probes <= hi), axis=1)]
            if vol > thr or suspect:
                d = self._probe_depth(iid, cand, fail_depth, exact=False)
                fail_depth = max(fail_depth, d)
                if suspect and d > self.bands.i_max:
                    self.empty_booleans += 1
                    total += vol2 - vol            # the empty result was wrong: report the nudged volume
            else:
                d = self._probe_depth(iid, cand, -1.0, exact=True)
            depth = max(depth, d)
        ok = fail_depth <= self.bands.i_max
        return ok, (total if checked else None), (depth if checked else None), unverified
