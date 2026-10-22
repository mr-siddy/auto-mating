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


def _subdivide_samples(verts: np.ndarray, tris: np.ndarray, cap: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Area-weighted sample points: centroids of 16 sub-triangles per triangle, capped deterministically.
    Returns (points, weights, parent triangle index)."""
    if len(tris) == 0:
        return np.zeros((0, 3)), np.zeros(0), np.zeros(0, dtype=int)
    a, b, c = verts[tris[:, 0]], verts[tris[:, 1]], verts[tris[:, 2]]
    area = 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)
    # barycentric centroids of the 16 sub-triangles of a 4x4 subdivision
    bary = []
    n = 4
    for i in range(n):
        for j in range(n - i):
            bary.append(((i + 1 / 3) / n, (j + 1 / 3) / n))
            if i + j < n - 1:
                bary.append(((i + 2 / 3) / n, (j + 2 / 3) / n))
    bary = np.array(bary)  # (16, 2)
    pts = (a[:, None, :] * (1 - bary[:, 0] - bary[:, 1])[None, :, None]
           + b[:, None, :] * bary[:, 0][None, :, None] + c[:, None, :] * bary[:, 1][None, :, None]).reshape(-1, 3)
    w = np.repeat(area / len(bary), len(bary))
    parent = np.repeat(np.arange(len(tris)), len(bary))
    if len(pts) > cap:
        idx = np.unique(np.linspace(0, len(pts) - 1, cap).round().astype(int))
        pts, w, parent = pts[idx], w[idx], parent[idx]
    return pts, w, parent


def _orient(verts: np.ndarray, tris: np.ndarray, surface: Surface) -> np.ndarray:
    if len(tris) == 0 or surface.stype not in ANALYTIC:
        return tris
    c = verts[tris].mean(axis=1)
    tn = np.cross(verts[tris[:, 1]] - verts[tris[:, 0]], verts[tris[:, 2]] - verts[tris[:, 0]])
    flip = (tn * analytic_normals(surface, c)).sum(axis=1) < 0
    tris = tris.copy()
    tris[flip] = tris[flip][:, [0, 2, 1]]
    return tris


def featurise_face(face, face_id: int, cfg: Config) -> FaceFeature:
    stype, prm = occ.face_surface(face, cfg.tol_canonical)
    P, N = occ.face_point_normal(face)
    area, centroid = occ.face_area_centroid(face)
    verts, tris = occ.face_triangles(face)
    surface = make_surface(stype, prm, P, N, centroid)
    tris = _orient(verts, tris, surface)
    samples, w, parent = _subdivide_samples(verts, tris, cfg.n_samples_per_face)
    if len(w):
        w = w * (area / w.sum())
    if surface.stype in ANALYTIC and len(samples):
        normals = analytic_normals(surface, samples)
    elif len(samples):
        tn = np.cross(verts[tris[:, 1]] - verts[tris[:, 0]], verts[tris[:, 2]] - verts[tris[:, 0]])
        nrm = np.linalg.norm(tn, axis=1)
        tn /= np.where(nrm > 0, nrm, 1.0)[:, None]   # degenerate (zero-area, zero-weight) triangles: no NaN
        normals = tn[parent]
    else:
        normals = np.zeros((0, 3))
    return FaceFeature(face_id, surface, float(area), centroid, verts, tris, samples, w, normals)


def _logical(lid: int, members: list[FaceFeature]) -> LogicalFace:
    base = max(members, key=lambda f: f.area)
    verts, tris, off = [], [], 0
    for f in members:
        verts.append(f.verts)
        tris.append(f.tris + off)
        off += len(f.verts)
    V = np.vstack(verts) if verts else np.zeros((0, 3))
    lo, hi = (V.min(axis=0), V.max(axis=0)) if len(V) else (base.centroid, base.centroid)
    return LogicalFace(
        lid=lid,
        members=tuple(sorted(f.face_id for f in members)),
        surface=base.surface,
        area=float(sum(f.area for f in members)),
        verts=V,
        tris=np.vstack(tris).astype(int) if tris else np.zeros((0, 3), int),
        samples=np.vstack([f.samples for f in members]),
        weights=np.concatenate([f.weights for f in members]),
        normals=np.vstack([f.normals for f in members]),
        lo=lo,
        hi=hi,
    )


def mesh_adjacency(feats: list[FaceFeature], quantum: float = 1e-6) -> list[tuple[int, int]]:
    """Pairs (i, j), i < j, of faces sharing a mesh boundary segment.

    BRepMesh discretises every topological edge once and both incident faces reuse those nodes, so
    two faces share a boundary segment iff they share an edge. This reproduces occ.face_adjacency
    exactly on every lathe part (checked) but is O(n) instead of the adapter's ~O(n^2) map lookups
    (94 s of a 106 s lathe load). `quantum` only snaps bit-identical node coordinates together.
    """
    owners: dict[tuple, set[int]] = {}
    for f in feats:
        if len(f.tris) == 0:
            continue
        keys, ids = np.unique(np.round(f.verts / quantum).astype(np.int64), axis=0, return_inverse=True)
        ids = ids.ravel()
        t = f.tris
        e = np.sort(ids[np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]])], axis=1)
        e = e[e[:, 0] != e[:, 1]]
        seg, count = np.unique(e, axis=0, return_counts=True)
        for a, b in seg[count == 1]:              # boundary segments (seams appear twice and drop out)
            ka, kb = tuple(keys[a]), tuple(keys[b])
            owners.setdefault((ka, kb) if ka <= kb else (kb, ka), set()).add(f.face_id)
    pairs = set()
    for s in owners.values():
        s = sorted(s)
        pairs.update((s[a], s[b]) for a in range(len(s)) for b in range(a + 1, len(s)))
    return sorted(pairs)


def featurise_shape(shape, cfg: Config, lin_tol: float) -> tuple[list[FaceFeature], list[LogicalFace], dict[int, int]]:
    occ.mesh_shape(shape, cfg.mesh_linear_deflection, cfg.mesh_angular_deflection)
    feats = [featurise_face(f, i, cfg) for i, f in enumerate(occ.faces(shape))]
    parent = list(range(len(feats)))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    ang = math.radians(cfg.ang_tol)
    for i, j in mesh_adjacency(feats):
        if same_surface(feats[i].surface, feats[j].surface, lin_tol, ang):
            parent[find(i)] = find(j)
    groups: dict[int, list[FaceFeature]] = {}
    for f in feats:
        groups.setdefault(find(f.face_id), []).append(f)
    logical, f2l = [], {}
    for lid, root in enumerate(sorted(groups, key=lambda r: min(f.face_id for f in groups[r]))):
        lf = _logical(lid, groups[root])
        logical.append(lf)
        for fid in lf.members:
            f2l[fid] = lid
    return feats, logical, f2l
