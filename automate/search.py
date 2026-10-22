"""Stages 5–6: candidate anchor pairs, pose hypotheses, completion and the interpretation-tree fallback."""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, Iterator

import numpy as np
from scipy.spatial import cKDTree

from automate.config import Bands, Config
from automate.descriptor import node_compatible, relation, relations_consistent
from automate.geometry import line_distance, make_T, transform_lf
from automate.model import (ANALYTIC, Descriptor, Hypothesis, Instance, LogicalFace, ReasonCode, Rejection,
                            Surface)
from automate.pose import rotation_candidates, solve_pose


@dataclass
class TargetFace:
    instance_id: str
    lid: int
    lf: LogicalFace          # WORLD frame


class TargetIndex:
    def __init__(self, instances: list[Instance], exclude: set[str]) -> None:
        self.faces: list[TargetFace] = []
        self._by_key: dict[tuple[str, int], int] = {}
        for inst in instances:
            if inst.instance_id in exclude:
                continue
            for lf in inst.logical:
                if lf.surface.stype not in ANALYTIC or len(lf.samples) == 0:
                    continue
                self._by_key[(inst.instance_id, lf.lid)] = len(self.faces)
                self.faces.append(TargetFace(inst.instance_id, lf.lid, transform_lf(lf, inst.world)))
        n = len(self.faces)
        self.inst_of = np.array([f.instance_id for f in self.faces], dtype=object)
        codes: dict[str, int] = {}
        self._inst_code = np.array([codes.setdefault(f.instance_id, len(codes)) for f in self.faces], dtype=int)
        self.centers = np.array([(f.lf.lo + f.lf.hi) / 2 for f in self.faces]) if n else np.zeros((0, 3))
        self.radii = np.array([np.linalg.norm(f.lf.hi - f.lf.lo) / 2 for f in self.faces]) if n else np.zeros(0)
        pts = [f.lf.samples for f in self.faces]
        self._owner = np.concatenate([np.full(len(p), k) for k, p in enumerate(pts)]) if n else np.zeros(0, int)
        self._tree = cKDTree(np.vstack(pts)) if n else None
        self._center_tree = cKDTree(self.centers) if n else None
        self._compat_cache: dict[tuple, list[int]] = {}

    def lf(self, instance_id: str, lid: int) -> LogicalFace:
        return self.faces[self._by_key[(instance_id, lid)]].lf

    def index_of(self, instance_id: str, lid: int) -> int:
        return self._by_key[(instance_id, lid)]

    def compatible(self, node: Surface, bands: Bands) -> list[int]:
        key = (node.stype, node.convexity, None if node.size is None else round(node.size, 9), bands.g_max,
               bands.i_max, bands.ang_tol)
        if key not in self._compat_cache:
            self._compat_cache[key] = [k for k, f in enumerate(self.faces)
                                       if node_compatible(node, f.lf.surface, bands)]
        return self._compat_cache[key]

    def near_pairs(self, ia: list[int], ib: list[int], max_dist: float) -> list[tuple[int, int]]:
        if not ia or not ib:
            return []
        setb = np.zeros(len(self.faces), dtype=bool)
        setb[ib] = True
        rmax = float(self.radii.max())
        A0 = np.asarray(ia, dtype=int)
        lists = self._center_tree.query_ball_point(self.centers[A0], max_dist + self.radii[A0] + rmax)
        counts = np.array([len(x) for x in lists], dtype=int)
        if counts.sum() == 0:
            return []
        A = np.repeat(A0, counts)
        B = np.concatenate([np.asarray(x, dtype=int) for x in lists if len(x)])
        keep = (B != A) & setb[B] & (self._inst_code[B] == self._inst_code[A])
        A, B = A[keep], B[keep]
        d = np.linalg.norm(self.centers[A] - self.centers[B], axis=1)
        keep = d <= max_dist + self.radii[A] + self.radii[B]
        return sorted(zip(A[keep].tolist(), B[keep].tolist()))

    def faces_near(self, pts: np.ndarray, radius: float) -> list[int]:
        if self._tree is None or len(pts) == 0:
            return []
        hits = self._tree.query_ball_point(np.atleast_2d(pts), radius)
        return sorted({int(self._owner[h]) for row in hits for h in row})


def anchor_pairs(desc: Descriptor, index: TargetIndex, i: int, j: int, bands: Bands) -> list[tuple[int, int]]:
    ni, nj = desc.nodes[i].surface, desc.nodes[j].surface
    ci, cj = index.compatible(ni, bands), index.compatible(nj, bands)
    r_sel = desc.relations[(i, j)]
    out = []
    for a, b in index.near_pairs(ci, cj, desc.L + bands.g_max):
        if relations_consistent(r_sel, relation(index.faces[a].lf.surface, index.faces[b].lf.surface, bands), bands):
            out.append((a, b))
    return out


def _mean_samples(lfs: list[LogicalFace]) -> np.ndarray:
    pts = np.vstack([lf.samples for lf in lfs])
    w = np.concatenate([lf.weights for lf in lfs])
    return (pts * w[:, None]).sum(axis=0) / w.sum()


def _coincident(s: Surface, t: Surface, tol: float, bands: Bands) -> bool:
    cos_ok = math.cos(2 * bands.ang_tol)
    if s.stype == "plane":
        return s.direction @ t.direction >= cos_ok and abs(t.direction @ (s.point - t.point)) <= tol
    if s.stype == "cylinder":
        return (abs(s.direction @ t.direction) >= cos_ok
                and line_distance(s.point, s.direction, t.point, t.direction) <= tol)
    if s.stype == "cone":
        return (s.direction @ t.direction >= cos_ok
                and np.linalg.norm(s.point - t.point) <= tol / max(math.sin(s.size), 0.05))
    if s.stype == "sphere":
        return np.linalg.norm(s.point - t.point) <= tol
    return False


def _coincidence_distance(s: Surface, t: Surface) -> float:
    """How far apart two coincident-direction surfaces are (offset / axis / apex / centre distance)."""
    if s.stype == "plane":
        return float(abs(t.direction @ (s.point - t.point)))
    if s.stype == "cylinder":
        return float(line_distance(s.point, s.direction, t.point, t.direction))
    return float(np.linalg.norm(s.point - t.point))


def _rejection(reason: ReasonCode, index: TargetIndex, faces: list[int], **measured) -> Rejection:
    tf: dict[str, list[int]] = {}
    for k in faces:
        f = index.faces[k]
        tf.setdefault(f.instance_id, []).extend(f.lf.members)
    return Rejection(reason, sorted(tf), {k: sorted(set(v)) for k, v in tf.items()},
                     {k: float(v) for k, v in measured.items()}, {})


def _pose_all(desc: Descriptor, corr: dict[int, list[int]], index: TargetIndex, bands: Bands,
              near_R: np.ndarray | None):
    """Poses (R, p, F, residual, rotation_fixed) over every correspondence in `corr`."""
    pairs, sel_lfs, tgt_lfs = [], [], []
    for k, fs in sorted(corr.items()):
        # One constraint per selected node: a node's counterparts lie on one surface (complete() keeps
        # only the nearest), so extra copies would only re-weight the least squares towards that node.
        pairs.append((desc.nodes[k].surface, index.faces[fs[0]].lf.surface))
        sel_lfs.append(desc.nodes[k])
        tgt_lfs.extend(index.faces[f].lf for f in fs)
    cands = rotation_candidates(pairs, bands)
    if near_R is not None:
        cands = sorted(cands, key=lambda rf: np.linalg.norm(rf[0] - near_R))[:1]
    out = []
    for R, fixed in cands:
        prefer = _mean_samples(tgt_lfs) - R @ _mean_samples(sel_lfs)
        out.append(solve_pose(pairs, bands, prefer, rotation=R)[0][:4] + (fixed,))
    return out


def _relations_ok(desc: Descriptor, corr: dict[int, list[int]], index: TargetIndex, bands: Bands) -> bool:
    for (k, l), r in desc.relations.items():
        if k in corr and l in corr:
            sk, sl = index.faces[corr[k][0]].lf.surface, index.faces[corr[l][0]].lf.surface
            if not relations_consistent(r, relation(sk, sl, bands), bands):
                return False
    return True


def _to_hypothesis(R, p, res, fixed, corr: dict[int, list[int]], index: TargetIndex) -> Hypothesis:
    return Hypothesis(R=R, p=p, corr={k: [(index.faces[f].instance_id, index.faces[f].lid) for f in fs]
                                      for k, fs in sorted(corr.items())}, rotation_fixed=fixed, residual=float(res))


def complete(desc: Descriptor, R: np.ndarray, p: np.ndarray, fixed: bool, corr: dict[int, list[int]],
             index: TargetIndex, bands: Bands) -> Hypothesis | Rejection:
    tol = 2 * bands.g_max + bands.lin_tol
    T = make_T(R, p)
    corr = {k: list(v) for k, v in corr.items()}
    for k in range(len(desc.nodes)):
        if k in corr:
            continue
        moved = transform_lf(desc.nodes[k], T)
        keep = [f for f in index.faces_near(moved.samples, tol)
                if node_compatible(moved.surface, index.faces[f].lf.surface, bands)
                and _coincident(moved.surface, index.faces[f].lf.surface, tol, bands)]
        if keep:
            # Only the nearest coincident counterparts: a stepped face further away (e.g. a slot step
            # within the band) must not join, or the least-squares pose is pulled between the two.
            dist = [_coincidence_distance(moved.surface, index.faces[f].lf.surface) for f in keep]
            limit = min(dist) + bands.eps_exact + bands.lin_tol
            keep = [f for f, d in zip(keep, dist) if d <= limit]
        if not keep:
            return _rejection(ReasonCode.INCOMPLETE_COVERAGE, index, [f for fs in corr.values() for f in fs],
                              node=k)
        corr[k] = keep
    R2, p2, _, res, fixed2 = _pose_all(desc, corr, index, bands, near_R=R)[0]
    if not _relations_ok(desc, corr, index, bands):
        return _rejection(ReasonCode.RELATION_MISMATCH, index, [f for fs in corr.values() for f in fs],
                          residual=res)
    return _to_hypothesis(R2, p2, res, fixed and fixed2, corr, index)


def _dfs(desc: Descriptor, corr: dict[int, list[int]], order: list[int], index: TargetIndex, bands: Bands,
         region: tuple[np.ndarray, float], inst: str, budget: list[int]) -> Iterator[dict[int, list[int]]]:
    """Interpretation tree: relation-checked assignment of the remaining nodes within one instance."""
    if budget[0] <= 0:
        return
    if not order:
        yield corr
        return
    k, rest = order[0], order[1:]
    centre, radius = region
    for f in index.compatible(desc.nodes[k].surface, bands):
        tf = index.faces[f]
        if tf.instance_id != inst or np.linalg.norm(index.centers[f] - centre) > radius + index.radii[f]:
            continue
        trial = {**corr, k: [f]}
        if _relations_ok(desc, trial, index, bands):
            budget[0] -= 1
            yield from _dfs(desc, trial, rest, index, bands, region, inst, budget)


def _pose_key(R: np.ndarray, p: np.ndarray, corr: dict[int, list[int]], lin_tol: float) -> tuple:
    return (tuple(np.round(R, 6).ravel()), tuple(np.round(p / max(lin_tol, 1e-9)).astype(int)),
            tuple((k, tuple(v)) for k, v in sorted(corr.items())))


def generate(desc: Descriptor, index: TargetIndex, anchor: tuple[int, ...], bands: Bands, cfg: Config,
             log: Callable[[str], None] = lambda s: None,
             pairs: list[tuple[int, int]] | None = None) -> Iterator[Hypothesis | Rejection]:
    """`pairs`: anchor_pairs(desc, index, *anchor, bands) when the caller already computed them."""
    max_res = 2 * bands.g_max + bands.i_max + bands.lin_tol
    seen: set = set()
    per_inst: dict[str, int] = {}
    if len(anchor) == 1:
        (i,) = anchor
        starts = [((i,), (a,)) for a in index.compatible(desc.nodes[i].surface, bands)]
    else:
        i, j = anchor
        starts = [((i, j), ab) for ab in (pairs if pairs is not None else anchor_pairs(desc, index, i, j, bands))]
    for nodes, faces in starts:
        inst = index.faces[faces[0]].instance_id
        if per_inst.get(inst, 0) >= cfg.max_hypotheses_per_instance:
            if per_inst[inst] == cfg.max_hypotheses_per_instance:
                log(f"hypothesis cap reached for {inst}")
                per_inst[inst] += 1
            continue
        corr0 = {n: [f] for n, f in zip(nodes, faces)}
        for R, p, _, res, fixed in _pose_all(desc, corr0, index, bands, near_R=None):
            if res > max_res:
                continue
            if fixed:
                results = [complete(desc, R, p, True, corr0, index, bands)]
            else:
                centre = index.centers[faces[0]]
                rest = [k for k in range(len(desc.nodes)) if k not in corr0]
                results = []
                for corr in _dfs(desc, corr0, rest, index, bands, (centre, desc.L + bands.g_max), inst, [1000]):
                    for R2, p2, _, res2, fixed2 in _pose_all(desc, corr, index, bands, near_R=None):
                        if res2 <= max_res:
                            results.append(_to_hypothesis(R2, p2, res2, fixed2, corr, index))
                if not results:
                    results = [_rejection(ReasonCode.INCOMPLETE_COVERAGE, index, list(faces),
                                          node=rest[0] if rest else -1)]
            for r in results:
                if isinstance(r, Hypothesis):
                    key = _pose_key(r.R, r.p, {k: [index.index_of(iid, lid) for iid, lid in v]
                                               for k, v in r.corr.items()}, bands.lin_tol)
                    if key in seen:
                        continue
                    seen.add(key)
                    per_inst[inst] = per_inst.get(inst, 0) + 1
                yield r
