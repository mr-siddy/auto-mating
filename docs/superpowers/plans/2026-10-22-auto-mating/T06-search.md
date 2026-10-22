# T06 — Hypothesis search (Wave 2, parallel with T07)

**Design sections:** 5 (anchor), 6, amendments (3), (4).
**Owns:** `automate/search.py`, `tests/unit/test_search.py`.
**Uses (read-only):** `automate/model.py`, `automate/config.py`, `automate/geometry.py`, `automate/descriptor.py` (T02), `automate/pose.py` (T03), `tests/helpers.py`. No OCCT.

Public API (fixed; T08 calls it):

```python
@dataclass
class TargetFace:
    instance_id: str
    lid: int
    lf: LogicalFace          # WORLD frame

class TargetIndex:
    def __init__(self, instances: list[Instance], exclude: set[str]) -> None
    faces: list[TargetFace]
    def lf(self, instance_id: str, lid: int) -> LogicalFace          # world-frame logical face
    def compatible(self, node: Surface, bands: Bands) -> list[int]    # indices into faces
    def near_pairs(self, ia: list[int], ib: list[int], max_dist: float) -> list[tuple[int, int]]
    def faces_near(self, pts: np.ndarray, radius: float) -> list[int]

def anchor_pairs(desc: Descriptor, index: TargetIndex, i: int, j: int, bands: Bands) -> list[tuple[int, int]]
def complete(desc: Descriptor, R: np.ndarray, p: np.ndarray, fixed: bool, corr: dict[int, list[int]],
             index: TargetIndex, bands: Bands) -> Hypothesis | Rejection
def generate(desc: Descriptor, index: TargetIndex, anchor: tuple[int, ...], bands: Bands, cfg: Config,
             log: Callable[[str], None] = lambda s: None) -> Iterator[Hypothesis | Rejection]
```

Algorithm (design 6):

1. **Candidates per node:** target faces with `node_compatible(node, target)` (type, convexity, size band).
2. **Anchor pairs** `(a, b)`: `a` compatible with node i, `b` with node j, same instance, centre distance ≤ `L + g_max + radius_a + radius_b`, and `relations_consistent(desc.relations[(i, j)], relation(a, b))`.
3. **Pose per anchor pair:** for each rotation candidate (`pose.rotation_candidates`), translation from `pose.solve_pose(..., rotation=R)` with `prefer = mean(target samples) − R · mean(selected samples)`. Skip if residual > `2·g_max + i_max + lin_tol`.
4. **Completion** (rotation fixed): move every other complemented node by `(R, p)`; its counterparts are compatible target faces whose samples lie within `2·g_max + lin_tol` of the moved node's samples **and** that coincide with it (same direction, plane offset / axis distance / centre distance ≤ `2·g_max + lin_tol`). Any instance may contribute. None → `Rejection(INCOMPLETE_COVERAGE)`. Then re-solve the pose over **all** correspondences (rotation: the candidate closest to the anchor's) and recheck every pairwise relation on first counterparts → `Rejection(RELATION_MISMATCH)` on failure.
5. **Fallback** (rotation not fixed by the anchor, e.g. coaxial cylinders): depth-first assignment of the remaining nodes over compatible faces of the same instance within `L + g_max` of the anchor faces, checking relations against every assigned node; each full assignment is posed with `solve_pose` over all pairs.
6. **Single-node selections:** every compatible face is an anchor; pose from that one pair.
7. Identical poses (rotation within 1e-6, translation within `lin_tol`, same correspondence) are yielded once. Per-instance cap `cfg.max_hypotheses_per_instance`; hitting it calls `log(...)`.

`Hypothesis.corr` maps node index → `[(instance_id, lid)]`. Rejections carry the anchor instance and the target face ids (members of the involved logical faces) and `measured` values (`node`, `residual`).

---

### Task 6.1: Target index

- [ ] **Step 1: Write the failing test `tests/unit/test_search.py`**

```python
import numpy as np
import pytest

from automate.config import load_config
from automate.descriptor import build_descriptor, choose_anchor
from automate.geometry import make_T, rotation_about, transform_lf
from automate.model import Hypothesis, Instance, ReasonCode, Rejection
from automate.search import TargetIndex, anchor_pairs, complete, generate
from tests.helpers import cylinder_patch, plane_patch, square_peg, square_socket

CFG = load_config()


def _inst(iid, lfs, T=None):
    lfs = [l.__class__(**{**l.__dict__, "lid": k}) for k, l in enumerate(lfs)]
    return Instance(iid, iid, np.eye(4) if T is None else T, False, None, [], lfs,
                    {m: l.lid for l in lfs for m in l.members}, 1e-7, 1.0, 1.0, iid)


def _key_part():
    return _inst("PART", square_peg(7.8, height=13.0))


def _socket_body(iid, T):
    walls = square_socket(8.2, depth=11.0)
    floor = plane_patch([0, 0, 0], [0, 0, 1], 8.0, 8.0)
    return _inst(iid, walls + [floor], T)


def _scene():
    T1 = make_T(rotation_about([1, 1, 0], 0.7), np.array([100.0, 20, -30]))
    T2 = make_T(rotation_about([0, 1, 1], -1.9), np.array([-50.0, 80, 10]))
    wide = _inst("Wide", square_socket(10.0, depth=11.0), make_T(np.eye(3), np.array([0, 300.0, 0])))
    boss = _inst("Boss", square_peg(7.8, height=11.0), make_T(np.eye(3), np.array([0, -300.0, 0])))
    return [_socket_body("S1", T1), _socket_body("S2", T2), wide, boss], (T1, T2)


def test_index_world_frame_and_compatibility():
    insts, (T1, _) = _scene()
    idx = TargetIndex(insts, exclude=set())
    lf = idx.lf("S1", 4)                                        # the floor
    assert lf.surface.direction == pytest.approx(T1[:3, :3] @ np.array([0, 0, 1.0]))
    d = build_descriptor(_key_part(), [0, 1, 2, 3], CFG)
    b = CFG.bands(d.L)
    comp = idx.compatible(d.nodes[0].surface, b)
    assert {idx.faces[k].instance_id for k in comp} == {"S1", "S2", "Wide", "Boss"}   # all planes are type-compatible
    assert TargetIndex(insts, exclude={"S2"}).faces and all(f.instance_id != "S2" for f in TargetIndex(insts, exclude={"S2"}).faces)
```

- [ ] **Step 2: Run to verify it fails**

Run: `$PY -m pytest -q tests/unit/test_search.py`
Expected: FAIL with `ModuleNotFoundError: No module named 'automate.search'`.

- [ ] **Step 3: Write `automate/search.py` (index part)**

```python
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
    lf: LogicalFace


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
        key = (node.stype, node.convexity, None if node.size is None else round(node.size, 9), bands.g_max, bands.i_max)
        if key not in self._compat_cache:
            self._compat_cache[key] = [k for k, f in enumerate(self.faces) if node_compatible(node, f.lf.surface, bands)]
        return self._compat_cache[key]

    def near_pairs(self, ia: list[int], ib: list[int], max_dist: float) -> list[tuple[int, int]]:
        if not ia or not ib:
            return []
        setb = np.zeros(len(self.faces), dtype=bool)
        setb[ib] = True
        rmax = float(self.radii.max())
        out = []
        for a in ia:
            for b in self._center_tree.query_ball_point(self.centers[a], max_dist + self.radii[a] + rmax):
                if b != a and setb[b] and self.inst_of[b] == self.inst_of[a]:
                    if np.linalg.norm(self.centers[a] - self.centers[b]) <= max_dist + self.radii[a] + self.radii[b]:
                        out.append((a, b))
        return out

    def faces_near(self, pts: np.ndarray, radius: float) -> list[int]:
        if self._tree is None or len(pts) == 0:
            return []
        hits = self._tree.query_ball_point(np.atleast_2d(pts), radius)
        return sorted({int(self._owner[h]) for row in hits for h in row})
```

- [ ] **Step 4: Run tests**

Run: `$PY -m pytest -q tests/unit/test_search.py`
Expected: `1 passed`.

- [ ] **Step 5: Commit**

```bash
git add automate/search.py tests/unit/test_search.py
git commit -m "feat(search): world-frame target index with compatibility and spatial queries

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task 6.2: Anchor pairs, completion, generation

- [ ] **Step 1: Append failing tests**

```python
def _desc_and_bands():
    d = build_descriptor(_key_part(), [0, 1, 2, 3], CFG)
    return d, CFG.bands(d.L)


def test_anchor_pairs_only_on_true_sockets_and_wide():
    insts, _ = _scene()
    idx = TargetIndex(insts, exclude=set())
    d, b = _desc_and_bands()
    pairs = anchor_pairs(d, idx, 0, 1, b)                 # perpendicular flats
    owners = {idx.faces[a].instance_id for a, _ in pairs}
    # perpendicular wall pairs exist in S1, S2 and Wide; boss walls face outward but perpendicular pairs
    # have no distance, so they are also proposed and must die in completion
    assert {"S1", "S2"} <= owners


def test_generate_finds_both_sockets_and_rejects_distractors():
    insts, (T1, T2) = _scene()
    idx = TargetIndex(insts, exclude=set())
    d, b = _desc_and_bands()
    anchor = choose_anchor(d, b, lambda i, j: len(anchor_pairs(d, idx, i, j, b)))
    out = list(generate(d, idx, anchor, b, CFG))
    hyps = [h for h in out if isinstance(h, Hypothesis)]
    rejs = [r for r in out if isinstance(r, Rejection)]
    assert {tuple(h.instance_ids) for h in hyps} == {("S1",), ("S2",)}
    # 8 symmetric poses per socket (4 spins x end-flip); all are geometric hypotheses at this stage
    assert sum(1 for h in hyps if h.instance_ids == ["S1"]) == 8
    assert all(r.reason in (ReasonCode.INCOMPLETE_COVERAGE, ReasonCode.RELATION_MISMATCH) for r in rejs)
    assert {i for r in rejs for i in r.instances} >= {"Wide", "Boss"}
    # every S1 hypothesis centres the peg: opposite flats 0.2 mm from their walls
    h = [h for h in hyps if h.instance_ids == ["S1"]][0]
    assert h.rotation_fixed and h.residual == pytest.approx(0.2, abs=1e-6)
    axis = T1[:3, :3] @ np.array([0, 0, 1.0])
    centre_offset = h.p - T1[:3, 3]
    assert np.linalg.norm(centre_offset - axis * (centre_offset @ axis)) == pytest.approx(0.0, abs=1e-6)


def test_complete_reports_incomplete_coverage():
    insts, (T1, _) = _scene()
    idx = TargetIndex([insts[0]], exclude=set())
    d, b = _desc_and_bands()
    R = T1[:3, :3]
    p = T1[:3, 3] + R @ np.array([50.0, 0, 0])            # far away from the socket
    r = complete(d, R, p, True, {}, idx, b)
    assert isinstance(r, Rejection) and r.reason == ReasonCode.INCOMPLETE_COVERAGE


def test_coaxial_selection_uses_fallback():
    # selection: two coaxial shaft cylinders of different radii (a stepped pin); target: stepped bore
    z = np.array([0, 0, 1.0])
    pin = _inst("PART", [cylinder_patch([0, 0, 5], z, 4.0, 10.0, +1), cylinder_patch([0, 0, 20], z, 6.0, 10.0, +1)])
    T = make_T(rotation_about([1, 0, 0], 0.4), np.array([10.0, 0, 0]))
    bore = _inst("Bore", [cylinder_patch([0, 0, 5], z, 4.0, 10.0, -1), cylinder_patch([0, 0, 20], z, 6.0, 10.0, -1)], T)
    d = build_descriptor(pin, [0, 1], CFG)
    b = CFG.bands(d.L)
    idx = TargetIndex([bore], exclude=set())
    hyps = [h for h in generate(d, idx, choose_anchor(d, b, lambda i, j: 1), b, CFG) if isinstance(h, Hypothesis)]
    assert hyps and all(not h.rotation_fixed for h in hyps)
    assert all(h.instance_ids == ["Bore"] for h in hyps)
```

- [ ] **Step 2: Run to verify they fail**

Run: `$PY -m pytest -q tests/unit/test_search.py`
Expected: FAIL with `ImportError: cannot import name 'anchor_pairs'`.

- [ ] **Step 3: Append to `automate/search.py`**

```python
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
        return abs(s.direction @ t.direction) >= cos_ok and line_distance(s.point, s.direction, t.point, t.direction) <= tol
    if s.stype == "cone":
        return s.direction @ t.direction >= cos_ok and np.linalg.norm(s.point - t.point) <= tol / max(math.sin(s.size), 0.05)
    if s.stype == "sphere":
        return np.linalg.norm(s.point - t.point) <= tol
    return False


def _rejection(reason: ReasonCode, index: TargetIndex, faces: list[int], **measured) -> Rejection:
    tf: dict[str, list[int]] = {}
    for k in faces:
        f = index.faces[k]
        tf.setdefault(f.instance_id, []).extend(f.lf.members)
    return Rejection(reason, sorted(tf), {k: sorted(set(v)) for k, v in tf.items()},
                     {k: float(v) for k, v in measured.items()}, {})


def _pose_all(desc: Descriptor, corr: dict[int, list[int]], index: TargetIndex, bands: Bands,
              near_R: np.ndarray | None):
    pairs, sel_lfs, tgt_lfs = [], [], []
    for k, fs in sorted(corr.items()):
        for f in fs:
            pairs.append((desc.nodes[k].surface, index.faces[f].lf.surface))
            sel_lfs.append(desc.nodes[k])
            tgt_lfs.append(index.faces[f].lf)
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
        if not keep:
            return _rejection(ReasonCode.INCOMPLETE_COVERAGE, index, [f for fs in corr.values() for f in fs], node=k)
        corr[k] = keep
    R2, p2, _, res, fixed2 = _pose_all(desc, corr, index, bands, near_R=R)[0]
    if not _relations_ok(desc, corr, index, bands):
        return _rejection(ReasonCode.RELATION_MISMATCH, index, [f for fs in corr.values() for f in fs], residual=res)
    return _to_hypothesis(R2, p2, res, fixed and fixed2, corr, index)


def _dfs(desc: Descriptor, corr: dict[int, list[int]], order: list[int], index: TargetIndex, bands: Bands,
         region: tuple[np.ndarray, float], inst: str, budget: list[int]) -> Iterator[dict[int, list[int]]]:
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
             log: Callable[[str], None] = lambda s: None) -> Iterator[Hypothesis | Rejection]:
    max_res = 2 * bands.g_max + bands.i_max + bands.lin_tol
    seen: set = set()
    per_inst: dict[str, int] = {}
    if len(anchor) == 1:
        (i,) = anchor
        starts = [((i,), (a,)) for a in index.compatible(desc.nodes[i].surface, bands)]
    else:
        i, j = anchor
        starts = [((i, j), ab) for ab in anchor_pairs(desc, index, i, j, bands)]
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
                    results = [_rejection(ReasonCode.INCOMPLETE_COVERAGE, index, list(faces), node=rest[0] if rest else -1)]
            for r in results:
                if isinstance(r, Hypothesis):
                    key = _pose_key(r.R, r.p, {k: [index.index_of(iid, lid) for iid, lid in v] for k, v in r.corr.items()},
                                    bands.lin_tol)
                    if key in seen:
                        continue
                    seen.add(key)
                    per_inst[inst] = per_inst.get(inst, 0) + 1
                yield r
```

- [ ] **Step 4: Run tests**

Run: `$PY -m pytest -q tests/unit/test_search.py`
Expected: `5 passed`.

If `test_generate_finds_both_sockets_and_rejects_distractors` yields fewer than 8 S1 hypotheses, check the anchor-pair orderings: `near_pairs(ci, cj)` must return both `(a, b)` and `(b, a)` when both faces are compatible with both nodes (all planes are), giving the 4 spins × 2 flips. If it yields more than 8, the pose de-duplication key is too strict (rounding).

- [ ] **Step 5: Commit**

```bash
git add automate/search.py tests/unit/test_search.py
git commit -m "feat(search): anchor pairs, pose hypotheses, completion, interpretation-tree fallback

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```
