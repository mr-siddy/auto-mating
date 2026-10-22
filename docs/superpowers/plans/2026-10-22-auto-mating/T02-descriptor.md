# T02 — Selection descriptor (Wave 1, parallel, pure numpy)

**Design sections:** 5, 9 (criterion items 1–3).
**Owns:** `automate/descriptor.py`, `tests/unit/test_descriptor.py`.
**Uses (read-only):** `automate/model.py`, `automate/config.py`, `automate/geometry.py`, `tests/helpers.py`. No OCCT.

Public API other tasks rely on (fixed):

```python
def relation(a: Surface, b: Surface, bands: Bands) -> Relation              # ordered pair
def relations_consistent(r_sel: Relation, r_tgt: Relation, bands: Bands) -> bool
def node_gap(sel: Surface, tgt: Surface) -> float | None    # size gap for curved nodes (sel = COMPLEMENTED)
def node_compatible(sel: Surface, tgt: Surface, bands: Bands) -> bool        # type, convexity, size band
def find_symmetries(nodes: list[LogicalFace], bands: Bands, cap: int = 5000) -> list[tuple[int, ...]]
def selection_size(selected: list[LogicalFace]) -> float                    # L
def build_descriptor(part: Instance, face_ids: list[int], cfg: Config) -> Descriptor
def fixes_rotation(a: Surface, b: Surface, bands: Bands) -> bool
def choose_anchor(desc: Descriptor, bands: Bands, count) -> tuple[int, ...]  # count(i, j) -> int
class SelectionError(ValueError)                                              # bad face ids / nothing matchable
```

Conventions (design 5): relations are computed on the **complemented** selection and on targets' natural normals, so a mate means *equal* relations. `dist` for plane–plane is `n_a · (x_b − x_a)`: positive = the planes face each other (a slot). Tolerances: angles within `ang_tol`; distances within `2·max(g_max, i_max) + lin_tol` (clearance on both walls widens a slot).

---

### Task 2.1: Relations and node compatibility

- [ ] **Step 1: Write the failing test `tests/unit/test_descriptor.py`**

```python
import math

import numpy as np
import pytest

from automate.config import load_config
from automate.descriptor import node_compatible, node_gap, relation, relations_consistent
from automate.geometry import complement_surface
from automate.model import Surface
from tests.helpers import square_peg, square_socket

B = load_config().bands(L=17.0)
Z = np.array([0.0, 0, 1])


def _rel_matrix(surfs):
    return {(i, j): relation(surfs[i], surfs[j], B) for i in range(len(surfs)) for j in range(len(surfs)) if i != j}


def test_peg_complement_equals_socket_relations():
    peg = [complement_surface(l.surface) for l in square_peg(7.8)]
    sock = [l.surface for l in square_socket(8.2, center=(30, 5, 0), spin=0.7)]
    rp, rs = _rel_matrix(peg), _rel_matrix(sock)
    # same node order: peg face k faces socket wall k after rotating by 0.7 rad
    assert all(relations_consistent(rp[k], rs[k], B) for k in rp)
    assert rp[(0, 2)].dist == pytest.approx(7.8) and rs[(0, 2)].dist == pytest.approx(8.2)


def test_boss_is_not_a_peg_complement():
    peg = [complement_surface(l.surface) for l in square_peg(7.8)]
    boss = [l.surface for l in square_peg(7.8)]               # same size, outward normals
    assert not relations_consistent(relation(peg[0], peg[2], B), relation(boss[0], boss[2], B), B)


def test_wrong_width_socket_rejected():
    peg = [complement_surface(l.surface) for l in square_peg(7.8)]
    wide = [l.surface for l in square_socket(10.0)]
    assert not relations_consistent(relation(peg[0], peg[2], B), relation(wide[0], wide[2], B), B)


def test_perpendicular_planes_have_no_distance():
    peg = [complement_surface(l.surface) for l in square_peg(7.8)]
    r = relation(peg[0], peg[1], B)
    assert r.kind == "plane-plane" and r.cos == pytest.approx(0.0, abs=1e-12) and r.dist is None


def test_node_size_band_direction():
    shaft_c = complement_surface(Surface("cylinder", np.zeros(3), Z, 5.0, +1))   # complement: concave
    hole_ok = Surface("cylinder", np.zeros(3), Z, 5.2, -1)
    hole_small = Surface("cylinder", np.zeros(3), Z, 4.5, -1)
    hole_big = Surface("cylinder", np.zeros(3), Z, 6.0, -1)
    assert node_gap(shaft_c, hole_ok) == pytest.approx(0.2)
    assert node_compatible(shaft_c, hole_ok, B)
    assert not node_compatible(shaft_c, hole_small, B)     # -0.5 < -i_max
    assert not node_compatible(shaft_c, hole_big, B)       # +1.0 > g_max
    bore_c = complement_surface(Surface("cylinder", np.zeros(3), Z, 12.0, -1))   # pulley bore -> shaft
    assert node_gap(bore_c, Surface("cylinder", np.zeros(3), Z, 12.0, +1)) == pytest.approx(0.0)
    assert not node_compatible(bore_c, Surface("cylinder", np.zeros(3), Z, 13.0, +1), B)


def test_axis_relations():
    a = Surface("cylinder", np.zeros(3), Z, 4.0, -1)
    b = Surface("cylinder", np.array([30.0, 0, 0]), -Z, 4.0, -1)
    r = relation(a, b, B)
    assert r.kind == "axis-axis" and r.cos == pytest.approx(1.0) and r.dist == pytest.approx(30.0)
    p = Surface("plane", np.array([0, 0, 10.0]), np.array([1.0, 0, 0]), None, 0)
    rp = relation(p, a, B)
    assert rp.kind == "axis-plane" and rp.dist == pytest.approx(0.0)
    assert relation(a, p, B) == rp                                  # axis-plane is order-independent
```

- [ ] **Step 2: Run to verify it fails**

Run: `$PY -m pytest -q tests/unit/test_descriptor.py`
Expected: FAIL with `ModuleNotFoundError: No module named 'automate.descriptor'`.

- [ ] **Step 3: Write `automate/descriptor.py` (relations part)**

```python
"""Stage 4: the selection descriptor — complement, pose-invariant pairwise relations, symmetries,
anchor choice (design 5)."""
from __future__ import annotations

import math
from itertools import permutations
from typing import Callable

import numpy as np

from automate.config import Bands, Config
from automate.geometry import complement_lf, line_distance, unit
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
```

- [ ] **Step 4: Run tests**

Run: `$PY -m pytest -q tests/unit/test_descriptor.py`
Expected: `6 passed`.

- [ ] **Step 5: Commit**

```bash
git add automate/descriptor.py tests/unit/test_descriptor.py
git commit -m "feat(descriptor): pose-invariant relations, consistency and node size bands

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task 2.2: Symmetries, descriptor construction, anchor choice

- [ ] **Step 1: Append failing tests**

```python
from automate.descriptor import SelectionError, build_descriptor, choose_anchor, find_symmetries, fixes_rotation
from automate.geometry import complement_lf
from automate.model import Instance


def _fake_part(lfs):
    return Instance(instance_id="PART", product="p", world=np.eye(4), is_sheet=False, shape=None, faces=[],
                    logical=lfs, face_to_lid={m: l.lid for l in lfs for m in l.members}, model_tol=1e-7,
                    volume=1.0, area=1.0, shape_key="k")


def test_square_flats_have_eight_symmetries():
    nodes = [complement_lf(l) for l in square_peg(7.8)]
    syms = find_symmetries(nodes, B)
    assert len(syms) == 8 and (0, 1, 2, 3) in syms


def test_build_descriptor_complements_and_sizes():
    part = _fake_part(square_peg(7.8, height=13.0))
    d = build_descriptor(part, [0, 1, 2, 3], load_config())
    assert len(d.nodes) == 4 and d.node_face_ids == [[0], [1], [2], [3]]
    assert d.nodes[0].surface.direction == pytest.approx(-d.selected[0].surface.direction)
    assert d.L == pytest.approx(math.sqrt(7.8**2 + 7.8**2 + 13.0**2), rel=0.05)
    assert len(d.symmetries) == 8 and not d.degenerate
    assert set(d.relations) == {(i, j) for i in range(4) for j in range(4) if i != j}


def test_bad_face_ids_raise():
    with pytest.raises(SelectionError):
        build_descriptor(_fake_part(square_peg()), [99], load_config())


def test_single_plane_is_degenerate():
    d = build_descriptor(_fake_part(square_peg()), [0], load_config())
    assert d.degenerate


def test_anchor_prefers_rotation_fixing_and_selective():
    part = _fake_part(square_peg(7.8))
    d = build_descriptor(part, [0, 1, 2, 3], load_config())
    counts = {(0, 1): 50, (0, 2): 1, (0, 3): 40, (1, 2): 30, (1, 3): 2, (2, 3): 60}
    a = choose_anchor(d, B, lambda i, j: counts[(min(i, j), max(i, j))])
    # (0,2) and (1,3) are opposite (parallel) flats -> they do not fix rotation, despite low counts.
    # Among rotation-fixing pairs the smallest count is (1,2) = 30.
    assert a == (1, 2)
    assert fixes_rotation(d.nodes[1].surface, d.nodes[2].surface, B)
    assert not fixes_rotation(d.nodes[0].surface, d.nodes[2].surface, B)
```

- [ ] **Step 2: Run to verify they fail**

Run: `$PY -m pytest -q tests/unit/test_descriptor.py`
Expected: FAIL with `ImportError: cannot import name 'build_descriptor'`.

- [ ] **Step 3: Append to `automate/descriptor.py`**

```python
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
    V = np.vstack([l.verts if len(l.verts) else l.samples for l in selected])
    return float(np.linalg.norm(V.max(axis=0) - V.min(axis=0)))


def fixes_rotation(a: Surface, b: Surface, bands: Bands) -> bool:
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
```

- [ ] **Step 4: Run tests**

Run: `$PY -m pytest -q tests/unit/test_descriptor.py`
Expected: `11 passed`.

- [ ] **Step 5: Commit**

```bash
git add automate/descriptor.py tests/unit/test_descriptor.py
git commit -m "feat(descriptor): symmetries, descriptor build, rotation-fixing selective anchor

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```
