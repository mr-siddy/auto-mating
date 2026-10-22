# T07 — Verification (Wave 2, parallel with T06)

**Design sections:** 7, 9.1.
**Owns:** `automate/verify.py`, `tests/unit/test_verify.py`.
**Uses (read-only):** `automate/model.py`, `automate/config.py`, `automate/geometry.py`, `automate/occ.py`, `tests/helpers.py`, and (tests only) `automate/load.py` from T01 for one OCCT-backed test.

Public API (fixed; T08 calls it):

```python
def plane_overlap(sel: LogicalFace, targets: list[LogicalFace]) -> float
def axial_overlap(sel: LogicalFace, targets: list[LogicalFace]) -> float      # cylinders and cones
def sphere_overlap(sel: LogicalFace, targets: list[LogicalFace]) -> float
def overlap(sel: LogicalFace, targets: list[LogicalFace]) -> float           # dispatch on sel type
def face_evidence(sel: LogicalFace, targets: list[LogicalFace], bands: Bands) -> FaceEvidence
def evaluate_contacts(selected_world: list[LogicalFace], targets_per_node: list[list[LogicalFace]],
                      bands: Bands) -> tuple[dict[int, FaceEvidence], ReasonCode | None, dict]
#   selected_world: the SELECTED (not complemented) nodes already moved to world by the hypothesis pose
#   returns (evidence per node, first failing reason in REASON_ORDER or None, measured values of the failure)

class InterferenceChecker:
    def __init__(self, part: Instance, instances: dict[str, Instance], cfg: Config, bands: Bands, max_probes: int = 1500)
    def check(self, T: np.ndarray, target_ids: list[str]) -> tuple[bool, float | None, float | None, bool]
    #   -> (ok, total common volume or None if nothing checkable, max penetration depth or None, unverified)
```

Definitions (design 7):

- **Overlap** = fraction of the selected face's area in contact.
  - Planes: project the selected triangles and every target's triangles into the target plane's 2-D frame; `area(sel ∩ ∪targets) / area(sel)` with shapely.
  - Cylinders/cones: in the first target's axis frame (axis `a`, reference `e1, e2`), each target covers an axial interval `[t0, t1]` (from its vertices, ± `lin_tol`) and a set of 5° angular bins (from its triangles' vertex angles; each triangle covers the shortest arc through its three angles). A selected sample is in contact if some target covers its `(t, bin)`. Overlap = covered sample weight / total weight.
  - Spheres: a selected sample is covered if the angular distance (from the target centre) to the nearest target sample is ≤ 0.15 rad.
- **Signed gap per selected sample** = `surface_distance(target, x)` for the target with the smallest `|distance|` (positive = clearance). Statistics are weighted by sample area.
- **Normal opposition** = weighted mean of `−n_sel(x) · n_tgt(x)` (analytic target normal at x).
- **Reason order:** `GAP_OUT_OF_BAND` if any `gap_max > g_max`; `INTERFERENCE` if any `gap_min < −i_max`; `NORMALS_NOT_OPPOSED` if any opposition `< cos(2·ang_tol)`; `LOW_OVERLAP` if any overlap `< overlap_min`.
- **Interference check (solids):** the part moved by `T` against each target instance's world solid. Sheet targets are skipped and set `unverified`. Bounding boxes first; then `occ.common_volume`. If the volume ≤ `common_volume_rel · part.volume` it passes; otherwise probe points (part mesh vertices + face samples, at most `max_probes`, moved by `T`) inside the target give depth = max distance to the target boundary; it fails if depth > `i_max`. If no probe is inside, depth = 0.

---

### Task 7.1: Overlap, gaps, evidence and reason codes (pure)

- [ ] **Step 1: Write the failing test `tests/unit/test_verify.py`**

```python
import math

import numpy as np
import pytest

from automate.config import load_config
from automate.geometry import make_T, rotation_about, transform_lf
from automate.model import ReasonCode
from automate.verify import axial_overlap, evaluate_contacts, face_evidence, plane_overlap, sphere_overlap
from tests.helpers import cylinder_patch, plane_patch, sphere_patch, square_peg, square_socket

B = load_config().bands(L=17.0)
Z = np.array([0, 0, 1.0])


def test_plane_overlap_partial_and_full():
    sel = plane_patch([0, 0, 0], [0, 0, -1], 10, 10)          # facing down
    tgt = plane_patch([5, 0, 0], [0, 0, 1], 10, 10)           # facing up, shifted half
    assert plane_overlap(sel, [tgt]) == pytest.approx(0.5, abs=1e-6)
    big = plane_patch([0, 0, 0], [0, 0, 1], 40, 40)
    assert plane_overlap(sel, [big]) == pytest.approx(1.0, abs=1e-6)
    two = [plane_patch([-2.5, 0, 0], [0, 0, 1], 5, 10), plane_patch([2.5, 0, 0], [0, 0, 1], 5, 10)]
    assert plane_overlap(sel, two) == pytest.approx(1.0, abs=1e-6)


def test_axial_overlap_interval_and_span():
    shaft = cylinder_patch([0, 0, 0], Z, 5.0, 20.0, +1)
    bore_half_len = cylinder_patch([0, 0, 5], Z, 5.0, 10.0, -1)
    assert axial_overlap(shaft, [bore_half_len]) == pytest.approx(0.5, abs=0.07)
    bore_half_turn = cylinder_patch([0, 0, 0], Z, 5.0, 20.0, -1, phi0=0, phi1=math.pi)
    assert axial_overlap(shaft, [bore_half_turn]) == pytest.approx(0.5, abs=0.07)


def test_sphere_overlap():
    ball = sphere_patch([0, 0, 0], 5.0, +1)
    socket = sphere_patch([0, 0, 0], 5.0, -1)
    assert sphere_overlap(ball, [socket]) == pytest.approx(1.0, abs=0.05)


def test_gaps_and_opposition_for_peg_in_socket():
    peg = square_peg(7.8, height=11.0)
    sock = square_socket(8.2, depth=11.0)
    ev = face_evidence(peg[0], [sock[0]], B)
    assert ev.gap_mean == pytest.approx(0.2) and ev.gap_min == pytest.approx(0.2) and ev.gap_std == pytest.approx(0.0, abs=1e-9)
    assert ev.normal_opposition == pytest.approx(1.0)
    assert ev.overlap == pytest.approx(1.0, abs=1e-6)


def test_reason_order():
    peg = square_peg(7.8, height=11.0)
    ok = evaluate_contacts(peg, [[s] for s in square_socket(8.2, depth=11.0)], B)
    assert ok[1] is None and len(ok[0]) == 4
    wide = evaluate_contacts(peg, [[s] for s in square_socket(10.0, depth=11.0)], B)
    assert wide[1] == ReasonCode.GAP_OUT_OF_BAND and wide[2]["gap_max"] == pytest.approx(1.1)
    tight = evaluate_contacts(peg, [[s] for s in square_socket(7.2, depth=11.0)], B)
    assert tight[1] == ReasonCode.INTERFERENCE
    shallow = evaluate_contacts(peg, [[s] for s in square_socket(8.2, depth=3.0)], B)
    assert shallow[1] == ReasonCode.LOW_OVERLAP
```

- [ ] **Step 2: Run to verify it fails**

Run: `$PY -m pytest -q tests/unit/test_verify.py`
Expected: FAIL with `ModuleNotFoundError: No module named 'automate.verify'`.

- [ ] **Step 3: Write `automate/verify.py` (pure part)**

```python
"""Stage 7: verification — analytic overlap, signed gaps, normal opposition, interference (design 7)."""
from __future__ import annotations

import math

import numpy as np
from scipy.spatial import cKDTree
from shapely.geometry import Polygon
from shapely.ops import unary_union

from automate import occ
from automate.config import Bands, Config
from automate.geometry import analytic_normals, perpendicular_basis, surface_distance, transform_points
from automate.model import FaceEvidence, Instance, LogicalFace, ReasonCode

N_BINS = 72


def _plane_frame(lf: LogicalFace):
    n = lf.surface.direction
    u, v = perpendicular_basis(n)
    return lf.surface.point, u, v


def _polygon(lf: LogicalFace, origin, u, v):
    if len(lf.tris) == 0:
        return Polygon()
    rel = lf.verts - origin
    xy = np.stack([rel @ u, rel @ v], axis=1)
    polys = [Polygon(xy[t]) for t in lf.tris]
    return unary_union([p.buffer(0) for p in polys if p.area > 1e-12])


def plane_overlap(sel: LogicalFace, targets: list[LogicalFace]) -> float:
    if not targets:
        return 0.0
    origin, u, v = _plane_frame(targets[0])
    sp = _polygon(sel, origin, u, v)
    if sp.is_empty or sp.area <= 0:
        return 0.0
    tp = unary_union([_polygon(t, origin, u, v) for t in targets])
    return float(sp.intersection(tp).area / sp.area)


def _cyl_coords(pts: np.ndarray, point: np.ndarray, a: np.ndarray, e1: np.ndarray, e2: np.ndarray):
    w = pts - point
    t = w @ a
    phi = np.mod(np.arctan2(w @ e2, w @ e1), 2 * math.pi)
    return t, phi


def _bins_of_triangles(phis_tri: np.ndarray) -> np.ndarray:
    """Mark 5-degree bins covered by triangles given their vertex angles (m,3)."""
    covered = np.zeros(N_BINS, dtype=bool)
    width = 2 * math.pi / N_BINS
    for tri in phis_tri:
        s = np.sort(tri)
        gaps = np.diff(np.concatenate([s, [s[0] + 2 * math.pi]]))
        k = int(np.argmax(gaps))                        # the largest gap is NOT covered
        start, span = s[(k + 1) % 3], 2 * math.pi - gaps[k]
        b0 = int(start // width)
        nb = int(math.ceil(span / width)) + 1
        covered[[(b0 + q) % N_BINS for q in range(nb)]] = True
    return covered


def axial_overlap(sel: LogicalFace, targets: list[LogicalFace], lin_tol: float = 1e-3) -> float:
    if not targets or len(sel.samples) == 0:
        return 0.0
    ref = targets[0].surface
    a = ref.direction
    e1, e2 = perpendicular_basis(a)
    ts, phis = _cyl_coords(sel.samples, ref.point, a, e1, e2)
    bins = (phis // (2 * math.pi / N_BINS)).astype(int) % N_BINS
    covered = np.zeros(len(ts), dtype=bool)
    for tg in targets:
        tv, pv = _cyl_coords(tg.verts, ref.point, a, e1, e2)
        t0, t1 = tv.min() - lin_tol, tv.max() + lin_tol
        cov = _bins_of_triangles(pv[tg.tris]) if len(tg.tris) else np.ones(N_BINS, bool)
        covered |= (ts >= t0) & (ts <= t1) & cov[bins]
    return float(sel.weights[covered].sum() / sel.weights.sum())


def sphere_overlap(sel: LogicalFace, targets: list[LogicalFace], max_angle: float = 0.15) -> float:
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


def face_evidence(sel: LogicalFace, targets: list[LogicalFace], bands: Bands) -> FaceEvidence:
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
    ev = {k: face_evidence(s, t, bands) for k, (s, t) in enumerate(zip(selected_world, targets_per_node))}
    gmax = max(e.gap_max for e in ev.values())
    gmin = min(e.gap_min for e in ev.values())
    if gmax > bands.g_max:
        return ev, ReasonCode.GAP_OUT_OF_BAND, {"gap_max": gmax, "g_max": bands.g_max}
    if gmin < -bands.i_max:
        return ev, ReasonCode.INTERFERENCE, {"gap_min": gmin, "i_max": bands.i_max}
    opp = min(e.normal_opposition for e in ev.values())
    if opp < math.cos(2 * bands.ang_tol):
        return ev, ReasonCode.NORMALS_NOT_OPPOSED, {"normal_opposition": opp}
    ov = min(e.overlap for e in ev.values())
    if ov < bands.overlap_min:
        return ev, ReasonCode.LOW_OVERLAP, {"overlap": ov, "overlap_min": bands.overlap_min}
    return ev, None, {}
```

- [ ] **Step 4: Run tests**

Run: `$PY -m pytest -q tests/unit/test_verify.py`
Expected: `5 passed`.

- [ ] **Step 5: Commit**

```bash
git add automate/verify.py tests/unit/test_verify.py
git commit -m "feat(verify): analytic overlap, signed gaps, normal opposition, reason ordering

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task 7.2: Interference checker (OCCT)

- [ ] **Step 1: Append the failing test**

```python
from build123d import Box, Cylinder, Compound, Location, export_step

from automate.load import load_assembly, load_part
from automate.verify import InterferenceChecker


def test_interference_checker(tmp_path, cfg):
    block = Box(30, 30, 20) - Location((0, 0, 5)) * Box(8.2, 8.2, 10)       # socket depth 10 from top (z 0..10)
    block.label = "Block"
    sheet_like = Box(5, 5, 5).moved(Location((100, 0, 0)))
    sheet_like.label = "Other"
    p = tmp_path / "a.step"
    export_step(Compound(label="Asm", children=[block, sheet_like]), str(p))
    peg = Box(7.8, 7.8, 30)                                                  # centred, z -15..15
    pp = tmp_path / "peg.step"
    export_step(peg, str(pp))
    insts = {i.instance_id: i for i in load_assembly(p, cfg)}
    part = load_part(pp, cfg)
    chk = InterferenceChecker(part, insts, cfg, cfg.bands(L=20.0))
    seated = np.eye(4)
    seated[:3, 3] = [0, 0, 15.0]                    # peg bottom at z=0 (socket floor), peg in socket: no overlap
    ok, vol, depth, unverified = chk.check(seated, ["Block"])
    assert ok and vol == pytest.approx(0.0, abs=1e-3) and not unverified
    deep = np.eye(4)
    deep[:3, 3] = [0, 0, 10.0]                      # 5 mm through the floor
    ok, vol, depth, _ = chk.check(deep, ["Block"])
    assert not ok and vol > 100 and depth == pytest.approx(5.0, abs=0.3)
```

- [ ] **Step 2: Run to verify it fails**

Run: `$PY -m pytest -q tests/unit/test_verify.py::test_interference_checker`
Expected: FAIL with `ImportError: cannot import name 'InterferenceChecker'`. (Requires T01's `load.py`; in Wave 2 it is merged.)

- [ ] **Step 3: Append to `automate/verify.py`**

```python
class InterferenceChecker:
    """Exact interference of the moved selected part against target instances' solids."""

    def __init__(self, part: Instance, instances: dict[str, Instance], cfg: Config, bands: Bands,
                 max_probes: int = 1500) -> None:
        self.part, self.instances, self.cfg, self.bands = part, instances, cfg, bands
        pts = [f.verts for f in part.faces if len(f.verts)] + [f.samples for f in part.faces if len(f.samples)]
        P = np.vstack(pts) if pts else np.zeros((0, 3))
        if len(P) > max_probes:
            P = P[np.unique(np.linspace(0, len(P) - 1, max_probes).round().astype(int))]
        self.probes = P
        self._world: dict[str, object] = {}
        self._boxes: dict[str, tuple[np.ndarray, np.ndarray] | None] = {}

    def _target(self, iid: str):
        if iid not in self._world:
            inst = self.instances[iid]
            self._world[iid] = occ.transform_shape(inst.shape, inst.world)
            self._boxes[iid] = occ.bbox(self._world[iid])
        return self._world[iid], self._boxes[iid]

    def check(self, T: np.ndarray, target_ids: list[str]) -> tuple[bool, float | None, float | None, bool]:
        moved = occ.transform_shape(self.part.shape, T)
        mbox = occ.bbox(moved)
        total, depth, unverified, checked = 0.0, 0.0, False, False
        for iid in target_ids:
            if self.instances[iid].is_sheet:
                unverified = True
                continue
            shape, box = self._target(iid)
            checked = True
            if box is None or mbox is None or np.any(mbox[0] > box[1]) or np.any(box[0] > mbox[1]):
                continue
            vol = occ.common_volume(moved, shape)
            total += vol
            if vol <= self.cfg.common_volume_rel * max(self.part.volume, 1e-12):
                continue
            probes = transform_points(T, self.probes)
            inside = occ.points_inside(shape, probes)
            if inside.any():
                depth = max(depth, float(occ.distance_to(shape, probes[inside]).max()))
        ok = depth <= self.bands.i_max
        return ok, (total if checked else None), (depth if checked else None), unverified
```

- [ ] **Step 4: Run tests**

Run: `$PY -m pytest -q tests/unit/test_verify.py`
Expected: `6 passed`.

If the deep case's `depth` is far from 5 mm, inspect which probes are inside: the peg's bottom face samples should be 5 mm below the socket floor. Do not loosen the assertion beyond ±0.3 mm without explaining why in the commit.

- [ ] **Step 5: Commit**

```bash
git add automate/verify.py tests/unit/test_verify.py
git commit -m "feat(verify): exact interference checker with penetration depth, sheet targets flagged

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```
