# T03 — Pose solving and motion/verdict (Wave 1, parallel, pure numpy)

**Design sections:** 6 (steps 2–3), 8.1, 8.3, 8.4.
**Owns:** `automate/pose.py`, `automate/motion.py`, `tests/unit/test_pose.py`, `tests/unit/test_motion.py`.
**Uses (read-only):** `automate/model.py`, `automate/config.py`, `automate/geometry.py`, `tests/helpers.py`. No OCCT.

Public API other tasks rely on (fixed):

```python
# automate/pose.py
def kabsch(u: np.ndarray, v: np.ndarray, w: np.ndarray | None = None) -> np.ndarray   # R with R u_i ≈ v_i
def minimal_rotation(u: np.ndarray, v: np.ndarray) -> np.ndarray
def rotation_candidates(pairs: list[tuple[Surface, Surface]], bands: Bands) -> list[tuple[np.ndarray, bool]]
def translation_rows(sel_rotated: Surface, tgt: Surface) -> tuple[np.ndarray, np.ndarray]
def solve_translation(A: np.ndarray, b: np.ndarray, prefer: np.ndarray, sigma_tol: float) -> tuple[np.ndarray, np.ndarray, float]
def solve_pose(pairs: list[tuple[Surface, Surface]], bands: Bands, prefer: np.ndarray,
               rotation: np.ndarray | None = None) -> list[tuple[np.ndarray, np.ndarray, np.ndarray, float, bool]]
#   pairs = [(complemented selected node surface in PART frame, target surface in WORLD frame)]
#   prefer = desired translation along free directions (callers pass target centroid − R·selected centroid)
#   returns [(R, p, free_translations (3,k), max_residual, rotation_fixed)]

# automate/motion.py
def contact_rows(tgt: Surface, sel_samples: np.ndarray, L: float) -> np.ndarray       # (m,6), world frame
def free_twists(J: np.ndarray, sigma_tol: float = 1e-6) -> np.ndarray                 # (6,k)
def translation_basis(N: np.ndarray, tol: float = 1e-6) -> np.ndarray                 # (3,kt) orthonormal
def classify_motion(N: np.ndarray, tol: float = 1e-6) -> Motion
def verdict(min_gap: float, max_gap: float, two_sided: bool, bands: Bands) -> tuple[Verdict | None, ReasonCode | None, dict]
```

Twists are `ξ = (ω, v)`: a point x moves by `v + ω × x`. Positions inside `motion.py` are divided by `L` so rotational and translational columns are comparable; only the zero/non-zero structure is used.

---

### Task 3.1: Rotations and translations

- [ ] **Step 1: Write the failing test `tests/unit/test_pose.py`**

```python
import numpy as np
import pytest

from automate.config import load_config
from automate.geometry import complement_surface, make_T, rotation_about, transform_surface
from automate.model import Surface
from automate.pose import kabsch, minimal_rotation, rotation_candidates, solve_pose, solve_translation
from tests.helpers import square_peg

B = load_config().bands(L=17.0)
RNG = np.random.default_rng(7)


def _random_R():
    q = RNG.normal(size=4)
    q /= np.linalg.norm(q)
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def test_kabsch_recovers_rotation():
    R0 = _random_R()
    u = RNG.normal(size=(5, 3))
    assert kabsch(u, u @ R0.T) == pytest.approx(R0, abs=1e-9)


def test_minimal_rotation_maps_vector():
    u, v = np.array([1.0, 0, 0]), np.array([0, 0, -1.0])
    assert minimal_rotation(u, v) @ u == pytest.approx(v)
    assert minimal_rotation(u, -u) @ u == pytest.approx(-u)


def test_solve_translation_free_direction_and_preference():
    # two opposite vertical planes x = +-4.1 (target) vs selected at +-3.9: x centred, y and z free
    A = np.array([[1.0, 0, 0], [-1.0, 0, 0]])
    b = np.array([0.2, 0.2])          # n.p = gap terms
    p, free, res = solve_translation(A, b, prefer=np.array([9.0, 5.0, -3.0]), sigma_tol=1e-6)
    assert free.shape == (3, 2)
    assert p == pytest.approx([0.0, 5.0, -3.0])
    assert res == pytest.approx(0.2)


@pytest.mark.parametrize("seed", range(5))
def test_pose_recovery_for_square_peg(seed):
    rng = np.random.default_rng(seed)
    R0 = _random_R()
    p0 = rng.uniform(-200, 200, size=3)
    T0 = make_T(R0, p0)
    peg = square_peg(7.8)
    sel = [complement_surface(l.surface) for l in peg]
    tgt = [transform_surface(s, T0) for s in sel]                # exact socket (zero clearance)
    pairs = [(sel[0], tgt[0]), (sel[1], tgt[1])]                 # perpendicular anchor
    sols = solve_pose(pairs, B, prefer=p0)
    assert any(np.allclose(R, R0, atol=1e-9) and fixed for R, p, free, res, fixed in sols)
    R, p, free, res, fixed = [s for s in sols if np.allclose(s[0], R0, atol=1e-9)][0]
    assert free.shape[1] == 1 and abs(free[:, 0] @ (R0 @ np.array([0, 0, 1.0]))) == pytest.approx(1.0)
    assert (p - p0) @ (R0 @ np.array([1.0, 0, 0])) == pytest.approx(0.0, abs=1e-9)


def test_cylinder_axis_sign_ambiguity_gives_two_candidates():
    z = np.array([0.0, 0, 1])
    sel = [Surface("cylinder", np.zeros(3), z, 5.0, -1), Surface("plane", np.array([5.0, 0, 0]), np.array([-1.0, 0, 0]), None, 0)]
    tgt = [Surface("cylinder", np.array([10.0, 0, 0]), z, 5.0, -1), Surface("plane", np.array([15.0, 0, 0]), np.array([-1.0, 0, 0]), None, 0)]
    cands = rotation_candidates(list(zip(sel, tgt)), B)
    assert len(cands) == 2 and all(fixed for _, fixed in cands)
```

- [ ] **Step 2: Run to verify it fails**

Run: `$PY -m pytest -q tests/unit/test_pose.py`
Expected: FAIL with `ModuleNotFoundError: No module named 'automate.pose'`.

- [ ] **Step 3: Write `automate/pose.py`**

```python
"""Stage 6 maths: rotation from direction correspondences (weighted Kabsch), translation from
analytic constraint rows (least squares), free translation subspace (design 6)."""
from __future__ import annotations

import itertools
import math

import numpy as np

from automate.config import Bands
from automate.geometry import perpendicular_basis, rotation_about, unit
from automate.model import Surface


def kabsch(u: np.ndarray, v: np.ndarray, w: np.ndarray | None = None) -> np.ndarray:
    u, v = np.atleast_2d(u), np.atleast_2d(v)
    w = np.ones(len(u)) if w is None else np.asarray(w, float)
    H = (u * w[:, None]).T @ v
    U, _, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(Vt.T @ U.T)) or 1.0
    return Vt.T @ np.diag([1.0, 1.0, d]) @ U.T


def minimal_rotation(u: np.ndarray, v: np.ndarray) -> np.ndarray:
    u, v = unit(u), unit(v)
    c = float(np.clip(u @ v, -1.0, 1.0))
    axis = np.cross(u, v)
    if np.linalg.norm(axis) < 1e-12:
        if c > 0:
            return np.eye(3)
        return rotation_about(perpendicular_basis(u)[0], math.pi)
    return rotation_about(axis, math.acos(c))


def _direction_options(sel: Surface, tgt: Surface) -> list[tuple[np.ndarray, np.ndarray]]:
    if sel.stype == "plane" or sel.stype == "cone":
        return [(sel.direction, tgt.direction)]
    if sel.stype == "cylinder":
        return [(sel.direction, tgt.direction), (sel.direction, -tgt.direction)]
    return []


def rotation_candidates(pairs: list[tuple[Surface, Surface]], bands: Bands) -> list[tuple[np.ndarray, bool]]:
    """Distinct rotations aligning selected directions with target directions; bool = rotation fixed."""
    options = [_direction_options(s, t) for s, t in pairs]
    options = [o for o in options if o]
    if not options:
        return [(np.eye(3), False)]
    # axis-sign ambiguity is explored for the first 6 pairs only (2^6 combinations at most)
    limited = options[:6] + [o[:1] for o in options[6:]]
    out: list[tuple[np.ndarray, bool]] = []
    cos_ok = math.cos(2 * bands.ang_tol)
    for combo in itertools.product(*limited):
        U = np.array([c[0] for c in combo])
        V = np.array([c[1] for c in combo])
        rank = np.linalg.matrix_rank(U, tol=math.sin(bands.ang_tol))
        if rank >= 2:
            i, j = next((a, b) for a in range(len(U)) for b in range(a + 1, len(U))
                        if np.linalg.norm(np.cross(U[a], U[b])) > math.sin(bands.ang_tol))
            Ux = np.vstack([U, unit(np.cross(U[i], U[j]))])
            Vx = np.vstack([V, unit(np.cross(V[i], V[j]))])
            R, fixed = kabsch(Ux, Vx), True
        else:
            R, fixed = minimal_rotation(U[0], V[0]), False
        if np.all(np.einsum("ij,ij->i", U @ R.T, V) >= cos_ok):
            if not any(np.allclose(R, R2, atol=1e-6) for R2, _ in out):
                out.append((R, fixed))
    return out


def translation_rows(sel_rotated: Surface, tgt: Surface) -> tuple[np.ndarray, np.ndarray]:
    """Rows A, b such that A p = b places the rotated selected surface on the target surface."""
    s, t = sel_rotated, tgt
    if s.stype == "plane":
        n = t.direction
        return n[None, :], np.array([n @ (t.point - s.point)])
    if s.stype == "cylinder":
        e1, e2 = perpendicular_basis(t.direction)
        d = t.point - s.point
        return np.vstack([e1, e2]), np.array([e1 @ d, e2 @ d])
    if s.stype in ("cone", "sphere"):
        return np.eye(3), t.point - s.point
    raise ValueError(f"no translation rows for {s.stype}")


def solve_translation(A: np.ndarray, b: np.ndarray, prefer: np.ndarray, sigma_tol: float) -> tuple[np.ndarray, np.ndarray, float]:
    A = np.atleast_2d(A)
    U, s, Vt = np.linalg.svd(A, full_matrices=True)
    smax = s[0] if len(s) else 0.0
    rank = int(np.sum(s > sigma_tol * max(1.0, smax)))
    p0 = np.linalg.lstsq(A, b, rcond=None)[0] if rank else np.zeros(3)
    F = Vt[rank:].T                                    # (3, 3-rank) free translation directions
    p = p0 + F @ (F.T @ (np.asarray(prefer, float) - p0))
    res = float(np.max(np.abs(A @ p - b))) if len(b) else 0.0
    return p, F, res


def _rotated(s: Surface, R: np.ndarray) -> Surface:
    return Surface(s.stype, R @ s.point, None if s.direction is None else R @ s.direction, s.size, s.convexity)


def solve_pose(pairs: list[tuple[Surface, Surface]], bands: Bands, prefer: np.ndarray,
               rotation: np.ndarray | None = None) -> list[tuple[np.ndarray, np.ndarray, np.ndarray, float, bool]]:
    rots = [(rotation, True)] if rotation is not None else rotation_candidates(pairs, bands)
    out = []
    for R, fixed in rots:
        rows, rhs = [], []
        for s, t in pairs:
            A, b = translation_rows(_rotated(s, R), t)
            rows.append(A)
            rhs.append(b)
        p, F, res = solve_translation(np.vstack(rows), np.concatenate(rhs), prefer, bands.sigma_tol)
        out.append((R, p, F, res, fixed))
    return out
```

- [ ] **Step 4: Run tests**

Run: `$PY -m pytest -q tests/unit/test_pose.py`
Expected: `9 passed` (the parametrised test counts 5).

Note on `prefer`: `test_pose_recovery_for_square_peg` passes `prefer=p0`, so the free (axial) component equals `p0`'s. Callers in T06 pass `target centroid − R·selected centroid` instead.

- [ ] **Step 5: Commit**

```bash
git add automate/pose.py tests/unit/test_pose.py
git commit -m "feat(pose): Kabsch rotation candidates, least-squares translation with free subspace

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task 3.2: Mobility, motion classes and the verdict

- [ ] **Step 1: Write the failing test `tests/unit/test_motion.py`**

```python
import numpy as np
import pytest

from automate.config import load_config
from automate.model import Motion, ReasonCode, Surface, Verdict
from automate.motion import classify_motion, contact_rows, free_twists, translation_basis, verdict
from tests.helpers import cylinder_patch, plane_patch, sphere_patch, square_socket

B = load_config().bands(L=17.0)
L = 17.0
Z = np.array([0.0, 0, 1])


def _N(contacts):
    J = np.vstack([contact_rows(lf.surface, lf.samples, L) for lf in contacts])
    return free_twists(J)


def test_square_socket_is_prismatic_along_axis():
    N = _N(square_socket(8.2))
    assert classify_motion(N) == Motion.PRISMATIC
    t = translation_basis(N)
    assert t.shape == (3, 1) and abs(t[:, 0] @ Z) == pytest.approx(1.0)


def test_pin_in_hole_is_cylindrical():
    assert classify_motion(_N([cylinder_patch([5, 5, 0], Z, 4.0, 20.0, -1)])) == Motion.CYLINDRICAL


def test_ball_is_spherical():
    assert classify_motion(_N([sphere_patch([1, 2, 3], 5.0, -1)])) == Motion.SPHERICAL


def test_plate_on_plane_is_planar():
    assert classify_motion(_N([plane_patch([0, 0, 0], Z, 30, 30)])) == Motion.PLANAR


def test_cone_seat_is_revolute():
    cone = Surface("cone", np.array([0, 0, 0.0]), Z, np.radians(4), -1)
    pts = np.array([[np.cos(a) * 10 * np.tan(np.radians(4)) * 3, np.sin(a) * 10 * np.tan(np.radians(4)) * 3, 30.0]
                    for a in np.linspace(0, 2 * np.pi, 12, endpoint=False)])
    assert classify_motion(free_twists(contact_rows(cone, pts, L))) == Motion.REVOLUTE


def test_d_shaft_prismatic_and_with_shoulder_fixed():
    bore = cylinder_patch([0, 0, 0], Z, 12.0, 25.0, +1)
    flat = plane_patch([10.5, 0, 0], [1.0, 0, 0], 25.0, 8.0, u_dir=Z)
    assert classify_motion(_N([bore, flat])) == Motion.PRISMATIC
    shoulder = plane_patch([0, 0, -12.5], -Z, 40.0, 40.0)
    assert classify_motion(_N([bore, flat, shoulder])) == Motion.FIXED


def test_screw_like_twist_is_other():
    w = np.array([0, 0, 1.0])
    N = np.concatenate([w, np.array([0, 0, 0.3])])[:, None]   # rotation + translation along same axis, 1-dim
    assert classify_motion(N) == Motion.OTHER


@pytest.mark.parametrize("mn,mx,two,expect,reason,zero", [
    (0.18, 0.22, False, Verdict.EXACT_FIT, None, False),           # lathe key: 0.2 mm clearance, one-sided
    (0.0, 0.0, True, Verdict.SLIDING_FIT, None, True),             # vice drawn touching
    (0.0, 0.1, True, Verdict.SLIDING_FIT, None, False),            # vice with 0.1 mm clearance
    (0.0, 0.0, False, Verdict.EXACT_FIT, None, False),             # seated, zero gap
    (-0.05, -0.05, False, Verdict.INTERFERENCE_FIT, None, False),  # press fit
    (0.0, 0.8, False, None, ReasonCode.GAP_OUT_OF_BAND, False),
    (-0.3, 0.0, False, None, ReasonCode.INTERFERENCE, False),
])
def test_verdict_table(mn, mx, two, expect, reason, zero):
    v, r, flags = verdict(mn, mx, two, B)
    assert (v, r) == (expect, reason)
    if v is not None:
        assert flags["modelled_zero_gap"] is zero
```

- [ ] **Step 2: Run to verify it fails**

Run: `$PY -m pytest -q tests/unit/test_motion.py`
Expected: FAIL with `ModuleNotFoundError: No module named 'automate.motion'`.

- [ ] **Step 3: Write `automate/motion.py`**

```python
"""Stage 8 maths: contact Jacobian, free twists, kinematic-pair classification and the
motion-first fit verdict (design 8)."""
from __future__ import annotations

import numpy as np

from automate.config import Bands
from automate.geometry import perpendicular_basis
from automate.model import Motion, ReasonCode, Surface, Verdict


def _skew(v: np.ndarray) -> np.ndarray:
    return np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])


def _spread_points(pts: np.ndarray) -> np.ndarray:
    """Up to 3 well-spread, non-collinear points from a sample set."""
    if len(pts) <= 3:
        return pts
    p0 = pts[np.argmax(np.linalg.norm(pts - pts.mean(axis=0), axis=1))]
    p1 = pts[np.argmax(np.linalg.norm(pts - p0, axis=1))]
    d = p1 - p0
    nd = np.linalg.norm(d)
    if nd < 1e-12:
        return pts[:1]
    off = np.linalg.norm(np.cross(pts - p0, d / nd), axis=1)
    if off.max() < 1e-9:
        return np.array([p0, p1])
    return np.array([p0, p1, pts[np.argmax(off)]])


def _plane_rows(points: np.ndarray, n: np.ndarray) -> np.ndarray:
    return np.array([np.concatenate([np.cross(x, n), n]) for x in points])


def _axis_rows(c1: np.ndarray, c2: np.ndarray, a: np.ndarray) -> np.ndarray:
    e1, e2 = perpendicular_basis(a)
    return np.array([np.concatenate([np.cross(x, e), e]) for x in (c1, c2) for e in (e1, e2)])


def _point_rows(s: np.ndarray) -> np.ndarray:
    # point s fixed: v + w x s = 0  <=>  v - [s]x w = 0
    return np.hstack([-_skew(s), np.eye(3)])


def contact_rows(tgt: Surface, sel_samples: np.ndarray, L: float) -> np.ndarray:
    """Bilateral contact constraints of one contact (target surface, contact sample points), world frame,
    positions scaled by 1/L."""
    pts = np.atleast_2d(sel_samples) / L
    if tgt.stype == "plane":
        return _plane_rows(_spread_points(pts), tgt.direction)
    a = tgt.direction
    if tgt.stype == "cylinder":
        c = tgt.point / L
        t = (pts - c) @ a
        return _axis_rows(c + a * t.min(), c + a * t.max(), a)
    if tgt.stype == "cone":
        apex = tgt.point / L
        t = max(float(np.max((pts - apex) @ a)), 1e-3)
        return np.vstack([_point_rows(apex), _axis_rows(apex, apex + a * t, a)])
    if tgt.stype == "sphere":
        return _point_rows(tgt.point / L)
    return np.zeros((0, 6))


def free_twists(J: np.ndarray, sigma_tol: float = 1e-6) -> np.ndarray:
    if J.size == 0:
        return np.eye(6)
    _, s, Vt = np.linalg.svd(J, full_matrices=True)
    rank = int(np.sum(s > sigma_tol * max(1.0, s[0])))
    return Vt[rank:].T


def _orth(M: np.ndarray, tol: float) -> np.ndarray:
    if M.size == 0:
        return np.zeros((M.shape[0], 0))
    U, s, _ = np.linalg.svd(M, full_matrices=False)
    return U[:, s > tol * max(1.0, s[0] if len(s) else 0.0)]


def translation_basis(N: np.ndarray, tol: float = 1e-6) -> np.ndarray:
    """Orthonormal basis of the pure translations (w = 0) contained in the free-twist space N."""
    if N.shape[1] == 0:
        return np.zeros((3, 0))
    _, s, Vt = np.linalg.svd(N[:3], full_matrices=True)
    rank = int(np.sum(s > tol))
    C = Vt[rank:].T
    return _orth(N[3:] @ C, tol)


def classify_motion(N: np.ndarray, tol: float = 1e-6) -> Motion:
    k = N.shape[1]
    if k == 0:
        return Motion.FIXED
    T = translation_basis(N, tol)
    kt = T.shape[1]
    W = _orth(N[:3], tol)
    kr = W.shape[1]
    if k == 1:
        if kt == 1:
            return Motion.PRISMATIC
        w, v = N[:3, 0], N[3:, 0]
        return Motion.REVOLUTE if abs(w @ v) <= tol * max(1.0, np.linalg.norm(w) * np.linalg.norm(v)) * 1e3 else Motion.OTHER
    if k == 2 and kt == 1 and kr == 1:
        return Motion.CYLINDRICAL if abs(W[:, 0] @ T[:, 0]) >= 1 - 1e-6 else Motion.OTHER
    if k == 3 and kt == 2 and kr == 1:
        return Motion.PLANAR if np.all(np.abs(T.T @ W[:, 0]) <= 1e-6) else Motion.OTHER
    if k == 3 and kt == 0 and kr == 3:
        return Motion.SPHERICAL
    return Motion.OTHER


def verdict(min_gap: float, max_gap: float, two_sided: bool, bands: Bands) -> tuple[Verdict | None, ReasonCode | None, dict]:
    """Motion-first verdict (design 8.4)."""
    if max_gap > bands.g_max:
        return None, ReasonCode.GAP_OUT_OF_BAND, {}
    if min_gap < -bands.i_max:
        return None, ReasonCode.INTERFERENCE, {}
    if min_gap < -bands.eps_exact:
        return Verdict.INTERFERENCE_FIT, None, {"modelled_zero_gap": False}
    if two_sided:
        zero = max(abs(min_gap), abs(max_gap)) <= bands.eps_exact
        return Verdict.SLIDING_FIT, None, {"modelled_zero_gap": zero}
    return Verdict.EXACT_FIT, None, {"modelled_zero_gap": False}
```

- [ ] **Step 4: Run tests**

Run: `$PY -m pytest -q tests/unit/test_motion.py`
Expected: `14 passed`. If `test_cone_seat_is_revolute` reports `OTHER`, print `N` and check the REVOLUTE pitch test (`w · v` should be ~0 for a rotation about an axis through the apex); fix `classify_motion`, not the test.

- [ ] **Step 5: Commit**

```bash
git add automate/motion.py tests/unit/test_motion.py
git commit -m "feat(motion): contact Jacobian, kinematic-pair classes, motion-first verdict

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```
