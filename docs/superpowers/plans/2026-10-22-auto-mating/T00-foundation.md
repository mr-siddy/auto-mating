# T00 — Foundation (Wave 0, controller, serial)

**Design sections:** 2, 3, 4.1, 10, 15.
**Owns:** `pyproject.toml`, `.gitignore`, `config/default.yaml`, `automate/__init__.py`, `automate/config.py`, `automate/model.py`, `automate/geometry.py`, `automate/occ.py`, `automate/cli.py`, `tests/__init__.py`, `tests/conftest.py`, `tests/helpers.py`, `tests/unit/__init__.py`, `tests/scenario/__init__.py`, `tests/unit/test_config.py`, `tests/unit/test_geometry.py`, `tests/unit/test_occ.py`, `tests/unit/test_cli.py`.

Every later task depends on the contracts defined here. Do not start Wave 1 until all T00 tests pass.

---

### Task 0.1: Project skeleton and environment

- [ ] **Step 1: Create the venv (already done once; idempotent)**

```bash
cd /Users/sidgraph/cad_design/automate
uv venv -q --python /Users/sidgraph/miniconda3/bin/python3.12 .venv 2>/dev/null || true
uv pip install -q --python .venv/bin/python "build123d==0.13.0" "cadquery-ocp-novtk==8.0.1.1.0" numpy scipy shapely trimesh pyyaml pytest matplotlib
```

Expected: no output, exit 0.

- [ ] **Step 2: Write `pyproject.toml`**

```toml
[project]
name = "automate"
version = "0.1.0"
description = "Find every place in a STEP assembly where a selected group of faces fits or mates"
requires-python = ">=3.12,<3.13"
dependencies = [
  "build123d==0.13.0",
  "cadquery-ocp-novtk==8.0.1.1.0",
  "numpy>=2.2",
  "scipy>=1.15",
  "shapely>=2.1",
  "trimesh>=4.6",
  "pyyaml>=6.0",
  "matplotlib>=3.10",
]

[project.optional-dependencies]
dev = ["pytest>=8"]

[project.scripts]
automate = "automate.cli:main"

[build-system]
requires = ["setuptools>=69"]
build-backend = "setuptools.build_meta"

[tool.setuptools.packages.find]
include = ["automate*"]

[tool.pytest.ini_options]
pythonpath = ["."]
testpaths = ["tests"]
markers = ["lathe: needs the WM290V lathe STEP (slow)"]
```

- [ ] **Step 3: Write `.gitignore`**

```text
.venv/
__pycache__/
*.pyc
.pytest_cache/
/outputs/tmp/
/fixtures/generated/
```

- [ ] **Step 4: Write `config/default.yaml`**

```yaml
# All lengths mm, all angles degrees. Effective linear tolerance = max(lin_tol, 10 * model tolerance).
lin_tol: 0.005
ang_tol: 0.5
sigma_tol: 1.0e-6               # singular-value threshold for free subspaces (dimensionless)
tol_canonical: 0.01             # max deviation for B-spline -> analytic recognition
exact_gap_abs: 0.02             # eps_exact = max(abs, rel * L)
exact_gap_rel: 0.002
clearance_abs: 0.5              # g_max = max(abs, rel * L)
clearance_rel: 0.03
interference_abs: 0.1           # i_max = max(abs, rel * L)
interference_rel: 0.005
common_volume_rel: 1.0e-4       # common volume below this fraction of the part volume is ignored
overlap_min: 0.5                # min fraction of each selected face in contact
slide_abs: 2.0                  # delta(u) = max(abs, rel * extent of selected faces along u)
slide_rel: 0.5
travel_max_L: 20                # travel search limit in multiples of L
n_samples_per_face: 256
mesh_linear_deflection: 0.1
mesh_angular_deflection: 0.3
include_self_shape: false       # true: instances of the selected part's own shape are also targets
max_hypotheses_per_instance: 20000
max_rejections_logged: 20       # per (instance, reason); the rest are only counted
```

- [ ] **Step 5: Create empty package/test markers**

```bash
mkdir -p automate tests/unit tests/scenario fixtures outputs
: > automate/__init__.py; : > tests/__init__.py; : > tests/unit/__init__.py; : > tests/scenario/__init__.py
```

- [ ] **Step 6: Commit**

```bash
git add pyproject.toml .gitignore config/default.yaml automate/__init__.py tests/__init__.py tests/unit/__init__.py tests/scenario/__init__.py
git commit -m "chore: project skeleton, pinned environment, default config

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task 0.2: Typed config and tolerance bands

**Files:** Create `automate/config.py`, `tests/unit/test_config.py`.

- [ ] **Step 1: Write the failing test `tests/unit/test_config.py`**

```python
import math

import pytest

from automate.config import load_config


def test_default_config_loads_and_bands_scale_with_L():
    cfg = load_config()
    b = cfg.bands(L=17.0)
    assert b.eps_exact == pytest.approx(0.034)       # max(0.02, 0.002*17)
    assert b.g_max == pytest.approx(0.51)            # max(0.5, 0.03*17)
    assert b.i_max == pytest.approx(0.1)             # max(0.1, 0.005*17)
    assert b.ang_tol == pytest.approx(math.radians(0.5))
    assert b.lin_tol == pytest.approx(0.005)
    assert b.delta(13.0) == pytest.approx(6.5)       # max(2, 0.5*13)
    assert b.delta(1.0) == pytest.approx(2.0)


def test_model_tolerance_raises_linear_tolerance():
    assert load_config().bands(L=10.0, model_tol=0.01).lin_tol == pytest.approx(0.1)


def test_unknown_or_missing_keys_rejected(tmp_path):
    p = tmp_path / "bad.yaml"
    p.write_text("lin_tol: 0.1\n")
    with pytest.raises(ValueError, match="missing"):
        load_config(p)


def test_digest_is_stable():
    assert load_config().digest() == load_config().digest()
```

- [ ] **Step 2: Run it to verify it fails**

Run: `$PY -m pytest -q tests/unit/test_config.py`
Expected: FAIL with `ModuleNotFoundError: No module named 'automate.config'`.

- [ ] **Step 3: Write `automate/config.py`**

```python
"""Typed configuration. Every threshold lives in config/default.yaml, never in code."""
from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict, dataclass, fields
from pathlib import Path

import yaml

DEFAULT_CONFIG = Path(__file__).resolve().parent.parent / "config" / "default.yaml"


@dataclass(frozen=True)
class Bands:
    """Tolerance bands for one selection, scaled by its feature size L (design 8.3)."""

    L: float
    lin_tol: float
    ang_tol: float  # radians
    eps_exact: float
    g_max: float
    i_max: float
    overlap_min: float
    slide_abs: float
    slide_rel: float
    sigma_tol: float

    def delta(self, extent_along_u: float) -> float:
        """Minimum two-sided travel that counts as sliding along a direction."""
        return max(self.slide_abs, self.slide_rel * extent_along_u)

    def as_dict(self) -> dict[str, float]:
        return asdict(self)


@dataclass(frozen=True)
class Config:
    lin_tol: float
    ang_tol: float
    sigma_tol: float
    tol_canonical: float
    exact_gap_abs: float
    exact_gap_rel: float
    clearance_abs: float
    clearance_rel: float
    interference_abs: float
    interference_rel: float
    common_volume_rel: float
    overlap_min: float
    slide_abs: float
    slide_rel: float
    travel_max_L: float
    n_samples_per_face: int
    mesh_linear_deflection: float
    mesh_angular_deflection: float
    include_self_shape: bool
    max_hypotheses_per_instance: int
    max_rejections_logged: int

    def bands(self, L: float, model_tol: float = 0.0) -> Bands:
        return Bands(
            L=L,
            lin_tol=max(self.lin_tol, 10.0 * model_tol),
            ang_tol=math.radians(self.ang_tol),
            eps_exact=max(self.exact_gap_abs, self.exact_gap_rel * L),
            g_max=max(self.clearance_abs, self.clearance_rel * L),
            i_max=max(self.interference_abs, self.interference_rel * L),
            overlap_min=self.overlap_min,
            slide_abs=self.slide_abs,
            slide_rel=self.slide_rel,
            sigma_tol=self.sigma_tol,
        )

    def digest(self) -> str:
        return hashlib.sha256(json.dumps(asdict(self), sort_keys=True).encode()).hexdigest()[:12]


def load_config(path: str | Path | None = None) -> Config:
    data = yaml.safe_load(Path(path or DEFAULT_CONFIG).read_text()) or {}
    names = {f.name for f in fields(Config)}
    unknown, missing = set(data) - names, names - set(data)
    if unknown or missing:
        raise ValueError(f"config keys: unknown={sorted(unknown)} missing={sorted(missing)}")
    return Config(**data)
```

- [ ] **Step 4: Run tests**

Run: `$PY -m pytest -q tests/unit/test_config.py`
Expected: `4 passed`.

- [ ] **Step 5: Commit**

```bash
git add automate/config.py tests/unit/test_config.py
git commit -m "feat(config): typed config and L-scaled tolerance bands

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task 0.3: Data model (shared contract)

**Files:** Create `automate/model.py`. (Exercised by every later test; no separate test file.)

- [ ] **Step 1: Write `automate/model.py`**

```python
"""Shared data model. Plain dataclasses + numpy; no OCP imports.

Frames: geometry inside FaceFeature/LogicalFace/Instance is in the PART frame unless a function
says otherwise. Instance.world maps part -> world. A Hypothesis pose maps the SELECTED part's frame
-> world.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any

import numpy as np

ANALYTIC = ("plane", "cylinder", "cone", "sphere")  # matchable surface types


@dataclass(frozen=True, eq=False)
class Surface:
    """Analytic surface description.

    stype      "plane" | "cylinder" | "cone" | "sphere" | "torus" | "freeform"
    point      plane: a point on it | cylinder: a point on the axis | cone: apex | sphere: centre
               | torus/freeform: face centroid
    direction  plane: OUTWARD unit normal | cylinder: unit axis (sign arbitrary)
               | cone: unit axis from apex towards the opening | sphere/torus/freeform: None
    size       cylinder/sphere: radius | cone: half-angle (radians, > 0) | otherwise None
    convexity  +1 convex (shaft, ball, male cone) | -1 concave (hole, socket) | 0 plane/unknown
    """

    stype: str
    point: np.ndarray
    direction: np.ndarray | None
    size: float | None
    convexity: int


@dataclass(frozen=True, eq=False)
class FaceFeature:
    face_id: int                 # 0-based TopExp.MapShapes(FACE) index in its part
    surface: Surface
    area: float
    centroid: np.ndarray         # (3,)
    verts: np.ndarray            # (n,3) mesh vertices
    tris: np.ndarray             # (m,3) int, wound so the triangle normal points OUTWARD
    samples: np.ndarray          # (k,3) area-weighted sample points on the face
    weights: np.ndarray          # (k,) sample areas, summing to `area`
    normals: np.ndarray          # (k,3) outward unit normals at the samples


@dataclass(frozen=True, eq=False)
class LogicalFace:
    """One or more edge-adjacent faces of a part lying on the same analytic surface."""

    lid: int
    members: tuple[int, ...]     # face_ids
    surface: Surface
    area: float
    verts: np.ndarray
    tris: np.ndarray
    samples: np.ndarray
    weights: np.ndarray
    normals: np.ndarray
    lo: np.ndarray               # bbox min of verts
    hi: np.ndarray               # bbox max of verts


@dataclass(eq=False)
class Instance:
    instance_id: str             # unique path below the root, e.g. "TOS Svitavy 125.1/Assem1.1/Key.1"
    product: str
    world: np.ndarray            # (4,4) part -> world
    is_sheet: bool               # faces but no solid (e.g. a surface-model motor)
    shape: Any                   # OCP TopoDS_Shape in the part frame; opaque outside occ.py/verify.py
    faces: list[FaceFeature]
    logical: list[LogicalFace]
    face_to_lid: dict[int, int]
    model_tol: float
    volume: float
    area: float
    shape_key: str               # featurisation cache key (equal geometry in the same part frame)


@dataclass(frozen=True)
class Relation:
    """Pose-invariant relation between two surfaces, computed for an ORDERED pair (design 5)."""

    kind: str                    # e.g. "plane-plane", "axis-plane", "axis-axis", "sphere-plane"
    cos: float                   # angle measure (signed for plane-plane, absolute otherwise)
    dist: float | None           # signed offset / distance when defined, else None
    apex: float | None = None    # cone-cone apex separation along the shared axis


@dataclass(eq=False)
class Descriptor:
    selected: list[LogicalFace]          # part frame, natural orientation
    nodes: list[LogicalFace]             # complemented copies of `selected` (same order)
    node_face_ids: list[list[int]]       # original selected face ids per node
    relations: dict[tuple[int, int], Relation]  # every ordered pair i != j
    symmetries: list[tuple[int, ...]]    # node permutations preserving all relations (incl. identity)
    L: float                             # bbox diagonal of the selected faces
    skipped_face_ids: list[int]          # selected faces of unsupported type (torus/freeform)
    degenerate: bool                     # cannot fix a pose (e.g. a single plane)


class ReasonCode(str, Enum):
    RELATION_MISMATCH = "RELATION_MISMATCH"
    INCOMPLETE_COVERAGE = "INCOMPLETE_COVERAGE"
    GAP_OUT_OF_BAND = "GAP_OUT_OF_BAND"
    NORMALS_NOT_OPPOSED = "NORMALS_NOT_OPPOSED"
    LOW_OVERLAP = "LOW_OVERLAP"
    INTERFERENCE = "INTERFERENCE"
    DUPLICATE = "DUPLICATE"


REASON_ORDER = [
    ReasonCode.RELATION_MISMATCH,
    ReasonCode.INCOMPLETE_COVERAGE,
    ReasonCode.GAP_OUT_OF_BAND,
    ReasonCode.NORMALS_NOT_OPPOSED,
    ReasonCode.LOW_OVERLAP,
    ReasonCode.INTERFERENCE,
]


class Verdict(str, Enum):
    EXACT_FIT = "EXACT_FIT"
    SLIDING_FIT = "SLIDING_FIT"
    INTERFERENCE_FIT = "INTERFERENCE_FIT"


class Motion(str, Enum):
    FIXED = "FIXED"
    PRISMATIC = "PRISMATIC"
    REVOLUTE = "REVOLUTE"
    CYLINDRICAL = "CYLINDRICAL"
    PLANAR = "PLANAR"
    SPHERICAL = "SPHERICAL"
    OTHER = "OTHER"


class RunStatus(str, Enum):
    OK = "OK"
    NO_MATCH = "NO_MATCH"
    DEGENERATE_SELECTION = "DEGENERATE_SELECTION"
    UNSUPPORTED_SELECTION = "UNSUPPORTED_SELECTION"
    INPUT_ERROR = "INPUT_ERROR"


@dataclass(eq=False)
class Hypothesis:
    R: np.ndarray                                  # (3,3) selected part frame -> world
    p: np.ndarray                                  # (3,)
    corr: dict[int, list[tuple[str, int]]]         # node index -> [(instance_id, target lid)]
    rotation_fixed: bool                           # False: rotation about one axis was undetermined
    residual: float                                # max |pose constraint residual| (mm)

    @property
    def T(self) -> np.ndarray:
        T = np.eye(4)
        T[:3, :3] = self.R
        T[:3, 3] = self.p
        return T

    @property
    def instance_ids(self) -> list[str]:
        return sorted({iid for targets in self.corr.values() for iid, _ in targets})


@dataclass
class FaceEvidence:
    overlap: float               # fraction of the selected face's area in contact
    gap_mean: float              # signed, + = clearance, - = overlap (mm)
    gap_std: float
    gap_min: float
    gap_max: float
    normal_opposition: float     # mean of -(n_selected . n_target); 1 = perfectly opposed


@dataclass
class Evidence:
    per_node: dict[int, FaceEvidence]
    interference_volume: float | None    # None when not checked (sheet target)
    interference_depth: float | None
    unverified_interference: bool        # True if any target was a sheet body


@dataclass
class TravelInterval:
    direction: np.ndarray        # (3,) unit, world
    t_minus: float               # max travel along -direction from the seated pose (>= 0)
    t_plus: float                # max travel along +direction (>= 0)


@dataclass
class Match:
    instances: list[str]
    products: list[str]
    target_faces: dict[str, list[int]]                 # instance -> contacted face ids (its own numbering)
    correspondence: dict[int, list[tuple[str, int]]]   # selected face id -> [(instance, target face id)]
    transform: np.ndarray                              # (4,4) selected part -> world, seated pose
    verdict: Verdict
    motion: Motion
    flags: dict[str, bool]
    travel: list[TravelInterval]
    per_face: dict[int, FaceEvidence]                  # keyed by selected face id (first member of node)
    interference_volume: float | None
    score: float


@dataclass
class Rejection:
    reason: ReasonCode
    instances: list[str]
    target_faces: dict[str, list[int]]
    measured: dict[str, float] = field(default_factory=dict)
    thresholds: dict[str, float] = field(default_factory=dict)
```

- [ ] **Step 2: Verify it imports**

Run: `$PY -c "import automate.model as m; print(m.Verdict.EXACT_FIT.value)"`
Expected: `EXACT_FIT`

- [ ] **Step 3: Commit**

```bash
git add automate/model.py
git commit -m "feat(model): shared data model and enums

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task 0.4: Pure geometry helpers (shared contract)

**Files:** Create `automate/geometry.py`, `tests/helpers.py`, `tests/unit/test_geometry.py`.

- [ ] **Step 1: Write the failing test `tests/unit/test_geometry.py`**

```python
import numpy as np
import pytest

from automate.geometry import (
    analytic_normals, complement_lf, complement_surface, line_distance, make_T, perpendicular_basis,
    project_to_surface, rotation_about, surface_distance, transform_lf, transform_points, transform_surface,
)
from automate.model import Surface
from tests.helpers import lf_from_surface

Z = np.array([0.0, 0.0, 1.0])


def test_cylinder_distance_sign_hole_vs_shaft():
    shaft = Surface("cylinder", np.zeros(3), Z, 5.0, +1)
    hole = Surface("cylinder", np.zeros(3), Z, 5.2, -1)
    pts = np.array([[5.0, 0, 0], [5.1, 0, 0]])
    # shaft: outside the material is rho > r
    assert surface_distance(shaft, pts) == pytest.approx([0.0, 0.1])
    # hole: outside the material is rho < r (towards the axis)
    assert surface_distance(hole, pts) == pytest.approx([0.2, 0.1])


def test_plane_and_sphere_and_cone_distance():
    plane = Surface("plane", np.zeros(3), Z, None, 0)
    assert surface_distance(plane, np.array([[1, 2, 0.3]])) == pytest.approx([0.3])
    ball = Surface("sphere", np.zeros(3), None, 2.0, +1)
    assert surface_distance(ball, np.array([[0, 0, 3.0]])) == pytest.approx([1.0])
    cone = Surface("cone", np.zeros(3), Z, np.radians(45), +1)          # apex at origin, opening +z
    p_on = np.array([[1.0, 0, 1.0]])
    assert surface_distance(cone, p_on) == pytest.approx([0.0], abs=1e-12)


def test_analytic_normals_point_outward():
    hole = Surface("cylinder", np.zeros(3), Z, 5.0, -1)
    n = analytic_normals(hole, np.array([[5.0, 0, 3]]))
    assert n[0] == pytest.approx([-1, 0, 0])
    ball = Surface("sphere", np.zeros(3), None, 1.0, +1)
    assert analytic_normals(ball, np.array([[0, 2.0, 0]]))[0] == pytest.approx([0, 1, 0])


def test_project_to_surface_lands_on_surface():
    hole = Surface("cylinder", np.zeros(3), Z, 5.0, -1)
    q = project_to_surface(hole, np.array([[3.0, 4.0, 7.0], [1.0, 0, 0]]))
    assert np.linalg.norm(q[:, :2], axis=1) == pytest.approx([5.0, 5.0])


def test_transform_and_complement():
    R = rotation_about(np.array([1.0, 0, 0]), np.pi / 2)
    T = make_T(R, np.array([1.0, 2, 3]))
    plane = Surface("plane", np.zeros(3), Z, None, 0)
    moved = transform_surface(plane, T)
    assert moved.direction == pytest.approx([0, -1, 0])
    assert moved.point == pytest.approx([1, 2, 3])
    assert complement_surface(plane).direction == pytest.approx([0, 0, -1])
    shaft = Surface("cylinder", np.zeros(3), Z, 5.0, +1)
    assert complement_surface(shaft).convexity == -1
    lf = lf_from_surface(plane, lid=0)
    clf = complement_lf(lf)
    assert clf.normals[0] == pytest.approx([0, 0, -1])
    tlf = transform_lf(lf, T)
    assert tlf.samples == pytest.approx(transform_points(T, lf.samples))


def test_line_distance_and_basis():
    assert line_distance(np.zeros(3), Z, np.array([3.0, 4, 0]), Z) == pytest.approx(5.0)
    assert line_distance(np.zeros(3), Z, np.array([0, 0, 1.0]), np.array([1.0, 0, 0])) == pytest.approx(0.0)
    e1, e2 = perpendicular_basis(Z)
    assert abs(e1 @ Z) < 1e-12 and abs(e2 @ Z) < 1e-12 and abs(e1 @ e2) < 1e-12
```

- [ ] **Step 2: Run to verify it fails**

Run: `$PY -m pytest -q tests/unit/test_geometry.py`
Expected: FAIL with `ModuleNotFoundError: No module named 'automate.geometry'`.

- [ ] **Step 3: Write `automate/geometry.py`**

```python
"""Pure-numpy geometry on analytic surfaces and logical faces. No OCP imports."""
from __future__ import annotations

from dataclasses import replace

import numpy as np

from automate.model import LogicalFace, Surface


def unit(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, dtype=float)
    n = np.linalg.norm(v)
    return v / n if n > 0 else v


def make_T(R: np.ndarray, p: np.ndarray) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = p
    return T


def transform_points(T: np.ndarray, pts: np.ndarray) -> np.ndarray:
    pts = np.atleast_2d(np.asarray(pts, dtype=float))
    return pts @ T[:3, :3].T + T[:3, 3]


def transform_dirs(T: np.ndarray, dirs: np.ndarray) -> np.ndarray:
    return np.atleast_2d(np.asarray(dirs, dtype=float)) @ T[:3, :3].T


def rotation_about(axis: np.ndarray, angle: float) -> np.ndarray:
    """Rodrigues rotation matrix."""
    k = unit(axis)
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(angle) * K + (1 - np.cos(angle)) * K @ K


def perpendicular_basis(a: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Two unit vectors orthogonal to `a` and to each other (deterministic)."""
    a = unit(a)
    helper = np.array([1.0, 0, 0]) if abs(a[0]) < 0.9 else np.array([0, 1.0, 0])
    e1 = unit(np.cross(a, helper))
    return e1, np.cross(a, e1)


def line_distance(p1: np.ndarray, a1: np.ndarray, p2: np.ndarray, a2: np.ndarray) -> float:
    """Distance between two infinite lines (parallel-aware)."""
    a1, a2 = unit(a1), unit(a2)
    w = np.asarray(p2, float) - np.asarray(p1, float)
    c = np.cross(a1, a2)
    if np.linalg.norm(c) < 1e-9:
        return float(np.linalg.norm(w - a1 * (w @ a1)))
    return float(abs(w @ c) / np.linalg.norm(c))


def _radial(s: Surface, pts: np.ndarray):
    a = s.direction
    w = pts - s.point
    t = w @ a
    r = w - np.outer(t, a)
    rho = np.linalg.norm(r, axis=1)
    rhat = r / np.where(rho > 1e-12, rho, 1.0)[:, None]
    return t, rho, rhat


def surface_distance(s: Surface, pts: np.ndarray) -> np.ndarray:
    """Signed distance of points to the surface, positive on the OUTWARD-normal side
    (i.e. outside the material the surface bounds)."""
    pts = np.atleast_2d(np.asarray(pts, dtype=float))
    if s.stype == "plane":
        return (pts - s.point) @ s.direction
    if s.stype == "cylinder":
        _, rho, _ = _radial(s, pts)
        return s.convexity * (rho - s.size)
    if s.stype == "cone":
        t, rho, _ = _radial(s, pts)
        return s.convexity * (rho * np.cos(s.size) - t * np.sin(s.size))
    if s.stype == "sphere":
        return s.convexity * (np.linalg.norm(pts - s.point, axis=1) - s.size)
    raise ValueError(f"no analytic distance for {s.stype}")


def analytic_normals(s: Surface, pts: np.ndarray) -> np.ndarray:
    """Outward unit normals of the surface at (or near) the given points."""
    pts = np.atleast_2d(np.asarray(pts, dtype=float))
    if s.stype == "plane":
        return np.tile(s.direction, (len(pts), 1))
    if s.stype == "cylinder":
        _, _, rhat = _radial(s, pts)
        return s.convexity * rhat
    if s.stype == "cone":
        _, _, rhat = _radial(s, pts)
        return s.convexity * (rhat * np.cos(s.size) - np.outer(np.ones(len(pts)), s.direction) * np.sin(s.size))
    if s.stype == "sphere":
        d = pts - s.point
        return s.convexity * d / np.linalg.norm(d, axis=1)[:, None]
    raise ValueError(f"no analytic normal for {s.stype}")


def project_to_surface(s: Surface, pts: np.ndarray) -> np.ndarray:
    pts = np.atleast_2d(np.asarray(pts, dtype=float))
    return pts - surface_distance(s, pts)[:, None] * analytic_normals(s, pts)


def transform_surface(s: Surface, T: np.ndarray) -> Surface:
    point = transform_points(T, s.point)[0]
    direction = None if s.direction is None else unit(transform_dirs(T, s.direction)[0])
    return Surface(s.stype, point, direction, s.size, s.convexity)


def complement_surface(s: Surface) -> Surface:
    """The surface a mating counterpart must have: flipped normal / inverted convexity."""
    if s.stype == "plane":
        return Surface("plane", s.point, -s.direction, None, 0)
    return Surface(s.stype, s.point, s.direction, s.size, -s.convexity)


def _bbox(verts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    if len(verts) == 0:
        return np.zeros(3), np.zeros(3)
    return verts.min(axis=0), verts.max(axis=0)


def transform_lf(lf: LogicalFace, T: np.ndarray) -> LogicalFace:
    verts = transform_points(T, lf.verts) if len(lf.verts) else lf.verts
    lo, hi = _bbox(verts)
    return replace(
        lf,
        surface=transform_surface(lf.surface, T),
        verts=verts,
        samples=transform_points(T, lf.samples),
        normals=transform_dirs(T, lf.normals),
        lo=lo,
        hi=hi,
    )


def complement_lf(lf: LogicalFace) -> LogicalFace:
    return replace(
        lf,
        surface=complement_surface(lf.surface),
        tris=lf.tris[:, [0, 2, 1]] if len(lf.tris) else lf.tris,
        normals=-lf.normals,
    )
```

- [ ] **Step 4: Write `tests/helpers.py` (synthetic logical faces for pure tests in every task)**

```python
"""Helpers for pure tests: build LogicalFace objects without OCCT."""
from __future__ import annotations

import numpy as np

from automate.geometry import analytic_normals, perpendicular_basis, unit
from automate.model import LogicalFace, Surface


def plane_patch(point, normal, size_u: float, size_v: float, u_dir=None, lid: int = 0, members=(0,)) -> LogicalFace:
    """Rectangular planar patch centred at `point`, outward normal `normal`."""
    n = unit(np.asarray(normal, float))
    p = np.asarray(point, float)
    if u_dir is None:
        u, v = perpendicular_basis(n)
    else:
        u = unit(np.asarray(u_dir, float) - n * (np.asarray(u_dir, float) @ n))
        v = np.cross(n, u)
    corners = np.array([p + su * size_u / 2 * u + sv * size_v / 2 * v for su, sv in [(-1, -1), (1, -1), (1, 1), (-1, 1)]])
    tris = np.array([[0, 1, 2], [0, 2, 3]])
    if np.cross(corners[1] - corners[0], corners[2] - corners[0]) @ n < 0:
        tris = tris[:, [0, 2, 1]]
    g = np.linspace(-0.45, 0.45, 8)
    samples = np.array([p + a * size_u * u + b * size_v * v for a in g for b in g])
    s = Surface("plane", p, n, None, 0)
    return _lf(s, corners, tris, samples, size_u * size_v, lid, members)


def cylinder_patch(point, axis, radius: float, length: float, convexity: int, lid: int = 0, members=(0,),
                   phi0: float = 0.0, phi1: float = 2 * np.pi) -> LogicalFace:
    a = unit(np.asarray(axis, float))
    p = np.asarray(point, float)
    e1, e2 = perpendicular_basis(a)
    phis = np.linspace(phi0, phi1, 25)
    ts = np.linspace(-length / 2, length / 2, 9)
    ring = [p + t * a + radius * (np.cos(f) * e1 + np.sin(f) * e2) for t in ts for f in phis]
    verts = np.array(ring)
    tris = []
    nf = len(phis)
    for i in range(len(ts) - 1):
        for j in range(nf - 1):
            k = i * nf + j
            tris += [[k, k + 1, k + nf + 1], [k, k + nf + 1, k + nf]]
    tris = np.array(tris)
    s = Surface("cylinder", p, a, float(radius), int(convexity))
    area = radius * (phi1 - phi0) * length
    lf = _lf(s, verts, tris, verts, area, lid, members)
    # orient triangles outward
    c = verts[tris].mean(axis=1)
    tn = np.cross(verts[tris[:, 1]] - verts[tris[:, 0]], verts[tris[:, 2]] - verts[tris[:, 0]])
    flip = (tn * analytic_normals(s, c)).sum(axis=1) < 0
    tris[flip] = tris[flip][:, [0, 2, 1]]
    return lf


def sphere_patch(center, radius: float, convexity: int, lid: int = 0, members=(0,)) -> LogicalFace:
    c = np.asarray(center, float)
    th, ph = np.meshgrid(np.linspace(0.1, np.pi - 0.1, 10), np.linspace(0, 2 * np.pi, 20))
    pts = np.stack([np.sin(th) * np.cos(ph), np.sin(th) * np.sin(ph), np.cos(th)], -1).reshape(-1, 3) * radius + c
    s = Surface("sphere", c, None, float(radius), int(convexity))
    return _lf(s, pts, np.zeros((0, 3), int), pts, 4 * np.pi * radius**2, lid, members)


def _lf(s: Surface, verts, tris, samples, area, lid, members) -> LogicalFace:
    samples = np.asarray(samples, float)
    w = np.full(len(samples), area / len(samples))
    return LogicalFace(
        lid=lid, members=tuple(members), surface=s, area=float(area), verts=np.asarray(verts, float),
        tris=np.asarray(tris, int), samples=samples, weights=w, normals=analytic_normals(s, samples),
        lo=np.asarray(verts, float).min(axis=0), hi=np.asarray(verts, float).max(axis=0),
    )


def lf_from_surface(s: Surface, lid: int = 0) -> LogicalFace:
    if s.stype == "plane":
        lf = plane_patch(s.point, s.direction, 4.0, 4.0, lid=lid)
        return lf
    if s.stype == "cylinder":
        return cylinder_patch(s.point, s.direction, s.size, 4.0, s.convexity, lid=lid)
    if s.stype == "sphere":
        return sphere_patch(s.point, s.size, s.convexity, lid=lid)
    raise ValueError(s.stype)


def square_peg(width: float = 7.8, height: float = 13.0, z0: float = 0.0, spin: float = 0.0) -> list[LogicalFace]:
    """Four outward-facing flats of a square peg along +z (like the lathe key tip)."""
    out = []
    for k in range(4):
        ang = spin + k * np.pi / 2
        n = np.array([np.cos(ang), np.sin(ang), 0.0])
        out.append(plane_patch(n * width / 2 + np.array([0, 0, z0 + height / 2]), n, height, width * 0.8,
                               u_dir=np.array([0, 0, 1.0]), lid=k, members=(k,)))
    return out


def square_socket(width: float = 8.2, depth: float = 11.0, center=(0, 0, 0), spin: float = 0.0,
                  lid0: int = 0) -> list[LogicalFace]:
    """Four inward-facing walls of a square socket opening towards +z, floor at center z."""
    c = np.asarray(center, float)
    out = []
    for k in range(4):
        ang = spin + k * np.pi / 2
        d = np.array([np.cos(ang), np.sin(ang), 0.0])
        out.append(plane_patch(c + d * width / 2 + np.array([0, 0, depth / 2]), -d, depth, width * 0.8,
                               u_dir=np.array([0, 0, 1.0]), lid=lid0 + k, members=(lid0 + k,)))
    return out
```

- [ ] **Step 5: Run tests**

Run: `$PY -m pytest -q tests/unit/test_geometry.py`
Expected: `6 passed`.

- [ ] **Step 6: Commit**

```bash
git add automate/geometry.py tests/helpers.py tests/unit/test_geometry.py
git commit -m "feat(geometry): analytic surface distances, normals, transforms, complements

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task 0.5: OCCT adapter `occ.py` (the only OCP importer)

**Files:** Create `automate/occ.py`, `tests/conftest.py`, `tests/unit/test_occ.py`.

Facts verified on this machine (cadquery-ocp-novtk 8.0.1.1): NCollection maps and sequences live in `OCP.collections` (`IndexedMap_TopoDS_Shape_TopTools_ShapeMapHasher`, `IndexedDataMap_TopoDS_Shape_List_TopoDS_Shape_TopTools_ShapeMapHasher`, `Sequence_TDF_Label`); `TopoDS.Face(s)` (not `Face_s`); `Bnd_Box.Get()` is unbound (use `CornerMin/CornerMax`); `BRep_Tool.Triangulation_s(face, loc)` works after `BRepMesh_IncrementalMesh`.

- [ ] **Step 1: Write `tests/conftest.py`**

```python
import os
from pathlib import Path

import pytest

from automate.config import load_config

LATHE = Path(os.environ.get("AUTOMATE_LATHE", "/Users/sidgraph/cad_design/lathe-wm290-1.snapshot.7/WM290V_RedrawStart.stp"))
KEY_ID = "TOS Svitavy 125.1/Assem1.1/Key.1"
KEY_TIP_FACES = [1, 3, 15, 17]
PINIONS = [f"TOS Svitavy 125.1/Assem1.1/Pinion M1.8 10T.{k}" for k in (1, 2, 3)]


@pytest.fixture(scope="session")
def cfg():
    return load_config()


@pytest.fixture(scope="session")
def lathe_path():
    if not LATHE.exists():
        pytest.skip(f"lathe STEP not found at {LATHE}")
    return LATHE


@pytest.fixture(scope="session")
def lathe_instances(lathe_path, cfg):
    from automate.load import load_assembly  # created in T01

    return load_assembly(lathe_path, cfg)


@pytest.fixture(scope="session")
def lathe_key_part(lathe_path, cfg, tmp_path_factory):
    from automate.load import extract_instance, load_part  # created in T01

    out = tmp_path_factory.mktemp("key") / "key.step"
    extract_instance(lathe_path, KEY_ID, out)
    return out, load_part(out, cfg)
```

- [ ] **Step 2: Write the failing test `tests/unit/test_occ.py`**

```python
import numpy as np
import pytest
from build123d import Box, Cone, Cylinder, Location, Sphere, export_step, Compound

from automate import occ


def test_smoke_versions():
    v = occ.versions()
    assert v["cadquery-ocp-novtk"].startswith("8.0")


def test_box_faces_have_outward_normals():
    shape = Box(10, 20, 30).wrapped
    fs = occ.faces(shape)
    assert len(fs) == 6
    for f in fs:
        P, N = occ.face_point_normal(f)
        _, c = occ.face_area_centroid(f)
        assert N @ c > 0           # box centred at origin: outward normal points away from centre
        stype, prm = occ.face_surface(f, 0.01)
        assert stype == "plane"


def test_surface_types_and_params():
    hole_box = (Box(20, 20, 20) - Cylinder(4, 30)).wrapped
    kinds = sorted(occ.face_surface(f, 0.01)[0] for f in occ.faces(hole_box))
    assert kinds.count("cylinder") >= 1 and kinds.count("plane") == 6
    cyl = [occ.face_surface(f, 0.01) for f in occ.faces(hole_box) if occ.face_surface(f, 0.01)[0] == "cylinder"][0]
    assert cyl[1]["radius"] == pytest.approx(4.0)
    cone_prm = [occ.face_surface(f, 0.01)[1] for f in occ.faces(Cone(10, 5, 10).wrapped)
                if occ.face_surface(f, 0.01)[0] == "cone"][0]
    assert cone_prm["half_angle"] == pytest.approx(np.arctan(5 / 10), abs=1e-9)
    sph = [occ.face_surface(f, 0.01) for f in occ.faces(Sphere(5).wrapped)][0]
    assert sph[0] == "sphere" and sph[1]["radius"] == pytest.approx(5.0)


def test_mesh_triangles_and_adjacency():
    shape = (Box(20, 20, 20) - Cylinder(4, 30)).wrapped
    occ.mesh_shape(shape, 0.1, 0.3)
    v, t = occ.face_triangles(occ.faces(shape)[0])
    assert v.shape[1] == 3 and t.shape[1] == 3 and len(t) >= 2
    adj = occ.face_adjacency(shape)
    assert all(i < j for i, j in adj) and len(adj) >= 12


def test_step_roundtrip_preserves_face_order(tmp_path):
    shape = (Box(20, 20, 20) - Cylinder(4, 30)).wrapped
    p = tmp_path / "p.step"
    occ.write_step(shape, p)
    back = occ.read_part(p)
    a = [round(occ.face_area_centroid(f)[0], 6) for f in occ.faces(shape)]
    b = [round(occ.face_area_centroid(f)[0], 6) for f in occ.faces(back)]
    assert a == b


def test_read_assembly_paths_unique_and_world(tmp_path):
    body = Box(30, 30, 10)
    body.label = "Body"
    k1 = Cylinder(2, 10).moved(Location((50, 0, 0)))
    k1.label = "Pin"
    k2 = Cylinder(2, 10).moved(Location((80, 0, 0)))
    k2.label = "Pin"
    p = tmp_path / "a.step"
    export_step(Compound(label="Asm", children=[body, k1, k2]), str(p))
    leaves = occ.read_assembly(p)
    ids = [lf.path for lf in leaves]
    assert ids == ["Body", "Pin", "Pin#2"]
    xs = sorted(lf.world[0, 3] + occ.face_area_centroid(occ.faces(lf.shape)[0])[1][0] for lf in leaves[1:])
    assert xs[0] == pytest.approx(50.0, abs=2.5) and xs[1] == pytest.approx(80.0, abs=2.5)


def test_booleans_classify_distance():
    a = Box(20, 20, 20).wrapped
    b = Box(20, 20, 20).moved(Location((5, 0, 0))).wrapped
    assert occ.common_volume(a, b) == pytest.approx(15 * 20 * 20, rel=1e-6)
    inside = occ.points_inside(a, np.array([[0, 0, 0], [50, 0, 0]]))
    assert inside.tolist() == [True, False]
    assert occ.distance_to(a, np.array([[0.0, 0, 0]]))[0] == pytest.approx(10.0)
    T = np.eye(4)
    T[:3, 3] = [100, 0, 0]
    moved = occ.transform_shape(a, T)
    lo, hi = occ.bbox(moved)
    assert lo[0] == pytest.approx(90, abs=1e-6)


def test_shape_stats():
    s = occ.shape_stats(Box(10, 10, 10).wrapped)
    assert s["n_faces"] == 6 and s["n_solids"] == 1 and s["volume"] == pytest.approx(1000)
```

- [ ] **Step 3: Run to verify it fails**

Run: `$PY -m pytest -q tests/unit/test_occ.py`
Expected: FAIL with `ImportError: cannot import name 'occ'`.

- [ ] **Step 4: Write `automate/occ.py`**

```python
"""The ONLY module that imports OCP (OpenCascade). Everything returned is numpy / plain Python,
except opaque TopoDS_Shape handles that callers pass back in."""
from __future__ import annotations

import importlib.metadata
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from OCP.BRep import BRep_Tool
from OCP.BRepAdaptor import BRepAdaptor_Surface
from OCP.BRepAlgoAPI import BRepAlgoAPI_Common
from OCP.BRepBndLib import BRepBndLib
from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeVertex, BRepBuilderAPI_Transform
from OCP.BRepClass3d import BRepClass3d_SolidClassifier
from OCP.BRepExtrema import BRepExtrema_DistShapeShape
from OCP.BRepGProp import BRepGProp, BRepGProp_Face
from OCP.BRepMesh import BRepMesh_IncrementalMesh
from OCP.BRepTools import BRepTools
from OCP.Bnd import Bnd_Box
from OCP.collections import (
    IndexedDataMap_TopoDS_Shape_List_TopoDS_Shape_TopTools_ShapeMapHasher as EdgeFaceMap,
    IndexedMap_TopoDS_Shape_TopTools_ShapeMapHasher as ShapeMap,
    Sequence_TDF_Label,
)
from OCP.GeomAbs import GeomAbs_SurfaceType as ST
from OCP.GProp import GProp_GProps
from OCP.gp import gp_Cone, gp_Cylinder, gp_Pln, gp_Pnt, gp_Sphere, gp_Trsf, gp_Vec
from OCP.IFSelect import IFSelect_RetDone
from OCP.ShapeAnalysis import ShapeAnalysis_CanonicalRecognition
from OCP.Standard import Standard_Failure
from OCP.STEPCAFControl import STEPCAFControl_Reader
from OCP.STEPControl import STEPControl_AsIs, STEPControl_Reader, STEPControl_Writer
from OCP.TCollection import TCollection_ExtendedString
from OCP.TDataStd import TDataStd_Name
from OCP.TDF import TDF_Label
from OCP.TDocStd import TDocStd_Document
from OCP.TopAbs import TopAbs_EDGE, TopAbs_FACE, TopAbs_IN, TopAbs_REVERSED, TopAbs_SOLID
from OCP.TopExp import TopExp
from OCP.TopLoc import TopLoc_Location
from OCP.TopoDS import TopoDS
from OCP.XCAFDoc import XCAFDoc_DocumentTool


class OccError(RuntimeError):
    pass


@dataclass
class RawLeaf:
    path: str           # unique path below the root (component names joined by "/", "#n" on repeats)
    product: str        # name of the referred shape (part) label
    shape: Any          # TopoDS_Shape located at identity (part frame)
    world: np.ndarray   # (4,4) part -> world


def versions() -> dict[str, str]:
    return {p: importlib.metadata.version(p) for p in ("cadquery-ocp-novtk", "build123d", "numpy", "scipy", "shapely", "trimesh")}


# ---------------------------------------------------------------- reading / writing

def _v(p) -> np.ndarray:
    return np.array([p.X(), p.Y(), p.Z()], dtype=float)


def _loc_matrix(loc: TopLoc_Location) -> np.ndarray:
    t = loc.Transformation()
    M = np.eye(4)
    for i in range(3):
        for j in range(4):
            M[i, j] = t.Value(i + 1, j + 1)
    return M


def _name(label: TDF_Label) -> str:
    attr = TDataStd_Name()
    if label.FindAttribute(TDataStd_Name.GetID_s(), attr):
        return attr.Get().ToExtString()
    return "?"


def read_assembly(path: str | Path) -> list[RawLeaf]:
    """All leaf shapes of a STEP file with world transforms. Paths exclude the root's own name."""
    doc = TDocStd_Document(TCollection_ExtendedString("automate"))
    reader = STEPCAFControl_Reader()
    reader.SetNameMode(True)
    if reader.ReadFile(str(path)) != IFSelect_RetDone:
        raise OccError(f"cannot read STEP file: {path}")
    if not reader.Transfer(doc):
        raise OccError(f"cannot transfer STEP file: {path}")
    tool = XCAFDoc_DocumentTool.ShapeTool_s(doc.Main())
    leaves: list[RawLeaf] = []

    def walk(label: TDF_Label, loc: TopLoc_Location, names: list[str]) -> None:
        if tool.IsAssembly_s(label):
            comps = Sequence_TDF_Label()
            tool.GetComponents_s(label, comps)
            for i in range(1, comps.Length() + 1):
                comp = comps.Value(i)
                ref = TDF_Label()
                tool.GetReferredShape_s(comp, ref)
                walk(ref, loc.Multiplied(tool.GetLocation_s(comp)), names + [_name(comp)])
        else:
            shape = tool.GetShape_s(label)
            world = _loc_matrix(loc.Multiplied(shape.Location()))
            leaves.append(RawLeaf("/".join(names) or _name(label), _name(label), shape.Located(TopLoc_Location()), world))

    roots = Sequence_TDF_Label()
    tool.GetFreeShapes(roots)
    for i in range(1, roots.Length() + 1):
        walk(roots.Value(i), TopLoc_Location(), [])
    seen: Counter[str] = Counter()
    for leaf in leaves:
        seen[leaf.path] += 1
        if seen[leaf.path] > 1:
            leaf.path = f"{leaf.path}#{seen[leaf.path]}"
    return leaves


def read_part(path: str | Path):
    """Single-part STEP: the root shape whose MapShapes(FACE) order defines face IDs."""
    reader = STEPControl_Reader()
    if reader.ReadFile(str(path)) != IFSelect_RetDone:
        raise OccError(f"cannot read STEP file: {path}")
    reader.TransferRoots()
    shape = reader.OneShape()
    if shape.IsNull():
        raise OccError(f"no shape in STEP file: {path}")
    return shape


def write_step(shape, path: str | Path) -> None:
    writer = STEPControl_Writer()
    writer.Transfer(shape, STEPControl_AsIs)
    if writer.Write(str(path)) != IFSelect_RetDone:
        raise OccError(f"cannot write STEP file: {path}")


# ---------------------------------------------------------------- topology / properties

def faces(shape) -> list:
    m = ShapeMap()
    TopExp.MapShapes_s(shape, TopAbs_FACE, m)
    return [TopoDS.Face(m.FindKey(i)) for i in range(1, m.Extent() + 1)]


def face_adjacency(shape) -> list[tuple[int, int]]:
    """Pairs (i, j), i < j, of 0-based face IDs sharing at least one edge."""
    fmap = ShapeMap()
    TopExp.MapShapes_s(shape, TopAbs_FACE, fmap)
    emap = EdgeFaceMap()
    TopExp.MapShapesAndAncestors_s(shape, TopAbs_EDGE, TopAbs_FACE, emap)
    pairs = set()
    for e in range(1, emap.Extent() + 1):
        ids = sorted({fmap.FindIndex(f) - 1 for f in emap.FindFromIndex(e)})
        for a in range(len(ids)):
            for b in range(a + 1, len(ids)):
                pairs.add((ids[a], ids[b]))
    return sorted(pairs)


def shape_stats(shape) -> dict[str, float]:
    sm = ShapeMap()
    TopExp.MapShapes_s(shape, TopAbs_SOLID, sm)
    g = GProp_GProps()
    BRepGProp.VolumeProperties_s(shape, g)
    ga = GProp_GProps()
    BRepGProp.SurfaceProperties_s(shape, ga)
    return {"n_faces": len(faces(shape)), "n_solids": sm.Extent(), "volume": abs(g.Mass()), "area": ga.Mass()}


def model_tolerance(shape) -> float:
    return max((BRep_Tool.Tolerance_s(f) for f in faces(shape)), default=0.0)


def bbox(shape) -> tuple[np.ndarray, np.ndarray] | None:
    b = Bnd_Box()
    BRepBndLib.Add_s(shape, b)
    if b.IsVoid():
        return None
    return _v(b.CornerMin()), _v(b.CornerMax())


def face_area_centroid(face) -> tuple[float, np.ndarray]:
    g = GProp_GProps()
    BRepGProp.SurfaceProperties_s(face, g)
    return g.Mass(), _v(g.CentreOfMass())


def face_point_normal(face) -> tuple[np.ndarray, np.ndarray]:
    """A point on the face's surface (UV centre) and the OUTWARD unit normal there."""
    u0, u1, v0, v1 = BRepTools.UVBounds_s(face)
    P, N = gp_Pnt(), gp_Vec()
    BRepGProp_Face(face).Normal((u0 + u1) / 2, (v0 + v1) / 2, P, N)
    n = _v(N)
    return _v(P), n / (np.linalg.norm(n) or 1.0)


def face_surface(face, tol_canonical: float) -> tuple[str, dict]:
    """Surface type and raw parameters. B-spline-like faces are recognised as analytic when possible.

    plane: point, normal (NOT necessarily outward) | cylinder: point, axis, radius
    cone: apex, axis (OCCT axis, sign arbitrary), half_angle (>0) | sphere: center, radius
    torus / freeform: {}
    """
    ad = BRepAdaptor_Surface(face)
    t = ad.GetType()
    if t == ST.GeomAbs_Plane:
        return _plane(ad.Plane())
    if t == ST.GeomAbs_Cylinder:
        return _cylinder(ad.Cylinder())
    if t == ST.GeomAbs_Cone:
        return _cone(ad.Cone())
    if t == ST.GeomAbs_Sphere:
        return _sphere(ad.Sphere())
    if t == ST.GeomAbs_Torus:
        return "torus", {}
    try:
        cr = ShapeAnalysis_CanonicalRecognition(face)
        pln, cyl, con, sph = gp_Pln(), gp_Cylinder(), gp_Cone(), gp_Sphere()
        if cr.IsPlane(tol_canonical, pln):
            return _plane(pln)
        if cr.IsCylinder(tol_canonical, cyl):
            return _cylinder(cyl)
        if cr.IsCone(tol_canonical, con):
            return _cone(con)
        if cr.IsSphere(tol_canonical, sph):
            return _sphere(sph)
    except Standard_Failure:
        pass
    return "freeform", {}


def _plane(p) -> tuple[str, dict]:
    ax = p.Axis()
    return "plane", {"point": _v(ax.Location()), "normal": _v(ax.Direction())}


def _cylinder(c) -> tuple[str, dict]:
    ax = c.Axis()
    return "cylinder", {"point": _v(ax.Location()), "axis": _v(ax.Direction()), "radius": c.Radius()}


def _cone(c) -> tuple[str, dict]:
    return "cone", {"apex": _v(c.Apex()), "axis": _v(c.Axis().Direction()), "half_angle": abs(c.SemiAngle())}


def _sphere(s) -> tuple[str, dict]:
    return "sphere", {"center": _v(s.Location()), "radius": s.Radius()}


# ---------------------------------------------------------------- meshing

def mesh_shape(shape, linear_deflection: float, angular_deflection: float) -> None:
    BRepMesh_IncrementalMesh(shape, linear_deflection, False, angular_deflection, True)


def face_triangles(face) -> tuple[np.ndarray, np.ndarray]:
    """Triangulation of a meshed face: (verts (n,3), tris (m,3) 0-based). Winding follows the face
    orientation (callers re-orient against analytic normals). Empty arrays if not meshed."""
    loc = TopLoc_Location()
    tri = BRep_Tool.Triangulation_s(face, loc)
    if tri is None:
        return np.zeros((0, 3)), np.zeros((0, 3), dtype=int)
    T = loc.Transformation()
    verts = np.array([_v(tri.Node(i).Transformed(T)) for i in range(1, tri.NbNodes() + 1)])
    tris = np.array([tri.Triangle(i).Get() for i in range(1, tri.NbTriangles() + 1)], dtype=int) - 1
    if face.Orientation() == TopAbs_REVERSED:
        tris = tris[:, [0, 2, 1]]
    return verts, tris


# ---------------------------------------------------------------- transforms / booleans / queries

def transform_shape(shape, T: np.ndarray):
    trsf = gp_Trsf()
    trsf.SetValues(*[float(T[i, j]) for i in range(3) for j in range(4)])
    return BRepBuilderAPI_Transform(shape, trsf, True).Shape()


def volume(shape) -> float:
    g = GProp_GProps()
    BRepGProp.VolumeProperties_s(shape, g)
    return abs(g.Mass())


def common_volume(a, b) -> float:
    op = BRepAlgoAPI_Common(a, b)
    if not op.IsDone():
        raise OccError("boolean common failed")
    return volume(op.Shape())


def points_inside(solid, pts: np.ndarray, tol: float = 1e-6) -> np.ndarray:
    cl = BRepClass3d_SolidClassifier(solid)
    out = np.zeros(len(pts), dtype=bool)
    for i, p in enumerate(np.asarray(pts, float)):
        cl.Perform(gp_Pnt(*p), tol)
        out[i] = cl.State() == TopAbs_IN
    return out


def distance_to(shape, pts: np.ndarray) -> np.ndarray:
    out = np.zeros(len(pts))
    for i, p in enumerate(np.asarray(pts, float)):
        d = BRepExtrema_DistShapeShape(BRepBuilderAPI_MakeVertex(gp_Pnt(*p)).Vertex(), shape)
        d.Perform()
        out[i] = d.Value()
    return out
```

- [ ] **Step 5: Run tests**

Run: `$PY -m pytest -q tests/unit/test_occ.py`
Expected: `8 passed`. If `test_read_assembly_paths_unique_and_world` fails only on the expected path list, print the actual list and adjust the expectation to build123d's labelling (the requirement is: unique, root name excluded), and say so in the commit message.

- [ ] **Step 6: Commit**

```bash
git add automate/occ.py tests/conftest.py tests/unit/test_occ.py
git commit -m "feat(occ): OCCT adapter (XCAF read, faces, surfaces, mesh, booleans) for OCP 8

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task 0.6: CLI skeleton

**Files:** Create `automate/cli.py`, `tests/unit/test_cli.py`. Handlers import their modules lazily so the CLI exists before those modules do.

- [ ] **Step 1: Write the failing test `tests/unit/test_cli.py`**

```python
import pytest

from automate.cli import build_parser, parse_face_ids


def test_parse_faces_plain_and_freecad():
    assert parse_face_ids("1,3,15,17", None) == [1, 3, 15, 17]
    assert parse_face_ids(None, "Face2,Face4") == [1, 3]
    with pytest.raises(ValueError):
        parse_face_ids(None, None)


def test_match_arguments():
    a = build_parser().parse_args(["match", "--part", "k.step", "--faces", "1,3", "--assembly", "a.step", "--out", "o"])
    assert a.cmd == "match" and a.faces == "1,3" and a.render is True


def test_subcommands_exist():
    p = build_parser()
    for argv in (["inspect", "--part", "x"], ["extract", "--assembly", "a", "--instance", "i", "--out", "o"],
                 ["fixtures", "--out", "d"], ["eval", "--fixtures", "d", "--out", "o"]):
        assert p.parse_args(argv).cmd == argv[0]
```

- [ ] **Step 2: Run to verify it fails**

Run: `$PY -m pytest -q tests/unit/test_cli.py`
Expected: FAIL with `ModuleNotFoundError`.

- [ ] **Step 3: Write `automate/cli.py`**

```python
"""Command line: inspect | extract | match | fixtures | eval."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def parse_face_ids(faces: str | None, faces_freecad: str | None) -> list[int]:
    if faces:
        return [int(x) for x in faces.split(",") if x.strip()]
    if faces_freecad:
        return [int(x.strip().removeprefix("Face")) - 1 for x in faces_freecad.split(",") if x.strip()]
    raise ValueError("give --faces or --faces-freecad")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="automate", description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("inspect", help="list a part's faces with IDs, types and sizes")
    s.add_argument("--part", required=True)
    s.add_argument("--config")

    s = sub.add_parser("extract", help="write one assembly instance as a part STEP")
    s.add_argument("--assembly", required=True)
    s.add_argument("--instance", required=True)
    s.add_argument("--out", required=True)

    s = sub.add_parser("match", help="find every place the selected faces fit or mate")
    s.add_argument("--part", required=True)
    s.add_argument("--faces")
    s.add_argument("--faces-freecad")
    s.add_argument("--assembly", required=True)
    s.add_argument("--out", required=True)
    s.add_argument("--config")
    s.add_argument("--no-render", dest="render", action="store_false")

    s = sub.add_parser("fixtures", help="generate the scenario assemblies with ground truth")
    s.add_argument("--out", required=True)
    s.add_argument("--seed", type=int, default=0)

    s = sub.add_parser("eval", help="run every scenario and write metrics")
    s.add_argument("--fixtures", required=True)
    s.add_argument("--out", required=True)
    s.add_argument("--lathe")
    s.add_argument("--config")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    from automate.config import load_config

    if args.cmd == "inspect":
        from automate.load import inspect_part

        for row in inspect_part(args.part, load_config(args.config)):
            print(json.dumps(row))
        return 0
    if args.cmd == "extract":
        from automate.load import extract_instance

        extract_instance(args.assembly, args.instance, args.out)
        print(args.out)
        return 0
    if args.cmd == "match":
        from automate.pipeline import run_match

        result = run_match(args.part, parse_face_ids(args.faces, args.faces_freecad), args.assembly,
                           Path(args.out), load_config(args.config), render=args.render)
        print(json.dumps({"status": result.status.value, "matches": len(result.matches), "out": str(args.out)}))
        return 0 if result.status.value in ("OK", "NO_MATCH", "DEGENERATE_SELECTION") else 2
    if args.cmd == "fixtures":
        from automate.fixtures import build_all

        for d in build_all(Path(args.out), seed=args.seed):
            print(d)
        return 0
    if args.cmd == "eval":
        from automate.evaluate import run_eval

        metrics = run_eval(Path(args.fixtures), Path(args.out), lathe=args.lathe, cfg=load_config(args.config))
        print(json.dumps(metrics["summary"]))
        return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())
```

- [ ] **Step 4: Run all T00 tests**

Run: `$PY -m pytest -q tests/unit`
Expected: `21 passed` (4 config + 6 geometry + 8 occ + 3 cli).

- [ ] **Step 5: Commit**

```bash
git add automate/cli.py tests/unit/test_cli.py
git commit -m "feat(cli): command skeleton with lazy handlers

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

### Task 0.7: Record design amendments

- [ ] **Step 1: Append to the design doc an "Amendments during planning" section** listing: (1) logical faces merge only edge-adjacent faces (prevents disjoint coplanar sockets from fusing; the key's four r=5 remnants therefore stay four logical faces, which is harmless); (2) sphere-centre Jacobian rows are `[-[s]x, I]` (ω×s = −[s]×ω); (3) Gauss–Newton refinement dropped: the pose is solved exactly from analytic constraints (Kabsch + least squares over all correspondences); (4) anchor pairs are taken within one target instance; completion may add faces of other instances; (5) keyed-shaft expectations: with key sides + bottom selected, the shaft's closed keyway is EXACT_FIT and the hub's through keyway (longer than the key) is also a valid fit (key inverted, bottom against the hub roof) and is SLIDING_FIT; (6) pulley on D-shaft: shaft only slightly longer than the pulley, with a shoulder → motion PRISMATIC, short travel interval → EXACT_FIT; (7) seating/travel use cheap analytic overlap on a grid and solid interference only at candidate positions (exponential stride + bisection), for speed; (8) **two-sided travel is defined on the travel interval, not on the seat**: along a free translation u, the maximal contiguous interval of positions with overlap ≥ overlap_min on every selected face and no interference is [s_lo, s_hi]; the fit is sliding iff s_hi − s_lo ≥ 2·δ(u). (Measuring from a seat is ambiguous: a vice jaw "seated" against the fixed jaw would look one-sided.) The lathe key's interval is ≈4.6 mm < 2δ = 13 mm → EXACT; (9) clearance bands scale with L (bbox diagonal of the selection), so elongated selections tolerate more clearance (a 40 mm key: g_max ≈ 1.24 mm); distractors in fixtures are sized beyond the band and the write-up states this.

- [ ] **Step 2: Commit**

```bash
git add docs/superpowers/specs/2026-10-22-auto-mating-design.md
git commit -m "docs(design): amendments made while planning

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```
