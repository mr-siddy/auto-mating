# T01 — Load and featurise (Wave 1, parallel)

**Design sections:** 4.1, 4.2, 4.3, 11.
**Owns:** `automate/features.py`, `automate/load.py`, `tests/unit/test_features.py`, `tests/unit/test_load.py`.
**Uses (read-only):** `automate/occ.py`, `automate/model.py`, `automate/config.py`, `automate/geometry.py`, `tests/conftest.py`.

Public API other tasks rely on (names and signatures are fixed):

```python
# automate/features.py
def make_surface(stype: str, prm: dict, P: np.ndarray, N: np.ndarray, centroid: np.ndarray) -> Surface
def featurise_shape(shape, cfg: Config, lin_tol: float) -> tuple[list[FaceFeature], list[LogicalFace], dict[int, int]]
def same_surface(a: Surface, b: Surface, lin_tol: float, ang_tol_rad: float) -> bool

# automate/load.py
def load_assembly(path, cfg: Config) -> list[Instance]          # face-less leaves skipped
def load_part(path, cfg: Config) -> Instance                    # instance_id "PART", world = identity
def find_self_instances(part: Instance, instances: list[Instance], rel_tol: float = 1e-4) -> list[str]
def inspect_part(path, cfg: Config) -> list[dict]
def extract_instance(assembly_path, instance_id: str, out_path) -> None
```

---

### Task 1.1: Surface construction and same-surface test (pure)

**Files:** Create `automate/features.py` (first part), `tests/unit/test_features.py`.

- [ ] **Step 1: Write the failing test**

```python
import math

import numpy as np
import pytest

from automate.features import make_surface, same_surface
from automate.model import Surface

Z = np.array([0.0, 0, 1])


def test_plane_normal_made_outward():
    s = make_surface("plane", {"point": np.zeros(3), "normal": -Z}, np.zeros(3), Z, np.zeros(3))
    assert s.direction == pytest.approx(Z) and s.convexity == 0


def test_cylinder_convexity_from_normal():
    prm = {"point": np.zeros(3), "axis": Z, "radius": 4.0}
    P = np.array([4.0, 0, 1])
    shaft = make_surface("cylinder", prm, P, np.array([1.0, 0, 0]), P)
    hole = make_surface("cylinder", prm, P, np.array([-1.0, 0, 0]), P)
    assert (shaft.convexity, hole.convexity) == (1, -1)
    assert shaft.size == 4.0


def test_cone_axis_points_from_apex_to_face():
    prm = {"apex": np.zeros(3), "axis": -Z, "half_angle": math.radians(30)}
    centroid = np.array([0.5, 0, 2.0])
    P = np.array([np.tan(math.radians(30)) * 2, 0, 2.0])
    s = make_surface("cone", prm, P, np.array([1.0, 0, -0.5]), centroid)
    assert s.direction == pytest.approx(Z) and s.convexity == 1


def test_same_surface():
    a = Surface("cylinder", np.zeros(3), Z, 4.0, 1)
    b = Surface("cylinder", np.array([0, 0, 7.0]), -Z, 4.0, 1)
    c = Surface("cylinder", np.array([0.1, 0, 0]), Z, 4.0, 1)
    assert same_surface(a, b, 0.005, math.radians(0.5))
    assert not same_surface(a, c, 0.005, math.radians(0.5))
    p1 = Surface("plane", np.zeros(3), Z, None, 0)
    p2 = Surface("plane", np.array([5.0, 0, 0]), Z, None, 0)
    p3 = Surface("plane", np.array([0, 0, 1.0]), Z, None, 0)
    assert same_surface(p1, p2, 0.005, 0.01) and not same_surface(p1, p3, 0.005, 0.01)
```

- [ ] **Step 2: Run to verify it fails**

Run: `$PY -m pytest -q tests/unit/test_features.py`
Expected: FAIL with `ModuleNotFoundError: No module named 'automate.features'`.

- [ ] **Step 3: Write `automate/features.py` (surface part)**

```python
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
```

- [ ] **Step 4: Run tests**

Run: `$PY -m pytest -q tests/unit/test_features.py`
Expected: `4 passed`.

- [ ] **Step 5: Commit**

```bash
git add automate/features.py tests/unit/test_features.py
git commit -m "feat(features): surface construction with outward normals and convexity

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task 1.2: Face featurisation, sampling and logical merge (OCCT)

**Files:** Modify `automate/features.py` (append), `tests/unit/test_features.py` (append).

- [ ] **Step 1: Append the failing tests**

```python
from build123d import Box, Cone, Cylinder, Sphere

from automate.config import load_config
from automate.features import featurise_shape

CFG = load_config()


def _feat(shape):
    return featurise_shape(shape.wrapped, CFG, CFG.lin_tol)


def test_box_with_hole_features():
    feats, logical, f2l = _feat(Box(20, 20, 20) - Cylinder(4, 30))
    kinds = sorted(l.surface.stype for l in logical)
    assert kinds.count("plane") == 6 and kinds.count("cylinder") == 1
    hole = [l for l in logical if l.surface.stype == "cylinder"][0]
    assert hole.surface.convexity == -1 and hole.surface.size == pytest.approx(4.0)
    for f in feats:
        assert f.weights.sum() == pytest.approx(f.area, rel=1e-6)
        assert len(f.samples) <= CFG.n_samples_per_face
        c = f.verts[f.tris].mean(axis=1)
        tn = np.cross(f.verts[f.tris[:, 1]] - f.verts[f.tris[:, 0]], f.verts[f.tris[:, 2]] - f.verts[f.tris[:, 0]])
        ref = f.normals.mean(axis=0) if f.surface.stype == "plane" else None
        if ref is not None:
            assert np.all(tn @ ref > 0)            # triangles wound outward
    assert set(f2l) == {f.face_id for f in feats}


def test_shaft_cone_sphere_convexity():
    _, lc, _ = _feat(Cylinder(5, 20))
    assert [l.surface.convexity for l in lc if l.surface.stype == "cylinder"] == [1]
    _, lk, _ = _feat(Cone(10, 4, 12))
    cone = [l for l in lk if l.surface.stype == "cone"][0]
    assert cone.surface.convexity == 1 and cone.surface.size == pytest.approx(math.atan(6 / 12))
    _, ls, _ = _feat(Sphere(5))
    assert ls[0].surface.stype == "sphere" and ls[0].surface.convexity == 1


def test_disjoint_coplanar_faces_not_merged():
    # two separate blind holes on the same face: their floors are coplanar but not adjacent
    from build123d import Pos

    shape = Box(40, 20, 10) - Pos(-10, 0, 3) * Box(6, 6, 6) - Pos(10, 0, 3) * Box(6, 6, 6)
    _, logical, _ = _feat(shape)
    floors = [l for l in logical if l.surface.stype == "plane" and l.surface.direction[2] > 0.99
              and abs(l.surface.point[2] - 0.0) < 1e-6]
    assert len(floors) == 2
```

- [ ] **Step 2: Run to verify they fail**

Run: `$PY -m pytest -q tests/unit/test_features.py`
Expected: FAIL with `ImportError: cannot import name 'featurise_shape'`.

- [ ] **Step 3: Append to `automate/features.py`**

```python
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
        tn /= np.linalg.norm(tn, axis=1)[:, None]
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
    for i, j in occ.face_adjacency(shape):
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
```

- [ ] **Step 4: Run tests**

Run: `$PY -m pytest -q tests/unit/test_features.py`
Expected: `7 passed`.

- [ ] **Step 5: Commit**

```bash
git add automate/features.py tests/unit/test_features.py
git commit -m "feat(features): face meshes, area-weighted samples, edge-adjacent logical merge

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task 1.3: Loading assemblies and parts

**Files:** Create `automate/load.py`, `tests/unit/test_load.py`.

- [ ] **Step 1: Write the failing test**

```python
import numpy as np
import pytest
from build123d import Box, Compound, Cylinder, Location, export_step

from automate.load import extract_instance, find_self_instances, inspect_part, load_assembly, load_part
from tests.conftest import KEY_ID, KEY_TIP_FACES, PINIONS


@pytest.fixture
def small_asm(tmp_path):
    body = Box(30, 30, 10) - Cylinder(4, 20)
    body.label = "Body"
    pin1 = Cylinder(3.9, 30).moved(Location((60, 0, 0)))
    pin1.label = "Pin"
    pin2 = Cylinder(3.9, 30).moved(Location((90, 0, 0), (90, 0, 0)))
    pin2.label = "Pin"
    p = tmp_path / "asm.step"
    export_step(Compound(label="Asm", children=[body, pin1, pin2]), str(p))
    return p


def test_load_assembly_instances_and_world(small_asm, cfg):
    inst = load_assembly(small_asm, cfg)
    assert [i.instance_id for i in inst] == ["Body", "Pin", "Pin#2"]
    pin2 = inst[2]
    cyl = [l for l in pin2.logical if l.surface.stype == "cylinder"][0]
    world_axis = pin2.world[:3, :3] @ cyl.surface.direction
    assert abs(world_axis[1]) == pytest.approx(1.0, abs=1e-6)   # rotated 90 deg about x: z -> -y
    assert pin2.shape_key == inst[1].shape_key                  # same geometry, featurised once
    assert inst[1].faces is inst[2].faces


def test_part_and_self_instances(small_asm, tmp_path, cfg):
    out = tmp_path / "pin.step"
    extract_instance(small_asm, "Pin", out)
    part = load_part(out, cfg)
    assert part.instance_id == "PART" and np.allclose(part.world, np.eye(4))
    assert find_self_instances(part, load_assembly(small_asm, cfg)) == ["Pin", "Pin#2"]


def test_inspect_lists_faces(small_asm, tmp_path, cfg):
    out = tmp_path / "body.step"
    extract_instance(small_asm, "Body", out)
    rows = inspect_part(out, cfg)
    assert {r["type"] for r in rows} == {"plane", "cylinder"}
    assert rows[0]["freecad"] == "Face1" and rows[0]["face_id"] == 0


def test_extract_unknown_instance(small_asm, tmp_path):
    with pytest.raises(KeyError, match="Pin"):
        extract_instance(small_asm, "Nope", tmp_path / "x.step")


@pytest.mark.lathe
def test_lathe_key_tip_and_pinion_socket(lathe_instances, lathe_key_part, cfg):
    ids = {i.instance_id for i in lathe_instances}
    assert KEY_ID in ids and all(p in ids for p in PINIONS)
    assert not any(i.instance_id.endswith("Main Body_Duplicated_4.1") for i in lathe_instances)  # face-less, skipped
    motor = [i for i in lathe_instances if "M90S" in i.instance_id][0]
    assert motor.is_sheet
    _, key = lathe_key_part
    flats = [key.logical[key.face_to_lid[f]] for f in KEY_TIP_FACES]
    assert all(l.surface.stype == "plane" for l in flats)
    n0, n2 = flats[0].surface, flats[2].surface   # faces 1 and 15 are opposite
    assert n0.direction @ n2.direction == pytest.approx(-1.0, abs=1e-6)
    width = n0.direction @ (n0.point - n2.point)
    assert width == pytest.approx(7.8, abs=1e-3)
    pin = [i for i in lathe_instances if i.instance_id == PINIONS[0]][0]
    walls = [pin.logical[pin.face_to_lid[f]].surface for f in (3, 7)]
    assert walls[0].direction @ (walls[1].point - walls[0].point) == pytest.approx(8.2, abs=1e-3)


@pytest.mark.lathe
def test_lathe_self_instance_is_the_key(lathe_instances, lathe_key_part):
    _, key = lathe_key_part
    assert find_self_instances(key, lathe_instances) == [KEY_ID]
```

- [ ] **Step 2: Run to verify it fails**

Run: `$PY -m pytest -q tests/unit/test_load.py -m "not lathe"`
Expected: FAIL with `ModuleNotFoundError: No module named 'automate.load'`.

- [ ] **Step 3: Write `automate/load.py`**

```python
"""Stage 1: load STEP assemblies and parts into featurised Instances."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from automate import occ
from automate.config import Config
from automate.features import featurise_shape
from automate.model import Instance


def _shape_key(shape, stats: dict) -> str:
    box = occ.bbox(shape)
    lo, hi = box if box is not None else (np.zeros(3), np.zeros(3))
    return "|".join([str(int(stats["n_faces"])), f"{stats['volume']:.3f}", f"{stats['area']:.3f}",
                     *(f"{x:.3f}" for x in (*lo, *hi))])


def _make_instance(iid: str, product: str, shape, world: np.ndarray, cfg: Config, cache: dict) -> Instance | None:
    stats = occ.shape_stats(shape)
    if stats["n_faces"] == 0:
        return None
    key = _shape_key(shape, stats)
    if key not in cache:
        tol = occ.model_tolerance(shape)
        faces, logical, f2l = featurise_shape(shape, cfg, max(cfg.lin_tol, 10 * tol))
        cache[key] = (faces, logical, f2l, tol)
    faces, logical, f2l, tol = cache[key]
    return Instance(
        instance_id=iid, product=product, world=world, is_sheet=stats["n_solids"] == 0, shape=shape,
        faces=faces, logical=logical, face_to_lid=f2l, model_tol=tol, volume=stats["volume"],
        area=stats["area"], shape_key=key,
    )


def load_assembly(path, cfg: Config) -> list[Instance]:
    cache: dict = {}
    out = []
    for leaf in occ.read_assembly(path):
        inst = _make_instance(leaf.path, leaf.product, leaf.shape, leaf.world, cfg, cache)
        if inst is not None:
            out.append(inst)
    return out


def load_part(path, cfg: Config) -> Instance:
    shape = occ.read_part(path)
    inst = _make_instance("PART", Path(path).stem, shape, np.eye(4), cfg, {})
    if inst is None:
        raise ValueError(f"part has no faces: {path}")
    return inst


def find_self_instances(part: Instance, instances: list[Instance], rel_tol: float = 1e-4) -> list[str]:
    def close(a: float, b: float) -> bool:
        return abs(a - b) <= rel_tol * max(abs(a), abs(b), 1e-12)

    return [i.instance_id for i in instances
            if len(i.faces) == len(part.faces) and close(i.volume, part.volume) and close(i.area, part.area)]


def inspect_part(path, cfg: Config) -> list[dict]:
    part = load_part(path, cfg)
    rows = []
    for f in part.faces:
        s = f.surface
        rows.append({
            "face_id": f.face_id, "freecad": f"Face{f.face_id + 1}", "type": s.stype,
            "size": None if s.size is None else round(float(s.size), 6), "convexity": s.convexity,
            "area": round(f.area, 4), "centroid": [round(float(x), 4) for x in f.centroid],
            "logical_face": part.face_to_lid[f.face_id],
        })
    return rows


def extract_instance(assembly_path, instance_id: str, out_path) -> None:
    leaves = occ.read_assembly(assembly_path)
    for leaf in leaves:
        if leaf.path == instance_id:
            occ.write_step(leaf.shape, out_path)
            return
    near = [l.path for l in leaves if instance_id.split("/")[-1].split(".")[0] in l.path][:10]
    raise KeyError(f"instance {instance_id!r} not found; similar: {near or [l.path for l in leaves][:10]}")
```

- [ ] **Step 4: Run tests (fast, then lathe)**

Run: `$PY -m pytest -q tests/unit/test_load.py -m "not lathe"`
Expected: `4 passed`.
Run: `$PY -m pytest -q tests/unit/test_load.py -m lathe`
Expected: `2 passed` (takes tens of seconds).

- [ ] **Step 5: Commit**

```bash
git add automate/load.py tests/unit/test_load.py
git commit -m "feat(load): XCAF assemblies to featurised instances; part load, extract, inspect, self-instances

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

- [ ] **Step 6: Record lathe load time** — run `$PY -c "import time;from automate.config import load_config;from automate.load import load_assembly;t=time.time();i=load_assembly('$AUTOMATE_LATHE' or '/Users/sidgraph/cad_design/lathe-wm290-1.snapshot.7/WM290V_RedrawStart.stp',load_config());print(len(i),round(time.time()-t,1))"` and put the instance count and seconds in your final report.
