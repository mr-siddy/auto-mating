# T04 — Scenario fixtures with ground truth (Wave 1, parallel)

**Design sections:** 12, plus amendments (5), (6), (8), (9) recorded in the design doc by T00.
**Owns:** `automate/fixtures.py`, `fixtures/lathe_chuck_key/truth.json`, `tests/unit/test_fixtures.py`.
**Uses (read-only):** `automate/occ.py` (to read written STEPs back and pick face IDs). Builds geometry with `build123d` (allowed here only).

Public API (fixed):

```python
SCENARIOS: tuple[str, ...] = ("chuck4", "vice_clearance", "vice_zero_gap", "keyed_shaft", "pulley_dshaft")
def build_scenario(name: str, out_dir: Path, seed: int = 0) -> Path    # writes out_dir/name/{assembly.step, part.step, truth.json}
def build_all(out_dir: Path, seed: int = 0) -> list[Path]
def load_truth(scenario_dir: Path) -> dict
```

`truth.json` schema (used by T09):

```json
{
  "scenario": "chuck4",
  "assembly": "assembly.step",            // relative to the scenario dir (or "assembly_path" absolute for the lathe)
  "part": "part.step",                    // relative; lathe uses "extract_instance" instead
  "faces": [1, 3, 5, 7],                  // selected face ids in part.step (MapShapes order)
  "expected": [{"instance": "Body", "count": 4, "verdict": "EXACT_FIT", "motion": "PRISMATIC"}],
  "forbidden": ["Distractors"],           // instances that must never appear in a match
  "self_instance": "Key",                 // the selected part's own instance in the assembly (excluded as target)
  "seed": 0,
  "notes": "free text"
}
```

Instance ids are the build123d labels (the root "Asm" is excluded by `occ.read_assembly`). Every scenario places the whole assembly at a seeded random rigid pose; `part.step` is always written in the part's own frame. Bands scale with L (the selection's bbox diagonal), so every distractor differs from the true counterpart by more than `g_max(L)` per side.

| Scenario | Selection | L (≈) | g_max | Expected | Forbidden (why) |
|---|---|---|---|---|---|
| chuck4 | key tip: 4 flats 7.8 mm | 17 | 0.51 | `Body` ×4 EXACT_FIT PRISMATIC (8.2 sockets, 0.2/side) | `Distractors`: 8.2×10 socket (1.1/side > g_max → INCOMPLETE_COVERAGE), 12×12 socket, 7.8 boss (relation sign) |
| vice_clearance | jaw underside strips + tongue sides | 73 | 2.2 | `Body` ×1 SLIDING_FIT PRISMATIC, `modelled_zero_gap` false (channel 20.2 vs tongue 20.0) | `OtherRails`: channel 28 (4/side) |
| vice_zero_gap | same | 73 | 2.2 | `Body` ×1 SLIDING_FIT PRISMATIC, `modelled_zero_gap` true (channel 20.0) | `OtherRails` |
| keyed_shaft | key sides + bottom (8 wide, 40 long) | 41 | 1.24 | `Shaft` ×1 EXACT_FIT PRISMATIC (closed pocket); `Hub` ×1 SLIDING_FIT PRISMATIC (through keyway 60 long, key inverted) | `Shaft2`: keyway 12 wide (2/side) |
| pulley_dshaft | D-bore cylinder + flat | 42 | 1.25 | `Motor` ×1 EXACT_FIT PRISMATIC (shaft 30, pulley 25, shoulder) | `Motor2`: Ø26 shaft with flat (−1 mm → size band); `Motor3`: Ø24 shaft without flat (no anchor) |

---

### Task 4.1: Builders, face selection, truth files

**Files:** Create `automate/fixtures.py`, `tests/unit/test_fixtures.py`.

- [ ] **Step 1: Write the failing test `tests/unit/test_fixtures.py`**

```python
import json

import numpy as np
import pytest

from automate import occ
from automate.fixtures import SCENARIOS, build_all, build_scenario, load_truth

EXPECTED_FACE_COUNTS = {"chuck4": 4, "vice_clearance": 4, "vice_zero_gap": 4, "keyed_shaft": 3}


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    out = tmp_path_factory.mktemp("fx")
    return out, build_all(out, seed=0)


def test_all_scenarios_written(built):
    out, dirs = built
    assert [d.name for d in dirs] == list(SCENARIOS)
    for d in dirs:
        for f in ("assembly.step", "part.step", "truth.json"):
            assert (d / f).exists(), (d, f)


def test_selected_faces_are_what_the_truth_says(built):
    _, dirs = built
    for d in dirs:
        t = load_truth(d)
        n = len(t["faces"])
        if t["scenario"] in EXPECTED_FACE_COUNTS:
            assert n == EXPECTED_FACE_COUNTS[t["scenario"]], t["scenario"]
        else:
            assert n >= 2                                    # bore (1+ faces) + flat
        faces = occ.faces(occ.read_part(d / "part.step"))
        assert max(t["faces"]) < len(faces)


def test_instances_present_and_labelled(built):
    _, dirs = built
    for d in dirs:
        t = load_truth(d)
        ids = {leaf.path for leaf in occ.read_assembly(d / "assembly.step")}
        for e in t["expected"]:
            assert e["instance"] in ids, (t["scenario"], e, ids)
        for f in t["forbidden"]:
            assert f in ids
        assert t["self_instance"] in ids


def test_chuck_key_flats_are_7_8_apart(built):
    _, dirs = built
    d = [x for x in dirs if x.name == "chuck4"][0]
    t = load_truth(d)
    fs = occ.faces(occ.read_part(d / "part.step"))
    pts = [occ.face_point_normal(fs[i]) for i in t["faces"]]
    n0, p0 = pts[0][1], pts[0][0]
    opp = [p for p, n in pts if n @ n0 < -0.99][0]
    assert n0 @ (p0 - opp) == pytest.approx(7.8, abs=1e-6)


def test_deterministic_and_seed_changes_pose(tmp_path):
    a = build_scenario("chuck4", tmp_path / "a", seed=3)
    b = build_scenario("chuck4", tmp_path / "b", seed=3)
    c = build_scenario("chuck4", tmp_path / "c", seed=4)
    assert load_truth(a) == load_truth(b)
    wa = {l.path: l.world for l in occ.read_assembly(a / "assembly.step")}
    wb = {l.path: l.world for l in occ.read_assembly(b / "assembly.step")}
    wc = {l.path: l.world for l in occ.read_assembly(c / "assembly.step")}
    assert all(np.allclose(wa[k], wb[k]) for k in wa)
    assert not np.allclose(wa["Body"], wc["Body"])


def test_lathe_truth_file_is_valid():
    from pathlib import Path

    t = json.loads((Path(__file__).resolve().parents[2] / "fixtures" / "lathe_chuck_key" / "truth.json").read_text())
    assert t["faces"] == [1, 3, 15, 17]
    assert [e["instance"] for e in t["expected"]] == [f"TOS Svitavy 125.1/Assem1.1/Pinion M1.8 10T.{k}" for k in (1, 2, 3)]
```

- [ ] **Step 2: Run to verify it fails**

Run: `$PY -m pytest -q tests/unit/test_fixtures.py`
Expected: FAIL with `ModuleNotFoundError: No module named 'automate.fixtures'`.

- [ ] **Step 3: Write `automate/fixtures.py`**

```python
"""Scenario assemblies for the brief's mating cases, generated with build123d, with ground truth.

Every scenario: the assembly is placed at a seeded random rigid pose; part.step is the selected part
in its own frame; truth.json lists the selected face ids and the expected matches (design 12)."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Callable

import numpy as np
from build123d import Align, Box, Compound, Cylinder, Location, Pos, Rot, export_step

from automate import occ

SCENARIOS = ("chuck4", "vice_clearance", "vice_zero_gap", "keyed_shaft", "pulley_dshaft")
MIN = (Align.CENTER, Align.CENTER, Align.MIN)
MAX = (Align.CENTER, Align.CENTER, Align.MAX)
Pred = Callable[[str, dict, np.ndarray, np.ndarray], bool]   # (stype, params, outward normal, centroid)


def _label(shape, label: str):
    shape.label = label
    return shape


def _random_location(seed: int) -> Location:
    rng = np.random.default_rng(seed)
    angles = rng.uniform(-180.0, 180.0, size=3)
    offset = rng.uniform(-300.0, 300.0, size=3)
    return Location(tuple(float(x) for x in offset), tuple(float(a) for a in angles))


def _select(part_path: Path, pred: Pred) -> list[int]:
    out = []
    for i, f in enumerate(occ.faces(occ.read_part(part_path))):
        stype, prm = occ.face_surface(f, 0.01)
        _, n = occ.face_point_normal(f)
        _, c = occ.face_area_centroid(f)
        if pred(stype, prm, n, c):
            out.append(i)
    return out


# ------------------------------------------------------------------ parts

def _chuck_key():
    """Square-tipped chuck key along +z: tip = Ø10 bar with 4 flats 7.8 across (z 0..13)."""
    tip = Cylinder(5, 13, align=MIN) & Box(7.8, 7.8, 13, align=MIN)
    shank = Pos(0, 0, 13) * Cylinder(7, 30, align=MIN)
    bar = Pos(0, 0, 40) * Rot(0, 90, 0) * Cylinder(4, 80)
    return tip + shank + bar


def _stadium(width: float, length: float, height: float):
    """Prism along x of `height`, footprint = slot of `width` (y) and overall `length` (z), centred."""
    core = Box(height, width, length - width)
    ends = [Pos(0, 0, s * (length - width) / 2) * Rot(0, 90, 0) * Cylinder(width / 2, height) for s in (-1, 1)]
    return core + ends[0] + ends[1]


# ------------------------------------------------------------------ scenarios

def _chuck4():
    body = Cylinder(50, 30, align=MIN)
    for k, spin in enumerate((0.0, 17.0, 33.0, 61.0)):
        a = np.radians(90.0 * k)
        body = body - Pos(30 * np.cos(a), 30 * np.sin(a), 30 - 5.5) * Rot(0, 0, spin) * Box(8.2, 8.2, 11)
    dis = Box(120, 40, 20, align=MIN)
    dis = dis - Pos(-40, 0, 20 - 5.5) * Box(8.2, 10.0, 11)
    dis = dis - Pos(0, 0, 20 - 5.5) * Box(12.0, 12.0, 11)
    dis = dis + Pos(40, 0, 20) * Box(7.8, 7.8, 11, align=MIN)
    key = _chuck_key()
    children = [_label(body, "Body"), _label(Pos(160, 0, 0) * dis, "Distractors"), _label(Pos(0, -120, 0) * key, "Key")]

    def pred(stype, prm, n, c):
        return stype == "plane" and abs(n[2]) < 1e-6 and c[2] < 13.0

    truth = {"expected": [{"instance": "Body", "count": 4, "verdict": "EXACT_FIT", "motion": "PRISMATIC"}],
             "forbidden": ["Distractors"], "self_instance": "Key",
             "notes": "4 sockets 8.2 mm (0.2 mm/side) at spins 0/17/33/61 deg; distractors 8.2x10, 12x12, 7.8 boss"}
    return children, key, pred, truth


def _vice(channel: float, zero_gap: bool):
    def rails_body(ch: float):
        rail_w = (70 - ch) / 2
        base = Box(160, 70, 12, align=MIN)
        for s in (-1, 1):
            base = base + Pos(0, s * (ch / 2 + rail_w / 2), 12) * Box(160, rail_w, 10, align=MIN)
        return base

    body = rails_body(channel) + Pos(-72.5, 0, 22) * Box(15, 70, 30, align=MIN)      # fixed jaw at -x end
    jaw = Box(40, 60, 20, align=MIN) + Pos(0, 0, -8) * Box(40, 20.0, 8, align=MIN)     # tongue z in [-8, 0]
    other = rails_body(28.0)
    children = [_label(body, "Body"), _label(Pos(20, 0, 22) * jaw, "Jaw"), _label(Pos(0, 150, 0) * other, "OtherRails")]

    def pred(stype, prm, n, c):
        underside = stype == "plane" and n[2] < -0.99 and abs(c[2]) < 1e-6
        tongue_side = stype == "plane" and abs(n[1]) > 0.99 and -8.0 < c[2] < 0.0
        return underside or tongue_side

    truth = {"expected": [{"instance": "Body", "count": 1, "verdict": "SLIDING_FIT", "motion": "PRISMATIC",
                           "modelled_zero_gap": zero_gap}],
             "forbidden": ["OtherRails"], "self_instance": "Jaw",
             "notes": f"tongue 20.0 in channel {channel}; distractor channel 28"}
    return children, jaw, pred, truth


def _keyed_shaft():
    def shaft_with_pocket(width: float):
        shaft = Cylinder(15, 120, align=MIN)
        return shaft - Pos(16, 0, 60) * _stadium(width, 40, 10)        # pocket floor at x = 11

    shaft = shaft_with_pocket(8.0)
    shaft2 = shaft_with_pocket(12.0)
    key = _stadium(8.0, 40, 7)                                          # x in [-3.5, 3.5]; bottom x = -3.5
    hub = Cylinder(30, 60, align=MIN) - Cylinder(15, 60, align=MIN) - Pos(16.15, 0, 30) * Box(4.3, 8, 60)
    children = [_label(shaft, "Shaft"), _label(Pos(0, 0, 30) * hub, "Hub"),
                _label(Pos(0, 120, 0) * shaft2, "Shaft2"), _label(Pos(0, -80, 0) * key, "Key")]

    def pred(stype, prm, n, c):
        return stype == "plane" and (abs(n[1]) > 0.99 or n[0] < -0.99)

    truth = {"expected": [{"instance": "Shaft", "count": 1, "verdict": "EXACT_FIT", "motion": "PRISMATIC"},
                          {"instance": "Hub", "count": 1, "verdict": "SLIDING_FIT", "motion": "PRISMATIC"}],
             "forbidden": ["Shaft2"], "self_instance": "Key",
             "notes": "key 8x7x40 (rounded ends); shaft closed pocket 8 wide; hub through keyway 8 wide, 60 long; Shaft2 pocket 12 wide"}
    return children, key, pred, truth


def _pulley_dshaft():
    def motor(radius: float, flat_at: float | None):
        m = Box(80, 80, 100, align=MAX) + Cylinder(radius, 30, align=MIN)
        if flat_at is not None:
            m = m - Pos(flat_at + 5, 0, 15) * Box(10, 2 * radius + 10, 30)
        return m

    pulley = Cylinder(30, 25, align=MIN) - (Cylinder(12, 25, align=MIN) - Pos(15.5, 0, 12.5) * Box(10, 30, 25))
    children = [_label(motor(12.0, 10.5), "Motor"), _label(Pos(200, 0, 0) * motor(13.0, 11.5), "Motor2"),
                _label(Pos(-200, 0, 0) * motor(12.0, None), "Motor3"), _label(Pos(0, 150, 0) * pulley, "Pulley")]

    def pred(stype, prm, n, c):
        bore = stype == "cylinder" and abs(prm["radius"] - 12.0) < 1e-6
        flat = stype == "plane" and n[0] < -0.99
        return bore or flat

    truth = {"expected": [{"instance": "Motor", "count": 1, "verdict": "EXACT_FIT", "motion": "PRISMATIC"}],
             "forbidden": ["Motor2", "Motor3"], "self_instance": "Pulley",
             "notes": "D-bore 24/flat 10.5 on D-shaft 24/flat 10.5, shaft 30 long, pulley 25; Motor2 shaft 26; Motor3 no flat"}
    return children, pulley, pred, truth


_BUILDERS = {
    "chuck4": _chuck4,
    "vice_clearance": lambda: _vice(20.2, zero_gap=False),
    "vice_zero_gap": lambda: _vice(20.0, zero_gap=True),
    "keyed_shaft": _keyed_shaft,
    "pulley_dshaft": _pulley_dshaft,
}


def build_scenario(name: str, out_dir: Path, seed: int = 0) -> Path:
    children, part, pred, truth = _BUILDERS[name]()
    d = Path(out_dir) / name
    d.mkdir(parents=True, exist_ok=True)
    loc = _random_location(seed)
    placed = [_label(c.moved(loc), c.label) for c in children]
    export_step(Compound(label="Asm", children=placed), str(d / "assembly.step"))
    export_step(part, str(d / "part.step"))
    faces = _select(d / "part.step", pred)
    record = {"scenario": name, "assembly": "assembly.step", "part": "part.step", "faces": faces, "seed": seed, **truth}
    (d / "truth.json").write_text(json.dumps(record, indent=2, sort_keys=True))
    return d


def build_all(out_dir: Path, seed: int = 0) -> list[Path]:
    return [build_scenario(n, out_dir, seed) for n in SCENARIOS]


def load_truth(scenario_dir: Path) -> dict:
    return json.loads((Path(scenario_dir) / "truth.json").read_text())
```

- [ ] **Step 4: Write `fixtures/lathe_chuck_key/truth.json`**

```json
{
  "scenario": "lathe_chuck_key",
  "assembly_path_env": "AUTOMATE_LATHE",
  "assembly_path_default": "/Users/sidgraph/cad_design/lathe-wm290-1.snapshot.7/WM290V_RedrawStart.stp",
  "extract_instance": "TOS Svitavy 125.1/Assem1.1/Key.1",
  "faces": [1, 3, 15, 17],
  "expected": [
    {"instance": "TOS Svitavy 125.1/Assem1.1/Pinion M1.8 10T.1", "count": 1, "verdict": "EXACT_FIT", "motion": "PRISMATIC"},
    {"instance": "TOS Svitavy 125.1/Assem1.1/Pinion M1.8 10T.2", "count": 1, "verdict": "EXACT_FIT", "motion": "PRISMATIC"},
    {"instance": "TOS Svitavy 125.1/Assem1.1/Pinion M1.8 10T.3", "count": 1, "verdict": "EXACT_FIT", "motion": "PRISMATIC"}
  ],
  "forbidden": [],
  "self_instance": "TOS Svitavy 125.1/Assem1.1/Key.1",
  "seed": null,
  "notes": "The brief's own example. Key tip 7.8 mm across flats, pinion sockets 8.2 mm (0.2 mm/side). Key.1 is seated in Pinion.1 (in-situ self-check). Any match outside the three pinions counts as a false positive."
}
```

- [ ] **Step 5: Run tests**

Run: `$PY -m pytest -q tests/unit/test_fixtures.py`
Expected: `6 passed`.

If a builder raises inside build123d (boolean or API differences in 0.13.0), fix the builder, not the scenario intent: the geometry in the table above (sizes, gaps, positions) is the contract. If a face predicate selects a different count than the table, print `$PY -m automate.cli inspect --part <dir>/part.step` and correct the predicate.

- [ ] **Step 6: Commit**

```bash
git add automate/fixtures.py fixtures/lathe_chuck_key/truth.json tests/unit/test_fixtures.py
git commit -m "feat(fixtures): brief scenarios (chuck4, vice x2, keyed shaft, D-shaft pulley) + lathe truth

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

Note: `inspect` needs T01's `load.py`; in your worktree it may not exist yet. Use this instead:
`$PY -c "from automate import occ;import sys;[print(i,occ.face_surface(f,0.01)[0],occ.face_point_normal(f)[1].round(3),occ.face_area_centroid(f)[1].round(2)) for i,f in enumerate(occ.faces(occ.read_part(sys.argv[1])))]" <dir>/part.step`
