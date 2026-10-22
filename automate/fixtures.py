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
        # pocket floor at x = 10: walls 4.46 mm high at y = +-4, i.e. > half the 7 mm key side (overlap_min)
        return shaft - Pos(15, 0, 60) * _stadium(width, 40, 10)

    shaft = shaft_with_pocket(8.0)
    shaft2 = shaft_with_pocket(12.0)
    key = _stadium(8.0, 40, 7)                                          # x in [-3.5, 3.5]; bottom x = -3.5
    # a separate hub (not mounted on the shaft, so the two mates are independent) with an 80 mm through
    # keyway: inverted key (bottom on the roof) slides 80 - 32 + slack > 2 delta = 40 mm
    hub = Cylinder(30, 80, align=MIN) - Cylinder(15, 80, align=MIN) - Pos(16.15, 0, 40) * Box(4.3, 8, 80)
    children = [_label(shaft, "Shaft"), _label(Pos(0, -160, 0) * hub, "Hub"),
                _label(Pos(0, 120, 0) * shaft2, "Shaft2"), _label(Pos(0, -80, 0) * key, "Key")]

    def pred(stype, prm, n, c):
        return stype == "plane" and (abs(n[1]) > 0.99 or n[0] < -0.99)

    truth = {"expected": [{"instance": "Shaft", "count": 1, "verdict": "EXACT_FIT", "motion": "PRISMATIC"},
                          {"instance": "Hub", "count": 1, "verdict": "SLIDING_FIT", "motion": "PRISMATIC"}],
             "forbidden": ["Shaft2"], "self_instance": "Key",
             "notes": "key 8x7x40 (rounded ends); shaft closed pocket 8 wide, floor 4.46 below the surface at the walls; "
                      "separate hub with through keyway 8 wide, 80 long; Shaft2 pocket 12 wide"}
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

    # The D-bore can slide 17.5 mm along the 30 mm shaft (no set screw, zero modelled clearance): with
    # slide_rel 0.25 that is >= 2*delta = 12.5 mm, so it is a modelled-zero-gap sliding fit.
    truth = {"expected": [{"instance": "Motor", "count": 1, "verdict": "SLIDING_FIT", "motion": "PRISMATIC",
                           "modelled_zero_gap": True}],
             "forbidden": ["Motor2", "Motor3"], "self_instance": "Pulley",
             "notes": "D-bore 24/flat 10.5 on D-shaft 24/flat 10.5, shaft 30 long, pulley 25; Motor2 shaft 26; Motor3 no flat"}
    return children, pulley, pred, truth


_BUILDERS = {
    "chuck4": _chuck4,
    "vice_clearance": lambda: _vice(20.4, zero_gap=False),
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
