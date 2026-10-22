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


def _world_planes(leaf, ids=None):
    """(point, outward normal) in world for the planar faces of an assembly leaf."""
    W = leaf.world
    out = []
    for i, f in enumerate(occ.faces(leaf.shape)):
        if ids is not None and i not in ids:
            continue
        if occ.face_surface(f, 0.01)[0] != "plane":
            continue
        p, n = occ.face_point_normal(f)
        out.append((W[:3, :3] @ p + W[:3, 3], W[:3, :3] @ n))
    return out


def test_vice_clearance_is_beyond_the_exact_band(built):
    # Regression: 0.10 mm/side read as modelled_zero_gap, because eps_exact = 0.2 % of L = 0.145 mm for
    # the jaw selection (L ~ 72.5 mm). The fixture's clearance must exceed eps_exact (design amendment 9).
    from automate.config import load_config
    from automate.descriptor import build_descriptor
    from automate.load import load_part

    _, dirs = built
    d = [x for x in dirs if x.name == "vice_clearance"][0]
    t = load_truth(d)
    cfg = load_config()
    eps = cfg.bands(build_descriptor(load_part(d / "part.step", cfg), t["faces"], cfg).L).eps_exact
    leaves = {leaf.path: leaf for leaf in occ.read_assembly(d / "assembly.step")}
    jaw = _world_planes(leaves["Jaw"], set(t["faces"]))
    body = _world_planes(leaves["Body"])
    gaps = []
    for pj, nj in jaw:
        g = [float((pb - pj) @ nj) for pb, nb in body if nb @ nj < -0.999 and abs((pb - pj) @ nj) < 1.0]
        gaps.append(min(g, key=abs))
    side = [g for g in gaps if abs(g) > 1e-6]
    assert len(side) == 2 and all(g > eps for g in side), (gaps, eps)


def _axial_walls(leaf):
    """(height, length) in the part frame of planar side walls (normal +-y) running along local z."""
    out = []
    for f in occ.faces(leaf.shape):
        if occ.face_surface(f, 0.01)[0] != "plane":
            continue
        _, n = occ.face_point_normal(f)
        lo, hi = occ.bbox(f)
        if abs(n[1]) > 0.99 and hi[2] - lo[2] > 30:
            out.append((float(hi[0] - lo[0]), float(hi[2] - lo[2])))
    return out


def test_keyed_shaft_mates_are_independent_and_reachable(built):
    # Regression: the hub was mounted on the shaft, so the in-situ keyway spanned Hub+Shaft and neither
    # stated mate (Shaft EXACT, Hub SLIDING) existed on its own; the shaft pocket walls (3.46 mm) were
    # lower than half the 7 mm key side (overlap_min 0.5); and the 60 mm hub keyway gave less travel
    # at overlap_min than 2 delta = 40 mm.
    _, dirs = built
    d = [x for x in dirs if x.name == "keyed_shaft"][0]
    leaves = {leaf.path: leaf for leaf in occ.read_assembly(d / "assembly.step")}
    (a0, a1), (b0, b1) = [occ.bbox(occ.transform_shape(leaves[k].shape, leaves[k].world)) for k in ("Shaft", "Hub")]
    assert np.any(a1 < b0) or np.any(b1 < a0)
    shaft_walls = _axial_walls(leaves["Shaft"])
    assert shaft_walls and all(h > 3.5 for h, _ in shaft_walls)
    hub_walls = _axial_walls(leaves["Hub"])
    assert hub_walls and all(length >= 72 for _, length in hub_walls)   # 32 mm flat key side + 2 delta
