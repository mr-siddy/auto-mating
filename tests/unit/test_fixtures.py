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
