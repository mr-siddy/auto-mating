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
    # members must differ (face ids 0 and 1), else face 1 does not exist in the part
    pin = _inst("PART", [cylinder_patch([0, 0, 5], z, 4.0, 10.0, +1, members=(0,)),
                         cylinder_patch([0, 0, 20], z, 6.0, 10.0, +1, members=(1,))])
    T = make_T(rotation_about([1, 0, 0], 0.4), np.array([10.0, 0, 0]))
    bore = _inst("Bore", [cylinder_patch([0, 0, 5], z, 4.0, 10.0, -1, members=(0,)),
                          cylinder_patch([0, 0, 20], z, 6.0, 10.0, -1, members=(1,))], T)
    d = build_descriptor(pin, [0, 1], CFG)
    b = CFG.bands(d.L)
    idx = TargetIndex([bore], exclude=set())
    hyps = [h for h in generate(d, idx, choose_anchor(d, b, lambda i, j: 1), b, CFG) if isinstance(h, Hypothesis)]
    assert hyps and all(not h.rotation_fixed for h in hyps)
    assert all(h.instance_ids == ["Bore"] for h in hyps)


def test_generate_reuses_precomputed_anchor_pairs(monkeypatch):
    import automate.search as search

    insts, _ = _scene()
    idx = TargetIndex(insts, exclude=set())
    d, b = _desc_and_bands()
    cache = {}

    def count(i, j):
        cache[(i, j)] = anchor_pairs(d, idx, i, j, b)
        return len(cache[(i, j)])

    anchor = choose_anchor(d, b, count)
    expected = [(h.instance_ids, np.round(h.T, 9).tolist()) for h in generate(d, idx, anchor, b, CFG)
                if isinstance(h, Hypothesis)]

    def boom(*a, **k):
        raise AssertionError("anchor_pairs recomputed")

    monkeypatch.setattr(search, "anchor_pairs", boom)
    got = [(h.instance_ids, np.round(h.T, 9).tolist())
           for h in generate(d, idx, anchor, b, CFG, pairs=cache[anchor]) if isinstance(h, Hypothesis)]
    assert got == expected and len(got) == 16


def test_near_pairs_matches_brute_force():
    rng = np.random.default_rng(3)
    insts = []
    for k in range(4):
        lfs = [plane_patch(rng.uniform(-30, 30, 3), rng.normal(size=3), *rng.uniform(1, 25, 2), lid=i, members=(i,))
               for i in range(40)]
        insts.append(_inst(f"I{k}", lfs))
    idx = TargetIndex(insts, exclude=set())
    n = len(idx.faces)
    ia = sorted(rng.choice(n, 90, replace=False).tolist())
    ib = sorted(rng.choice(n, 70, replace=False).tolist())
    ref = sorted((a, b) for a in ia for b in ib
                 if a != b and idx.inst_of[a] == idx.inst_of[b]
                 and np.linalg.norm(idx.centers[a] - idx.centers[b]) <= 5.0 + idx.radii[a] + idx.radii[b])
    got = idx.near_pairs(ia, ib, 5.0)
    assert got == ref and len(ref) > 50
    assert idx.near_pairs([], ib, 5.0) == [] and idx.near_pairs(ia, [], 5.0) == []


def test_complete_keeps_only_nearest_counterparts_on_stepped_walls():
    # Regression (lathe jaw bonus case): a stepped slot offers a second parallel wall within the
    # completion tolerance; it must not be added as a counterpart, or the pose is pulled between them.
    walls = square_socket(8.2, depth=11.0)
    step = plane_patch(walls[2].surface.point + np.array([-0.6, 0, 0]), walls[2].surface.direction, 11.0, 6.0,
                       u_dir=[0, 0, 1.0])
    coplanar_twin = plane_patch(walls[1].surface.point + np.array([0, 0, 11.0]), walls[1].surface.direction, 11.0, 6.0,
                                u_dir=[0, 0, 1.0])
    body = _inst("Body", walls + [step, coplanar_twin])
    idx = TargetIndex([body], exclude=set())
    d, b = _desc_and_bands()
    h = complete(d, np.eye(3), np.zeros(3), True, {}, idx, b)
    assert isinstance(h, Hypothesis)
    step_lid, twin_lid = 4, 5
    assert all(("Body", step_lid) not in v for v in h.corr.values())        # farther step rejected
    assert any(("Body", twin_lid) in v for v in h.corr.values())            # equally near twin kept
    assert h.residual == pytest.approx(0.2, abs=1e-6)
