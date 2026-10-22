import dataclasses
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
    X = [1.0, 0, 0]                                           # size_u along x: the halves split x
    two = [plane_patch([-2.5, 0, 0], [0, 0, 1], 5, 10, u_dir=X), plane_patch([2.5, 0, 0], [0, 0, 1], 5, 10, u_dir=X)]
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


def test_evidence_invariant_under_rigid_motion():
    T = make_T(rotation_about(np.array([1.0, 2.0, 3.0]), 0.7), np.array([10.0, -4.0, 2.5]))
    peg = square_peg(7.8, height=11.0)
    sock = square_socket(8.2, depth=11.0)
    ev0, r0, _ = evaluate_contacts(peg, [[s] for s in sock], B)
    ev1, r1, _ = evaluate_contacts([transform_lf(p, T) for p in peg], [[transform_lf(s, T)] for s in sock], B)
    assert r0 is None and r1 is None
    for k in ev0:
        assert ev1[k].gap_mean == pytest.approx(ev0[k].gap_mean, abs=1e-9)
        assert ev1[k].overlap == pytest.approx(ev0[k].overlap, abs=1e-6)
        assert ev1[k].normal_opposition == pytest.approx(ev0[k].normal_opposition, abs=1e-9)


from build123d import Box, Compound, Location, export_step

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

    sheets = dict(insts, Other=dataclasses.replace(insts["Other"], is_sheet=True))
    ok, vol, depth, unverified = InterferenceChecker(part, sheets, cfg, cfg.bands(L=20.0)).check(seated, ["Other"])
    assert ok and vol is None and depth is None and unverified


def test_point_triangle_distance_matches_dense_sampling():
    from automate.verify import _point_triangle_distance

    rng = np.random.default_rng(0)
    a, b, c, p = (rng.normal(size=(100, 3)) for _ in range(4))
    d = _point_triangle_distance(p, a, b, c)
    uv = rng.random((20000, 2))
    uv[uv.sum(1) > 1] = 1 - uv[uv.sum(1) > 1]
    for i in range(len(p)):
        dense = np.linalg.norm(a[i] + uv[:, :1] * (b[i] - a[i]) + uv[:, 1:] * (c[i] - a[i]) - p[i], axis=1).min()
        assert d[i] <= dense + 1e-12 and d[i] == pytest.approx(dense, abs=0.03)
