import math

import numpy as np
import pytest

from automate.config import load_config
from automate.descriptor import node_compatible, node_gap, relation, relations_consistent
from automate.geometry import complement_surface
from automate.model import Surface
from tests.helpers import square_peg, square_socket

B = load_config().bands(L=17.0)
Z = np.array([0.0, 0, 1])


def _rel_matrix(surfs):
    return {(i, j): relation(surfs[i], surfs[j], B) for i in range(len(surfs)) for j in range(len(surfs)) if i != j}


def test_peg_complement_equals_socket_relations():
    peg = [complement_surface(l.surface) for l in square_peg(7.8)]
    sock = [l.surface for l in square_socket(8.2, center=(30, 5, 0), spin=0.7)]
    rp, rs = _rel_matrix(peg), _rel_matrix(sock)
    # same node order: peg face k faces socket wall k after rotating by 0.7 rad
    assert all(relations_consistent(rp[k], rs[k], B) for k in rp)
    assert rp[(0, 2)].dist == pytest.approx(7.8) and rs[(0, 2)].dist == pytest.approx(8.2)


def test_boss_is_not_a_peg_complement():
    peg = [complement_surface(l.surface) for l in square_peg(7.8)]
    boss = [l.surface for l in square_peg(7.8)]               # same size, outward normals
    assert not relations_consistent(relation(peg[0], peg[2], B), relation(boss[0], boss[2], B), B)


def test_wrong_width_socket_rejected():
    peg = [complement_surface(l.surface) for l in square_peg(7.8)]
    wide = [l.surface for l in square_socket(10.0)]
    assert not relations_consistent(relation(peg[0], peg[2], B), relation(wide[0], wide[2], B), B)


def test_perpendicular_planes_have_no_distance():
    peg = [complement_surface(l.surface) for l in square_peg(7.8)]
    r = relation(peg[0], peg[1], B)
    assert r.kind == "plane-plane" and r.cos == pytest.approx(0.0, abs=1e-12) and r.dist is None


def test_node_size_band_direction():
    shaft_c = complement_surface(Surface("cylinder", np.zeros(3), Z, 5.0, +1))   # complement: concave
    hole_ok = Surface("cylinder", np.zeros(3), Z, 5.2, -1)
    hole_small = Surface("cylinder", np.zeros(3), Z, 4.5, -1)
    hole_big = Surface("cylinder", np.zeros(3), Z, 6.0, -1)
    assert node_gap(shaft_c, hole_ok) == pytest.approx(0.2)
    assert node_compatible(shaft_c, hole_ok, B)
    assert not node_compatible(shaft_c, hole_small, B)     # -0.5 < -i_max
    assert not node_compatible(shaft_c, hole_big, B)       # +1.0 > g_max
    bore_c = complement_surface(Surface("cylinder", np.zeros(3), Z, 12.0, -1))   # pulley bore -> shaft
    assert node_gap(bore_c, Surface("cylinder", np.zeros(3), Z, 12.0, +1)) == pytest.approx(0.0)
    assert not node_compatible(bore_c, Surface("cylinder", np.zeros(3), Z, 13.0, +1), B)


def test_axis_relations():
    a = Surface("cylinder", np.zeros(3), Z, 4.0, -1)
    b = Surface("cylinder", np.array([30.0, 0, 0]), -Z, 4.0, -1)
    r = relation(a, b, B)
    assert r.kind == "axis-axis" and r.cos == pytest.approx(1.0) and r.dist == pytest.approx(30.0)
    p = Surface("plane", np.array([0, 0, 10.0]), np.array([1.0, 0, 0]), None, 0)
    rp = relation(p, a, B)
    assert rp.kind == "axis-plane" and rp.dist == pytest.approx(0.0)
    assert relation(a, p, B) == rp                                  # axis-plane is order-independent


from automate.descriptor import SelectionError, build_descriptor, choose_anchor, find_symmetries, fixes_rotation
from automate.geometry import complement_lf
from automate.model import Instance


def _fake_part(lfs):
    return Instance(instance_id="PART", product="p", world=np.eye(4), is_sheet=False, shape=None, faces=[],
                    logical=lfs, face_to_lid={m: l.lid for l in lfs for m in l.members}, model_tol=1e-7,
                    volume=1.0, area=1.0, shape_key="k")


def test_square_flats_have_eight_symmetries():
    nodes = [complement_lf(l) for l in square_peg(7.8)]
    syms = find_symmetries(nodes, B)
    assert len(syms) == 8 and (0, 1, 2, 3) in syms


def test_build_descriptor_complements_and_sizes():
    part = _fake_part(square_peg(7.8, height=13.0))
    d = build_descriptor(part, [0, 1, 2, 3], load_config())
    assert len(d.nodes) == 4 and d.node_face_ids == [[0], [1], [2], [3]]
    assert d.nodes[0].surface.direction == pytest.approx(-d.selected[0].surface.direction)
    assert d.L == pytest.approx(math.sqrt(7.8**2 + 7.8**2 + 13.0**2), rel=0.05)
    assert len(d.symmetries) == 8 and not d.degenerate
    assert set(d.relations) == {(i, j) for i in range(4) for j in range(4) if i != j}


def test_bad_face_ids_raise():
    with pytest.raises(SelectionError):
        build_descriptor(_fake_part(square_peg()), [99], load_config())


def test_single_plane_is_degenerate():
    d = build_descriptor(_fake_part(square_peg()), [0], load_config())
    assert d.degenerate


def test_anchor_prefers_rotation_fixing_and_selective():
    part = _fake_part(square_peg(7.8))
    d = build_descriptor(part, [0, 1, 2, 3], load_config())
    counts = {(0, 1): 50, (0, 2): 1, (0, 3): 40, (1, 2): 30, (1, 3): 2, (2, 3): 60}
    a = choose_anchor(d, B, lambda i, j: counts[(min(i, j), max(i, j))])
    # (0,2) and (1,3) are opposite (parallel) flats -> they do not fix rotation, despite low counts.
    # Among rotation-fixing pairs the smallest count is (1,2) = 30.
    assert a == (1, 2)
    assert fixes_rotation(d.nodes[1].surface, d.nodes[2].surface, B)
    assert not fixes_rotation(d.nodes[0].surface, d.nodes[2].surface, B)
