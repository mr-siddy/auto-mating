import numpy as np
import pytest

from automate.config import load_config
from automate.descriptor import build_descriptor, choose_anchor
from automate.geometry import make_T, rotation_about, transform_lf
from automate.model import Hypothesis, Instance, ReasonCode, Rejection
from automate.search import TargetIndex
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
