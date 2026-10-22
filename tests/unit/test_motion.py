import numpy as np
import pytest

from automate.config import load_config
from automate.model import Motion, ReasonCode, Surface, Verdict
from automate.motion import classify_motion, contact_rows, free_twists, translation_basis, verdict
from tests.helpers import cylinder_patch, plane_patch, sphere_patch, square_socket

B = load_config().bands(L=17.0)
L = 17.0
Z = np.array([0.0, 0, 1])


def _N(contacts):
    J = np.vstack([contact_rows(lf.surface, lf.samples, L) for lf in contacts])
    return free_twists(J)


def test_square_socket_is_prismatic_along_axis():
    N = _N(square_socket(8.2))
    assert classify_motion(N) == Motion.PRISMATIC
    t = translation_basis(N)
    assert t.shape == (3, 1) and abs(t[:, 0] @ Z) == pytest.approx(1.0)


def test_pin_in_hole_is_cylindrical():
    assert classify_motion(_N([cylinder_patch([5, 5, 0], Z, 4.0, 20.0, -1)])) == Motion.CYLINDRICAL


def test_ball_is_spherical():
    assert classify_motion(_N([sphere_patch([1, 2, 3], 5.0, -1)])) == Motion.SPHERICAL


def test_plate_on_plane_is_planar():
    assert classify_motion(_N([plane_patch([0, 0, 0], Z, 30, 30)])) == Motion.PLANAR


def test_cone_seat_is_revolute():
    cone = Surface("cone", np.array([0, 0, 0.0]), Z, np.radians(4), -1)
    pts = np.array([[np.cos(a) * 10 * np.tan(np.radians(4)) * 3, np.sin(a) * 10 * np.tan(np.radians(4)) * 3, 30.0]
                    for a in np.linspace(0, 2 * np.pi, 12, endpoint=False)])
    assert classify_motion(free_twists(contact_rows(cone, pts, L))) == Motion.REVOLUTE


def test_d_shaft_prismatic_and_with_shoulder_fixed():
    bore = cylinder_patch([0, 0, 0], Z, 12.0, 25.0, +1)
    flat = plane_patch([10.5, 0, 0], [1.0, 0, 0], 25.0, 8.0, u_dir=Z)
    assert classify_motion(_N([bore, flat])) == Motion.PRISMATIC
    shoulder = plane_patch([0, 0, -12.5], -Z, 40.0, 40.0)
    assert classify_motion(_N([bore, flat, shoulder])) == Motion.FIXED


def test_screw_like_twist_is_other():
    w = np.array([0, 0, 1.0])
    N = np.concatenate([w, np.array([0, 0, 0.3])])[:, None]   # rotation + translation along same axis, 1-dim
    assert classify_motion(N) == Motion.OTHER


@pytest.mark.parametrize("mn,mx,two,expect,reason,zero", [
    (0.18, 0.22, False, Verdict.EXACT_FIT, None, False),           # lathe key: 0.2 mm clearance, one-sided
    (0.0, 0.0, True, Verdict.SLIDING_FIT, None, True),             # vice drawn touching
    (0.0, 0.1, True, Verdict.SLIDING_FIT, None, False),            # vice with 0.1 mm clearance
    (0.0, 0.0, False, Verdict.EXACT_FIT, None, False),             # seated, zero gap
    (-0.05, -0.05, False, Verdict.INTERFERENCE_FIT, None, False),  # press fit
    (0.0, 0.8, False, None, ReasonCode.GAP_OUT_OF_BAND, False),
    (-0.3, 0.0, False, None, ReasonCode.INTERFERENCE, False),
])
def test_verdict_table(mn, mx, two, expect, reason, zero):
    v, r, flags = verdict(mn, mx, two, B)
    assert (v, r) == (expect, reason)
    if v is not None:
        assert flags["modelled_zero_gap"] is zero
