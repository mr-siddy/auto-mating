import numpy as np
import pytest

from automate.config import load_config
from automate.fit import Travel, shifted, travel_along
from automate.model import ReasonCode

CFG = load_config()
Z = np.array([0, 0, 1.0])


def _interval_overlap(a0, a1, b0, b1):
    return max(0.0, min(a1, b1) - max(a0, b0))


def test_key_bottoms_out_one_sided():
    B = CFG.bands(L=17.0)
    # selected flats span z in [s, s+13]; socket walls span [0, 11]; below z=0 is the floor (interference)
    m = lambda T: _interval_overlap(T[2, 3], T[2, 3] + 13, 0, 11) / 13
    bad = lambda T: T[2, 3] < -1e-9
    T0 = np.eye(4)
    T0[2, 3] = -1.0                                      # starts 1 mm through the floor (centroid-aligned pose)
    tr = travel_along(m, bad, T0, Z, B, CFG, (-1.0, 12.0), (0.0, 11.0))
    assert isinstance(tr, Travel)
    assert tr.lo_stop == "interference" and tr.hi_stop == "overlap"
    assert T0[2, 3] + tr.seat == pytest.approx(0.0, abs=0.01)          # seated on the floor
    assert tr.s_hi - tr.s_lo == pytest.approx(4.5, abs=0.02)            # withdraw until 6.5/13 overlap
    assert tr.s_hi - tr.s_lo < 2 * B.delta(13.0)                        # one-sided -> exact


def test_slider_two_sided():
    B = CFG.bands(L=73.0)
    m = lambda T: _interval_overlap(T[0, 3], T[0, 3] + 40, -80, 80) / 40
    bad = lambda T: T[0, 3] < -65.0
    T0 = np.eye(4)
    T0[0, 3] = 0.0
    tr = travel_along(m, bad, T0, np.array([1.0, 0, 0]), B, CFG, (0.0, 40.0), (-80.0, 80.0))
    assert tr.s_lo == pytest.approx(-65.0, abs=0.05) and tr.s_hi == pytest.approx(60.0, abs=0.05)
    assert tr.s_hi - tr.s_lo >= 2 * B.delta(40.0)


def test_no_contact_and_all_interfering():
    B = CFG.bands(L=10.0)
    assert travel_along(lambda T: 0.0, lambda T: False, np.eye(4), Z, B, CFG, (0, 1), (5, 6)) == ReasonCode.LOW_OVERLAP
    assert travel_along(lambda T: 1.0, lambda T: True, np.eye(4), Z, B, CFG, (0, 1), (0, 1)) == ReasonCode.INTERFERENCE


def test_shifted():
    assert shifted(np.eye(4), Z, 2.5)[:3, 3] == pytest.approx([0, 0, 2.5])


def test_low_overlap_never_checks_interference():
    calls = []
    B = CFG.bands(L=10.0)
    r = travel_along(lambda T: 0.1, lambda T: calls.append(1) or False, np.eye(4), Z, B, CFG, (0, 1), (0, 1))
    assert r == ReasonCode.LOW_OVERLAP and calls == []


def test_seat_and_stop_use_true_contact_not_i_max():
    # Regression (lathe T08 run): with a boolean "interferes beyond i_max" the key bottomed out 0.1 mm
    # inside the socket floor (~5 mm3 common volume). With the penetration depth and allow = lin_tol the
    # seat and the stop are on the floor.
    B = CFG.bands(L=17.0)
    m = lambda T: _interval_overlap(T[2, 3], T[2, 3] + 13, 0, 11) / 13
    depth = lambda T: max(0.0, -T[2, 3])                 # penetration into the floor at z = 0
    T0 = np.eye(4)
    T0[2, 3] = -1.0
    old = travel_along(m, lambda T: depth(T) > B.i_max, T0, Z, B, CFG, (-1.0, 12.0), (0.0, 11.0))
    assert T0[2, 3] + old.seat == pytest.approx(-B.i_max, abs=0.01)      # what the boolean gave
    tr = travel_along(m, depth, T0, Z, B, CFG, (-1.0, 12.0), (0.0, 11.0), allow=B.lin_tol)
    z = T0[2, 3] + tr.seat
    assert -B.lin_tol <= z <= 0.01 and tr.lo_stop == "interference"
    assert tr.s_hi - tr.s_lo == pytest.approx(4.5, abs=0.02)


def test_zero_play_fit_between_grid_points_is_found():
    # Regression (keyed_shaft): an exact-length key in a closed pocket is clear only within ~lin_tol of
    # one position, which the L/20 grid misses; every grid seat interfered -> INTERFERENCE rejection.
    B = CFG.bands(L=41.4)
    m = lambda T: 1.0
    v = lambda T: abs(T[2, 3] - 0.687)                   # V-shaped depth: both rounded ends touch at 0.687
    tr = travel_along(m, v, np.eye(4), Z, B, CFG, (0.0, 40.0), (0.0, 40.0), allow=B.lin_tol)
    assert isinstance(tr, Travel) and tr.seat == pytest.approx(0.687, abs=B.lin_tol)
    assert tr.s_hi - tr.s_lo <= 2 * B.lin_tol + 1e-9
    # never clear to lin_tol but within i_max (a slightly over-long key): seated there with zero travel
    w = lambda T: abs(T[2, 3] - 0.687) + 0.05
    tr = travel_along(m, w, np.eye(4), Z, B, CFG, (0.0, 40.0), (0.0, 40.0), allow=B.lin_tol)
    assert tr.seat == pytest.approx(0.687, abs=1e-6) and tr.s_lo == tr.s_hi == tr.seat
    # deeper than i_max everywhere: rejected
    d = lambda T: abs(T[2, 3] - 0.687) + 1.0
    assert travel_along(m, d, np.eye(4), Z, B, CFG, (0.0, 40.0), (0.0, 40.0), allow=B.lin_tol) == ReasonCode.INTERFERENCE
