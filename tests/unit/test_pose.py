import numpy as np
import pytest

from automate.config import load_config
from automate.geometry import complement_surface, make_T, rotation_about, transform_surface
from automate.model import Surface
from automate.pose import kabsch, minimal_rotation, rotation_candidates, solve_pose, solve_translation
from tests.helpers import square_peg

B = load_config().bands(L=17.0)
RNG = np.random.default_rng(7)


def _random_R():
    q = RNG.normal(size=4)
    q /= np.linalg.norm(q)
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def test_kabsch_recovers_rotation():
    R0 = _random_R()
    u = RNG.normal(size=(5, 3))
    assert kabsch(u, u @ R0.T) == pytest.approx(R0, abs=1e-9)


def test_minimal_rotation_maps_vector():
    u, v = np.array([1.0, 0, 0]), np.array([0, 0, -1.0])
    assert minimal_rotation(u, v) @ u == pytest.approx(v)
    assert minimal_rotation(u, -u) @ u == pytest.approx(-u)


def test_solve_translation_free_direction_and_preference():
    # two opposite vertical planes x = +-4.1 (target) vs selected at +-3.9: x centred, y and z free
    A = np.array([[1.0, 0, 0], [-1.0, 0, 0]])
    b = np.array([0.2, 0.2])          # n.p = gap terms
    p, free, res = solve_translation(A, b, prefer=np.array([9.0, 5.0, -3.0]), sigma_tol=1e-6)
    assert free.shape == (3, 2)
    assert p == pytest.approx([0.0, 5.0, -3.0])
    assert res == pytest.approx(0.2)


@pytest.mark.parametrize("seed", range(5))
def test_pose_recovery_for_square_peg(seed):
    rng = np.random.default_rng(seed)
    R0 = _random_R()
    p0 = rng.uniform(-200, 200, size=3)
    T0 = make_T(R0, p0)
    peg = square_peg(7.8)
    sel = [complement_surface(l.surface) for l in peg]
    tgt = [transform_surface(s, T0) for s in sel]                # exact socket (zero clearance)
    pairs = [(sel[0], tgt[0]), (sel[1], tgt[1])]                 # perpendicular anchor
    sols = solve_pose(pairs, B, prefer=p0)
    assert any(np.allclose(R, R0, atol=1e-9) and fixed for R, p, free, res, fixed in sols)
    R, p, free, res, fixed = [s for s in sols if np.allclose(s[0], R0, atol=1e-9)][0]
    assert free.shape[1] == 1 and abs(free[:, 0] @ (R0 @ np.array([0, 0, 1.0]))) == pytest.approx(1.0)
    assert (p - p0) @ (R0 @ np.array([1.0, 0, 0])) == pytest.approx(0.0, abs=1e-9)


def test_cylinder_axis_sign_ambiguity_gives_two_candidates():
    z = np.array([0.0, 0, 1])
    sel = [Surface("cylinder", np.zeros(3), z, 5.0, -1), Surface("plane", np.array([5.0, 0, 0]), np.array([-1.0, 0, 0]), None, 0)]
    tgt = [Surface("cylinder", np.array([10.0, 0, 0]), z, 5.0, -1), Surface("plane", np.array([15.0, 0, 0]), np.array([-1.0, 0, 0]), None, 0)]
    cands = rotation_candidates(list(zip(sel, tgt)), B)
    assert len(cands) == 2 and all(fixed for _, fixed in cands)
