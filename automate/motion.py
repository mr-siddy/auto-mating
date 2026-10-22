"""Stage 8 maths: contact Jacobian, free twists, kinematic-pair classification and the
motion-first fit verdict (design 8)."""
from __future__ import annotations

import numpy as np

from automate.config import Bands
from automate.geometry import perpendicular_basis
from automate.model import Motion, ReasonCode, Surface, Verdict


def _skew(v: np.ndarray) -> np.ndarray:
    return np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])


def _spread_points(pts: np.ndarray) -> np.ndarray:
    """Up to 3 well-spread, non-collinear points from a sample set."""
    if len(pts) <= 3:
        return pts
    p0 = pts[np.argmax(np.linalg.norm(pts - pts.mean(axis=0), axis=1))]
    p1 = pts[np.argmax(np.linalg.norm(pts - p0, axis=1))]
    d = p1 - p0
    nd = np.linalg.norm(d)
    if nd < 1e-12:
        return pts[:1]
    off = np.linalg.norm(np.cross(pts - p0, d / nd), axis=1)
    if off.max() < 1e-9:
        return np.array([p0, p1])
    return np.array([p0, p1, pts[np.argmax(off)]])


def _plane_rows(points: np.ndarray, n: np.ndarray) -> np.ndarray:
    return np.array([np.concatenate([np.cross(x, n), n]) for x in points])


def _axis_rows(c1: np.ndarray, c2: np.ndarray, a: np.ndarray) -> np.ndarray:
    e1, e2 = perpendicular_basis(a)
    return np.array([np.concatenate([np.cross(x, e), e]) for x in (c1, c2) for e in (e1, e2)])


def _point_rows(s: np.ndarray) -> np.ndarray:
    # point s fixed: v + w x s = 0  <=>  v - [s]x w = 0
    return np.hstack([-_skew(s), np.eye(3)])


def contact_rows(tgt: Surface, sel_samples: np.ndarray, L: float) -> np.ndarray:
    """Bilateral contact constraints of one contact (target surface, contact sample points), world frame,
    positions scaled by 1/L."""
    pts = np.atleast_2d(sel_samples) / L
    if tgt.stype == "plane":
        return _plane_rows(_spread_points(pts), tgt.direction)
    a = tgt.direction
    if tgt.stype == "cylinder":
        c = tgt.point / L
        t = (pts - c) @ a
        return _axis_rows(c + a * t.min(), c + a * t.max(), a)
    if tgt.stype == "cone":
        apex = tgt.point / L
        t = max(float(np.max((pts - apex) @ a)), 1e-3)
        return np.vstack([_point_rows(apex), _axis_rows(apex, apex + a * t, a)])
    if tgt.stype == "sphere":
        return _point_rows(tgt.point / L)
    return np.zeros((0, 6))


def free_twists(J: np.ndarray, sigma_tol: float = 1e-6) -> np.ndarray:
    if J.size == 0:
        return np.eye(6)
    _, s, Vt = np.linalg.svd(J, full_matrices=True)
    rank = int(np.sum(s > sigma_tol * max(1.0, s[0])))
    return Vt[rank:].T


def _orth(M: np.ndarray, tol: float) -> np.ndarray:
    if M.size == 0:
        return np.zeros((M.shape[0], 0))
    U, s, _ = np.linalg.svd(M, full_matrices=False)
    return U[:, s > tol * max(1.0, s[0] if len(s) else 0.0)]


def translation_basis(N: np.ndarray, tol: float = 1e-6) -> np.ndarray:
    """Orthonormal basis of the pure translations (w = 0) contained in the free-twist space N."""
    if N.shape[1] == 0:
        return np.zeros((3, 0))
    _, s, Vt = np.linalg.svd(N[:3], full_matrices=True)
    rank = int(np.sum(s > tol))
    C = Vt[rank:].T
    return _orth(N[3:] @ C, tol)


def classify_motion(N: np.ndarray, tol: float = 1e-6) -> Motion:
    k = N.shape[1]
    if k == 0:
        return Motion.FIXED
    T = translation_basis(N, tol)
    kt = T.shape[1]
    W = _orth(N[:3], tol)
    kr = W.shape[1]
    if k == 1:
        if kt == 1:
            return Motion.PRISMATIC
        w, v = N[:3, 0], N[3:, 0]
        return Motion.REVOLUTE if abs(w @ v) <= tol * max(1.0, np.linalg.norm(w) * np.linalg.norm(v)) * 1e3 else Motion.OTHER
    if k == 2 and kt == 1 and kr == 1:
        return Motion.CYLINDRICAL if abs(W[:, 0] @ T[:, 0]) >= 1 - 1e-6 else Motion.OTHER
    if k == 3 and kt == 2 and kr == 1:
        return Motion.PLANAR if np.all(np.abs(T.T @ W[:, 0]) <= 1e-6) else Motion.OTHER
    if k == 3 and kt == 0 and kr == 3:
        return Motion.SPHERICAL
    return Motion.OTHER


def verdict(min_gap: float, max_gap: float, two_sided: bool, bands: Bands) -> tuple[Verdict | None, ReasonCode | None, dict]:
    """Motion-first verdict (design 8.4)."""
    if max_gap > bands.g_max:
        return None, ReasonCode.GAP_OUT_OF_BAND, {}
    if min_gap < -bands.i_max:
        return None, ReasonCode.INTERFERENCE, {}
    if min_gap < -bands.eps_exact:
        return Verdict.INTERFERENCE_FIT, None, {"modelled_zero_gap": False}
    if two_sided:
        zero = max(abs(min_gap), abs(max_gap)) <= bands.eps_exact
        return Verdict.SLIDING_FIT, None, {"modelled_zero_gap": zero}
    return Verdict.EXACT_FIT, None, {"modelled_zero_gap": False}
