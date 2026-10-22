"""Stage 6 maths: rotation from direction correspondences (weighted Kabsch), translation from
analytic constraint rows (least squares), free translation subspace (design 6)."""
from __future__ import annotations

import itertools
import math

import numpy as np

from automate.config import Bands
from automate.geometry import perpendicular_basis, rotation_about, unit
from automate.model import Surface


def kabsch(u: np.ndarray, v: np.ndarray, w: np.ndarray | None = None) -> np.ndarray:
    u, v = np.atleast_2d(u), np.atleast_2d(v)
    w = np.ones(len(u)) if w is None else np.asarray(w, float)
    H = (u * w[:, None]).T @ v
    U, _, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(Vt.T @ U.T)) or 1.0
    return Vt.T @ np.diag([1.0, 1.0, d]) @ U.T


def minimal_rotation(u: np.ndarray, v: np.ndarray) -> np.ndarray:
    u, v = unit(u), unit(v)
    c = float(np.clip(u @ v, -1.0, 1.0))
    axis = np.cross(u, v)
    if np.linalg.norm(axis) < 1e-12:
        if c > 0:
            return np.eye(3)
        return rotation_about(perpendicular_basis(u)[0], math.pi)
    return rotation_about(axis, math.acos(c))


def _direction_options(sel: Surface, tgt: Surface) -> list[tuple[np.ndarray, np.ndarray]]:
    if sel.stype == "plane" or sel.stype == "cone":
        return [(sel.direction, tgt.direction)]
    if sel.stype == "cylinder":
        return [(sel.direction, tgt.direction), (sel.direction, -tgt.direction)]
    return []


def rotation_candidates(pairs: list[tuple[Surface, Surface]], bands: Bands) -> list[tuple[np.ndarray, bool]]:
    """Distinct rotations aligning selected directions with target directions; bool = rotation fixed."""
    options = [_direction_options(s, t) for s, t in pairs]
    options = [o for o in options if o]
    if not options:
        return [(np.eye(3), False)]
    # axis-sign ambiguity is explored for the first 6 pairs only (2^6 combinations at most)
    limited = options[:6] + [o[:1] for o in options[6:]]
    out: list[tuple[np.ndarray, bool]] = []
    cos_ok = math.cos(2 * bands.ang_tol)
    for combo in itertools.product(*limited):
        U = np.array([c[0] for c in combo])
        V = np.array([c[1] for c in combo])
        rank = np.linalg.matrix_rank(U, tol=math.sin(bands.ang_tol))
        if rank >= 2:
            i, j = next((a, b) for a in range(len(U)) for b in range(a + 1, len(U))
                        if np.linalg.norm(np.cross(U[a], U[b])) > math.sin(bands.ang_tol))
            Ux = np.vstack([U, unit(np.cross(U[i], U[j]))])
            Vx = np.vstack([V, unit(np.cross(V[i], V[j]))])
            R, fixed = kabsch(Ux, Vx), True
        else:
            R, fixed = minimal_rotation(U[0], V[0]), False
        if np.all(np.einsum("ij,ij->i", U @ R.T, V) >= cos_ok):
            if not any(np.allclose(R, R2, atol=1e-6) for R2, _ in out):
                out.append((R, fixed))
    return out


def translation_rows(sel_rotated: Surface, tgt: Surface) -> tuple[np.ndarray, np.ndarray]:
    """Rows A, b such that A p = b places the rotated selected surface on the target surface."""
    s, t = sel_rotated, tgt
    if s.stype == "plane":
        n = t.direction
        return n[None, :], np.array([n @ (t.point - s.point)])
    if s.stype == "cylinder":
        e1, e2 = perpendicular_basis(t.direction)
        d = t.point - s.point
        return np.vstack([e1, e2]), np.array([e1 @ d, e2 @ d])
    if s.stype in ("cone", "sphere"):
        return np.eye(3), t.point - s.point
    raise ValueError(f"no translation rows for {s.stype}")


def solve_translation(A: np.ndarray, b: np.ndarray, prefer: np.ndarray, sigma_tol: float) -> tuple[np.ndarray, np.ndarray, float]:
    A = np.atleast_2d(A)
    U, s, Vt = np.linalg.svd(A, full_matrices=True)
    smax = s[0] if len(s) else 0.0
    rank = int(np.sum(s > sigma_tol * max(1.0, smax)))
    p0 = np.linalg.lstsq(A, b, rcond=None)[0] if rank else np.zeros(3)
    F = Vt[rank:].T                                    # (3, 3-rank) free translation directions
    p = p0 + F @ (F.T @ (np.asarray(prefer, float) - p0))
    res = float(np.max(np.abs(A @ p - b))) if len(b) else 0.0
    return p, F, res


def _rotated(s: Surface, R: np.ndarray) -> Surface:
    return Surface(s.stype, R @ s.point, None if s.direction is None else R @ s.direction, s.size, s.convexity)


def solve_pose(pairs: list[tuple[Surface, Surface]], bands: Bands, prefer: np.ndarray,
               rotation: np.ndarray | None = None) -> list[tuple[np.ndarray, np.ndarray, np.ndarray, float, bool]]:
    rots = [(rotation, True)] if rotation is not None else rotation_candidates(pairs, bands)
    out = []
    for R, fixed in rots:
        rows, rhs = [], []
        for s, t in pairs:
            A, b = translation_rows(_rotated(s, R), t)
            rows.append(A)
            rhs.append(b)
        p, F, res = solve_translation(np.vstack(rows), np.concatenate(rhs), prefer, bands.sigma_tol)
        out.append((R, p, F, res, fixed))
    return out
