"""Stage 8 search part: seat the part and find the feasible travel interval along a free translation."""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable

import numpy as np

from automate.config import Bands, Config
from automate.model import ReasonCode


@dataclass
class Travel:
    direction: np.ndarray
    seat: float
    s_lo: float
    s_hi: float
    lo_stop: str
    hi_stop: str


def shifted(T: np.ndarray, u: np.ndarray, s: float) -> np.ndarray:
    out = T.copy()
    out[:3, 3] = out[:3, 3] + np.asarray(u, float) * s
    return out


def travel_along(min_overlap: Callable[[np.ndarray], float],
                 penetration: Callable[[np.ndarray], float | bool],
                 T0: np.ndarray, u: np.ndarray, bands: Bands, cfg: Config,
                 sel_range: tuple[float, float], tgt_range: tuple[float, float],
                 allow: float = 0.0) -> Travel | ReasonCode:
    """Seat the part along the free translation u and find its feasible interval [s_lo, s_hi].

    penetration(T): the penetration depth of the moved part into its target(s) (True = interfering
    by an unknown amount, False = clear). A position is in contact if every selected face overlaps
    by >= overlap_min, and blocked if its penetration exceeds `allow` (true contact: the caller passes
    ~lin_tol, so seats and travel stops sit on the stopping face, not i_max inside it; acceptance
    still tolerates i_max separately).

    Seat: the grid position (step L/20) with the largest overlap that is not blocked; if none is,
    a depth-guided search: translating by d changes every probe depth by at most d, so from a
    position at depth d the nearest clear position is at least d away and s +- d never overshoots.
    A part that cannot be cleared to `allow` anywhere but whose least penetration is within i_max
    (a zero-play fit: an exact-length key in a closed pocket) is seated there with zero travel.
    """
    h = max(bands.L / 20.0, 1e-3)
    S = cfg.travel_max_L * bands.L
    lo = min(max(tgt_range[0] - sel_range[1] - h, -S), 0.0)
    hi = max(min(tgt_range[1] - sel_range[0] + h, S), 0.0)
    grid = np.unique(np.concatenate([-np.arange(0.0, -lo + h / 2, h), np.arange(0.0, hi + h / 2, h)]))
    m = np.array([min_overlap(shifted(T0, u, s)) for s in grid])
    contact = m >= bands.overlap_min - 1e-12
    if not contact.any():
        return ReasonCode.LOW_OVERLAP
    ov_cache: dict[float, float] = {round(float(s), 9): float(v) for s, v in zip(grid, m)}
    pen_cache: dict[float, float] = {}

    def ov(s: float) -> float:
        key = round(float(s), 9)
        if key not in ov_cache:
            ov_cache[key] = float(min_overlap(shifted(T0, u, s)))
        return ov_cache[key]

    def pen(s: float) -> float:
        key = round(float(s), 9)
        if key not in pen_cache:
            r = penetration(shifted(T0, u, s))
            pen_cache[key] = (math.inf if r else 0.0) if isinstance(r, (bool, np.bool_)) else float(r)
        return pen_cache[key]

    def in_contact(s: float) -> bool:
        return ov(s) >= bands.overlap_min - 1e-12

    def clear(s: float) -> bool:
        return pen(s) <= allow

    order = sorted(np.nonzero(contact)[0], key=lambda k: (-round(float(m[k]), 6), abs(grid[k])))
    seat = next((float(grid[k]) for k in order[:15] if clear(grid[k])), None)
    wedged = False
    if seat is None:
        best_s, best_d = None, math.inf
        for k in order[:3]:
            s = float(grid[k])
            d = pen(s)
            step = d
            for _ in range(12):                      # pattern search: step d first, halve on no progress
                if d < best_d:
                    best_s, best_d = s, d
                if d <= allow or not math.isfinite(d) or step < bands.lin_tol / 4:
                    break
                cands = [c for c in (s + step, s - step) if lo - h <= c <= hi + h and in_contact(c)]
                c = min(cands, key=pen) if cands else None
                if c is not None and pen(c) < d:
                    s, d = c, pen(c)
                    step = min(step, d)
                else:
                    step /= 2
            if best_d <= allow:
                break
        if best_s is not None and best_d <= allow:
            seat = best_s
        elif best_s is not None and best_d <= bands.i_max:
            seat, wedged = best_s, True
        else:
            return ReasonCode.INTERFERENCE
    if wedged:
        return Travel(np.asarray(u, float), seat, seat, seat, "interference", "interference")

    def walk(direction: int) -> tuple[float, str]:
        a = seat
        while True:
            b = a + direction * h
            if b < lo - 1e-9 or b > hi + 1e-9:
                return a, "limit"
            if not in_contact(b):
                stop = "overlap"
                break
            if not clear(b):
                stop = "interference"
                break
            a = b
        for _ in range(8):
            mid = (a + b) / 2
            if in_contact(mid) and clear(mid):
                a = mid
            else:
                b = mid
        return a, stop

    best = ov(seat)
    s_hi, hi_stop = walk(+1)
    s_lo, lo_stop = walk(-1)
    if lo_stop == "interference" and ov(s_lo) >= best - 1e-6:
        seat = s_lo
    elif hi_stop == "interference" and ov(s_hi) >= best - 1e-6:
        seat = s_hi
    return Travel(np.asarray(u, float), seat, s_lo, s_hi, lo_stop, hi_stop)
