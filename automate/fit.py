"""Stage 8 search part: seat the part and find the feasible travel interval along a free translation."""
from __future__ import annotations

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


def travel_along(min_overlap: Callable[[np.ndarray], float], interferes: Callable[[np.ndarray], bool],
                 T0: np.ndarray, u: np.ndarray, bands: Bands, cfg: Config,
                 sel_range: tuple[float, float], tgt_range: tuple[float, float]) -> Travel | ReasonCode:
    h = max(bands.L / 20.0, 1e-3)
    S = cfg.travel_max_L * bands.L
    lo = min(max(tgt_range[0] - sel_range[1] - h, -S), 0.0)
    hi = max(min(tgt_range[1] - sel_range[0] + h, S), 0.0)
    grid = np.unique(np.concatenate([-np.arange(0.0, -lo + h / 2, h), np.arange(0.0, hi + h / 2, h)]))
    m = np.array([min_overlap(shifted(T0, u, s)) for s in grid])
    contact = m >= bands.overlap_min - 1e-12
    if not contact.any():
        return ReasonCode.LOW_OVERLAP
    cache: dict[float, bool] = {}

    def bad(s: float) -> bool:
        key = round(float(s), 9)
        if key not in cache:
            cache[key] = bool(interferes(shifted(T0, u, s)))
        return cache[key]

    order = sorted(np.nonzero(contact)[0], key=lambda k: (-round(float(m[k]), 6), abs(grid[k])))
    seat_k = next((k for k in order[:15] if not bad(grid[k])), None)
    if seat_k is None:
        return ReasonCode.INTERFERENCE

    def feasible(s: float) -> bool:
        return min_overlap(shifted(T0, u, s)) >= bands.overlap_min - 1e-12 and not bad(s)

    def walk(direction: int) -> tuple[float, str]:
        k = seat_k
        while 0 <= k + direction < len(grid) and contact[k + direction] and not bad(grid[k + direction]):
            k += direction
        nk = k + direction
        if not 0 <= nk < len(grid):
            return float(grid[k]), "limit"
        stop = "overlap" if not contact[nk] else "interference"
        a, b = float(grid[k]), float(grid[nk])
        for _ in range(8):
            mid = (a + b) / 2
            if feasible(mid):
                a = mid
            else:
                b = mid
        return a, stop

    s_hi, hi_stop = walk(+1)
    s_lo, lo_stop = walk(-1)
    best = float(m[seat_k])
    seat = float(grid[seat_k])
    if lo_stop == "interference" and min_overlap(shifted(T0, u, s_lo)) >= best - 1e-6:
        seat = s_lo
    elif hi_stop == "interference" and min_overlap(shifted(T0, u, s_hi)) >= best - 1e-6:
        seat = s_hi
    return Travel(np.asarray(u, float), seat, s_lo, s_hi, lo_stop, hi_stop)
