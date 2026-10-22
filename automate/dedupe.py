"""Stage 9: de-duplication by (instances, contacted faces) and ranking score (design 9.2)."""
from __future__ import annotations

import numpy as np

from automate.config import Bands
from automate.model import FaceEvidence, Match, ReasonCode, Rejection


def score(per_face: dict[int, FaceEvidence], bands: Bands) -> float:
    ev = list(per_face.values())
    coverage = 1.0
    mean_overlap = float(np.mean([e.overlap for e in ev]))
    gap_term = 1.0 - min(1.0, float(np.mean([e.gap_std for e in ev])) / max(bands.g_max, 1e-12))
    opp = float(np.mean([e.normal_opposition for e in ev]))
    return round(0.4 * coverage + 0.3 * mean_overlap + 0.2 * gap_term + 0.1 * opp, 6)


def match_key(m: Match) -> tuple:
    return (frozenset(m.instances), frozenset((iid, f) for iid, fs in m.target_faces.items() for f in fs))


def dedupe(matches: list[Match]) -> tuple[list[Match], list[Rejection]]:
    best: dict[tuple, Match] = {}
    dups: list[Rejection] = []
    for m in matches:
        k = match_key(m)
        if k not in best:
            best[k] = m
            continue
        loser = m if m.score <= best[k].score else best[k]
        best[k] = best[k] if loser is m else m
        dups.append(Rejection(ReasonCode.DUPLICATE, list(loser.instances), dict(loser.target_faces),
                              {"score": loser.score}, {}))
    kept = sorted(best.values(), key=lambda m: (-m.score, m.instances))
    return kept, dups
