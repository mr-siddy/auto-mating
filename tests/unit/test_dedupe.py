import numpy as np

from automate.config import load_config
from automate.dedupe import dedupe, match_key, score
from automate.model import FaceEvidence, Match, Motion, ReasonCode, Verdict

B = load_config().bands(L=17.0)


def _m(iid, faces, sc, spin=0.0):
    fe = FaceEvidence(0.9, 0.2, 0.01, 0.19, 0.21, 1.0)
    T = np.eye(4)
    T[0, 0] = np.cos(spin)
    return Match([iid], [iid], {iid: faces}, {}, T, Verdict.EXACT_FIT, Motion.PRISMATIC, {}, [], {0: fe}, 0.0, sc)


def test_symmetric_variants_collapse():
    kept, dups = dedupe([_m("P1", [3, 5, 7, 11], 0.9, 0.0), _m("P1", [11, 7, 5, 3], 0.95, 1.57), _m("P2", [3, 5, 7, 11], 0.8)])
    assert [k.instances for k in kept] == [["P1"], ["P2"]]
    assert kept[0].score == 0.95
    assert len(dups) == 1 and dups[0].reason == ReasonCode.DUPLICATE


def test_score_range_and_key():
    s = score({0: FaceEvidence(1.0, 0.0, 0.0, 0.0, 0.0, 1.0)}, B)
    assert s == 1.0
    assert match_key(_m("A", [2, 1], 0.5)) == match_key(_m("A", [1, 2], 0.6))
