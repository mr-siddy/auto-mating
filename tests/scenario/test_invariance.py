from collections import Counter

import pytest

from automate.fixtures import build_scenario, load_truth
from automate.pipeline import run_match


def _signature(res):
    return Counter((tuple(m.instances), m.verdict.value, m.motion.value) for m in res.matches)


@pytest.mark.parametrize("name", ["chuck4", "keyed_shaft"])
def test_rigid_motion_invariance(name, tmp_path, cfg):
    sigs = []
    for seed in (0, 1, 2):
        d = build_scenario(name, tmp_path / f"s{seed}", seed=seed)
        t = load_truth(d)
        sigs.append(_signature(run_match(d / "part.step", t["faces"], d / "assembly.step",
                                         tmp_path / f"o{seed}", cfg, render=False)))
    assert sigs[0] == sigs[1] == sigs[2]
