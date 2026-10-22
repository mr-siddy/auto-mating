import json
from collections import Counter

import pytest

from automate.fixtures import build_scenario, load_truth
from automate.model import RunStatus, Verdict
from automate.pipeline import run_match


@pytest.fixture(scope="module")
def chuck4(tmp_path_factory):
    d = build_scenario("chuck4", tmp_path_factory.mktemp("fx"), seed=0)
    return d, load_truth(d)


def test_chuck4_end_to_end(chuck4, tmp_path, cfg):
    d, t = chuck4
    res = run_match(d / "part.step", t["faces"], d / "assembly.step", tmp_path / "out", cfg, render=True)
    assert res.status == RunStatus.OK
    per = Counter(i for m in res.matches for i in m.instances)
    assert per == Counter({"Body": 4})
    assert {m.verdict for m in res.matches} == {Verdict.EXACT_FIT}
    assert all(m.motion.value == "PRISMATIC" for m in res.matches)
    # seated on the socket floor at true contact, not i_max (0.1 mm) inside it: common volume below
    # lin_tol over the 7.8 x 7.8 tip (the boolean seat gave ~0.1 mm x 61 mm2)
    assert all(m.interference_volume < 7.8 * 7.8 * cfg.lin_tol for m in res.matches)
    for f in ("matches.json", "rejections.json", "run.json", "scene.glb", "render_overview.png"):
        assert (tmp_path / "out" / f).exists()
    run = json.loads((tmp_path / "out" / "run.json").read_text())
    assert run["counts"]["accepted"] == 4 and "timings_s" in run
    rej = json.loads((tmp_path / "out" / "rejections.json").read_text())
    assert sum(rej["counts"].values()) > 0                       # distractors were proposed and rejected
    assert all("Distractors" not in m.instances for m in res.matches)


def test_vice_is_sliding(tmp_path, cfg):
    d = build_scenario("vice_clearance", tmp_path / "fx", seed=0)
    t = load_truth(d)
    res = run_match(d / "part.step", t["faces"], d / "assembly.step", tmp_path / "out", cfg, render=False)
    assert [(m.instances, m.verdict) for m in res.matches] == [(["Body"], Verdict.SLIDING_FIT)]
    assert res.run["self_check"]["status"] == "pass"            # the jaw sits in the body in situ


def test_bad_face_ids_is_input_error(chuck4, tmp_path, cfg):
    d, _ = chuck4
    res = run_match(d / "part.step", [999], d / "assembly.step", tmp_path / "o", cfg, render=False)
    assert res.status == RunStatus.INPUT_ERROR and (tmp_path / "o" / "run.json").exists()


class _FakeChecker:
    """Penetration depth = z of the pose (the part sinks below z=0 into a floor); optional bogus empty
    boolean at one pose, as measured with OCCT on the lathe (flipped key: volume 0 between ~3850 mm3)."""

    def __init__(self, bogus_z=None, boom_z=None):
        self.bogus_z, self.boom_z, self.calls = bogus_z, boom_z, []

    def check(self, T, ids):
        from automate import occ

        z = float(T[2, 3])
        self.calls.append(z)
        if self.boom_z is not None and abs(z - self.boom_z) < 1e-9:
            raise occ.OccError("boolean common failed")
        if self.bogus_z is not None and abs(z - self.bogus_z) < 1e-9:
            return True, 0.0, 0.0, False
        depth = max(0.0, -z)
        return depth <= 0.1, 100.0 * depth, depth, False


def _pose(z):
    import numpy as np

    T = np.eye(4)
    T[2, 3] = z
    return T


def test_checker_survives_boolean_failures(cfg):
    # (the empty-boolean guard moved into verify.InterferenceChecker; see tests/unit/test_verify.py)
    from automate.pipeline import _Checker

    b = cfg.bands(L=17.0)
    ck = _Checker(_FakeChecker(boom_z=-7.0), b, cfg)
    assert ck.check(_pose(1.0), ["P"])[0]
    ok, _, _, _, failed = ck.check(_pose(-7.0), ["P"])
    assert not ok and failed and ck.failures                     # OCCT exception -> interfering, logged


def test_checker_prunes_near_deep_interference(cfg):
    from automate.pipeline import _Checker

    b = cfg.bands(L=17.0)
    fake = _FakeChecker()
    ck = _Checker(fake, b, cfg)
    assert not ck.check(_pose(-3.0), ["P"])[0]                   # depth 3
    n = len(fake.calls)
    assert not ck.check(_pose(-2.0), ["P"])[0]                   # 1 mm away: still >= 2 - margin deep
    assert len(fake.calls) == n and ck.pruned == 1
    assert ck.check(_pose(0.5), ["P"])[0]                         # far away: really checked
    assert len(fake.calls) > n
