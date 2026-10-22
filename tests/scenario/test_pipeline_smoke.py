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
