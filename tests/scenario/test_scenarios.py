import pytest

from automate.evaluate import score_scenario
from automate.fixtures import SCENARIOS, build_scenario, load_truth
from automate.pipeline import run_match


@pytest.fixture(scope="module")
def fx(tmp_path_factory):
    return tmp_path_factory.mktemp("scen")


@pytest.mark.parametrize("name", SCENARIOS)
def test_scenario(name, fx, tmp_path, cfg):
    d = build_scenario(name, fx, seed=0)
    t = load_truth(d)
    res = run_match(d / t["part"], t["faces"], d / t["assembly"], tmp_path / name, cfg, render=False)
    s = score_scenario(t, res)
    assert s["pass"], s
