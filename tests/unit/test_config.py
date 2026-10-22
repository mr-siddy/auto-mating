import math

import pytest

from automate.config import load_config


def test_default_config_loads_and_bands_scale_with_L():
    cfg = load_config()
    b = cfg.bands(L=17.0)
    assert b.eps_exact == pytest.approx(0.034)       # max(0.02, 0.002*17)
    assert b.g_max == pytest.approx(0.51)            # max(0.5, 0.03*17)
    assert b.i_max == pytest.approx(0.1)             # max(0.1, 0.005*17)
    assert b.ang_tol == pytest.approx(math.radians(0.5))
    assert b.lin_tol == pytest.approx(0.005)
    assert b.delta(13.0) == pytest.approx(3.25)      # max(2, 0.25*13)
    assert b.delta(1.0) == pytest.approx(2.0)


def test_model_tolerance_raises_linear_tolerance():
    assert load_config().bands(L=10.0, model_tol=0.01).lin_tol == pytest.approx(0.1)


def test_unknown_or_missing_keys_rejected(tmp_path):
    p = tmp_path / "bad.yaml"
    p.write_text("lin_tol: 0.1\n")
    with pytest.raises(ValueError, match="missing"):
        load_config(p)


def test_digest_is_stable():
    assert load_config().digest() == load_config().digest()
