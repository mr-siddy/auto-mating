import json

import numpy as np
import pytest

from automate.evaluate import LATHE_TRUTH, score_scenario
from automate.geometry import transform_points
from automate.load import extract_instance, load_part
from automate.pipeline import run_match

pytestmark = pytest.mark.lathe
FLOOR = 13          # the pinion socket's floor face (design 11)


def test_lathe_chuck_key(lathe_path, lathe_instances, tmp_path, cfg):
    t = json.loads(LATHE_TRUTH.read_text())
    part = tmp_path / "key.step"
    extract_instance(lathe_path, t["extract_instance"], part)
    res = run_match(part, t["faces"], lathe_path, tmp_path / "out", cfg, render=False)
    s = score_scenario(t, res)
    assert s["pass"], s
    assert res.run["self_check"]["status"] == "pass"        # Key.1 sits in Pinion.1
    by_id = {i.instance_id: i for i in lathe_instances}
    P = np.vstack([f.verts for f in load_part(part, cfg).faces if len(f.verts)])
    for m in res.matches:
        gaps = [f.gap_mean for f in m.per_face.values()]
        assert all(0.15 <= g <= 0.25 for g in gaps)          # 0.2 mm clearance per side
        # one-sided: bottomed, withdraws ~3.4 mm until the flats overlap < overlap_min
        assert m.travel and m.travel[0].t_plus > 3.0 and m.travel[0].t_minus < 0.5
        # seated at true contact on the floor (T08 seated 0.1 mm into it, ~5 mm3)
        assert m.interference_volume is not None and m.interference_volume < 7.8 * 7.8 * cfg.lin_tol
        u = m.travel[0].direction
        pin = by_id[m.instances[0]]
        floor = transform_points(pin.world, pin.faces[FLOOR].verts) @ u
        gap = (transform_points(m.transform, P) @ u).min() - floor.mean()
        assert abs(gap) <= cfg.lin_tol, gap
    assert res.run["timings_s"]["total"] < 180
