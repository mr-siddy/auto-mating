# T08 — Fit, pipeline, de-duplication, self-check (Wave 3)

**Design sections:** 8.2–8.5, 9, 10, amendments (7), (8).
**Owns:** `automate/fit.py`, `automate/dedupe.py`, `automate/pipeline.py`, `tests/unit/test_fit.py`, `tests/unit/test_dedupe.py`, `tests/scenario/test_pipeline_smoke.py`.
**Uses (read-only):** everything from T00–T07.

Public API (fixed; T09 and the CLI call it):

```python
# automate/fit.py
@dataclass
class Travel:
    direction: np.ndarray
    seat: float          # displacement of the seated pose from the starting pose along `direction`
    s_lo: float          # feasible interval [s_lo, s_hi] (same coordinate as seat)
    s_hi: float
    lo_stop: str         # "interference" | "overlap" | "limit"
    hi_stop: str
def shifted(T: np.ndarray, u: np.ndarray, s: float) -> np.ndarray
def travel_along(min_overlap: Callable[[np.ndarray], float], interferes: Callable[[np.ndarray], bool],
                 T0: np.ndarray, u: np.ndarray, bands: Bands, cfg: Config,
                 sel_range: tuple[float, float], tgt_range: tuple[float, float]) -> Travel | ReasonCode

# automate/dedupe.py
def score(per_face: dict[int, FaceEvidence], bands: Bands) -> float
def match_key(m: Match) -> tuple
def dedupe(matches: list[Match]) -> tuple[list[Match], list[Rejection]]

# automate/pipeline.py
@dataclass
class MatchResult:
    status: RunStatus
    matches: list[Match]
    rejections: list[Rejection]
    run: dict
def run_match(part_path, face_ids: list[int], assembly_path, out_dir: Path, cfg: Config,
              render: bool = True) -> MatchResult
```

Travel algorithm (amendment 8): grid step `h = L/20` over the window where the selected faces can overlap the targets along `u` (always including 0), clamped to `±travel_max_L·L`. `m(s)` = min overlap over selected faces (cheap). Seat candidate = first non-interfering grid point in order of (max `m`, smallest `|s|`), at most 15 interference checks; none → `INTERFERENCE`; no contact anywhere → `LOW_OVERLAP`. Walk ±1 grid step while in contact and not interfering; refine each boundary by 8 bisection steps on `feasible(s)`. If a boundary stops on interference and still has the maximal overlap, the seat moves onto it (a key bottoms out). **Sliding iff `s_hi − s_lo ≥ 2·δ(extent of selected faces along u)`.**

---

### Task 8.1: Travel interval (pure, stubbed geometry)

- [ ] **Step 1: Write the failing test `tests/unit/test_fit.py`**

```python
import numpy as np
import pytest

from automate.config import load_config
from automate.fit import Travel, shifted, travel_along
from automate.model import ReasonCode

CFG = load_config()
Z = np.array([0, 0, 1.0])


def _interval_overlap(a0, a1, b0, b1):
    return max(0.0, min(a1, b1) - max(a0, b0))


def test_key_bottoms_out_one_sided():
    B = CFG.bands(L=17.0)
    # selected flats span z in [s, s+13]; socket walls span [0, 11]; below z=0 is the floor (interference)
    m = lambda T: _interval_overlap(T[2, 3], T[2, 3] + 13, 0, 11) / 13
    bad = lambda T: T[2, 3] < -1e-9
    T0 = np.eye(4)
    T0[2, 3] = -1.0                                      # starts 1 mm through the floor (centroid-aligned pose)
    tr = travel_along(m, bad, T0, Z, B, CFG, (-1.0, 12.0), (0.0, 11.0))
    assert isinstance(tr, Travel)
    assert tr.lo_stop == "interference" and tr.hi_stop == "overlap"
    assert T0[2, 3] + tr.seat == pytest.approx(0.0, abs=0.01)          # seated on the floor
    assert tr.s_hi - tr.s_lo == pytest.approx(4.5, abs=0.02)            # withdraw until 6.5/13 overlap
    assert tr.s_hi - tr.s_lo < 2 * B.delta(13.0)                        # one-sided -> exact


def test_slider_two_sided():
    B = CFG.bands(L=73.0)
    m = lambda T: _interval_overlap(T[0, 3], T[0, 3] + 40, -80, 80) / 40
    bad = lambda T: T[0, 3] < -65.0
    T0 = np.eye(4)
    T0[0, 3] = 0.0
    tr = travel_along(m, bad, T0, np.array([1.0, 0, 0]), B, CFG, (0.0, 40.0), (-80.0, 80.0))
    assert tr.s_lo == pytest.approx(-65.0, abs=0.05) and tr.s_hi == pytest.approx(60.0, abs=0.05)
    assert tr.s_hi - tr.s_lo >= 2 * B.delta(40.0)


def test_no_contact_and_all_interfering():
    B = CFG.bands(L=10.0)
    assert travel_along(lambda T: 0.0, lambda T: False, np.eye(4), Z, B, CFG, (0, 1), (5, 6)) == ReasonCode.LOW_OVERLAP
    assert travel_along(lambda T: 1.0, lambda T: True, np.eye(4), Z, B, CFG, (0, 1), (0, 1)) == ReasonCode.INTERFERENCE


def test_shifted():
    assert shifted(np.eye(4), Z, 2.5)[:3, 3] == pytest.approx([0, 0, 2.5])
```

- [ ] **Step 2: Run to verify it fails**

Run: `$PY -m pytest -q tests/unit/test_fit.py`
Expected: FAIL with `ModuleNotFoundError: No module named 'automate.fit'`.

- [ ] **Step 3: Write `automate/fit.py`**

```python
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
```

- [ ] **Step 4: Run tests**

Run: `$PY -m pytest -q tests/unit/test_fit.py`
Expected: `4 passed`.

- [ ] **Step 5: Commit**

```bash
git add automate/fit.py tests/unit/test_fit.py
git commit -m "feat(fit): seating and feasible travel interval along free translations

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task 8.2: De-duplication and score

- [ ] **Step 1: Write the failing test `tests/unit/test_dedupe.py`**

```python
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
```

- [ ] **Step 2: Run to verify it fails**

Run: `$PY -m pytest -q tests/unit/test_dedupe.py`
Expected: FAIL with `ModuleNotFoundError`.

- [ ] **Step 3: Write `automate/dedupe.py`**

```python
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
```

- [ ] **Step 4: Run tests**

Run: `$PY -m pytest -q tests/unit/test_dedupe.py`
Expected: `2 passed`.

- [ ] **Step 5: Commit**

```bash
git add automate/dedupe.py tests/unit/test_dedupe.py
git commit -m "feat(dedupe): collapse symmetric duplicates by instance and face set; ranking score

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task 8.3: Pipeline orchestration and self-check

- [ ] **Step 1: Write the failing smoke test `tests/scenario/test_pipeline_smoke.py`**

```python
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
```

- [ ] **Step 2: Run to verify it fails**

Run: `$PY -m pytest -q tests/scenario/test_pipeline_smoke.py`
Expected: FAIL with `ModuleNotFoundError: No module named 'automate.pipeline'`.

- [ ] **Step 3: Write `automate/pipeline.py`**

```python
"""Orchestration of stages 1–10 for one run: load, describe, search, verify, seat, classify,
de-duplicate, self-check, write outputs."""
from __future__ import annotations

import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from automate import occ
from automate.config import Bands, Config
from automate.dedupe import dedupe, score
from automate.descriptor import SelectionError, build_descriptor, choose_anchor
from automate.fit import shifted, travel_along
from automate.geometry import transform_lf
from automate.load import find_self_instances, load_assembly, load_part
from automate.model import (Descriptor, Hypothesis, Instance, Match, ReasonCode, Rejection, RunStatus,
                            TravelInterval)
from automate.motion import classify_motion, contact_rows, free_twists, translation_basis, verdict
from automate.report import render_all, write_results
from automate.search import TargetIndex, anchor_pairs, complete, generate
from automate.verify import InterferenceChecker, evaluate_contacts, overlap


@dataclass
class MatchResult:
    status: RunStatus
    matches: list[Match]
    rejections: list[Rejection]
    run: dict


class RejectionLog:
    def __init__(self, cap: int) -> None:
        self.cap = cap
        self.items: list[Rejection] = []
        self.counts: Counter[str] = Counter()
        self._per: Counter = Counter()

    def add(self, r: Rejection) -> None:
        self.counts[r.reason.value] += 1
        key = (tuple(r.instances), r.reason)
        if self._per[key] < self.cap:
            self.items.append(r)
            self._per[key] += 1


def _rej(reason: ReasonCode, h: Hypothesis, instances: dict[str, Instance], measured: dict | None = None,
         thresholds: dict | None = None) -> Rejection:
    tf: dict[str, list[int]] = {}
    for targets in h.corr.values():
        for iid, lid in targets:
            tf.setdefault(iid, []).extend(instances[iid].logical[lid].members)
    return Rejection(reason, h.instance_ids, {k: sorted(set(v)) for k, v in tf.items()},
                     {k: float(v) for k, v in (measured or {}).items()}, thresholds or {})


def _evaluate(h: Hypothesis, desc: Descriptor, index: TargetIndex, bands: Bands, cfg: Config,
              checker: InterferenceChecker, instances: dict[str, Instance]) -> Match | Rejection:
    n = len(desc.selected)
    targets = [[index.lf(iid, lid) for iid, lid in h.corr[k]] for k in range(n)]
    T = h.T
    sel_w = [transform_lf(s, T) for s in desc.selected]
    _, reason, measured = evaluate_contacts(sel_w, targets, bands)
    if reason in (ReasonCode.GAP_OUT_OF_BAND, ReasonCode.INTERFERENCE, ReasonCode.NORMALS_NOT_OPPOSED):
        return _rej(reason, h, instances, measured, bands.as_dict())
    J = np.vstack([contact_rows(t.surface, sw.samples, bands.L) for sw, ts in zip(sel_w, targets) for t in ts])
    N = free_twists(J, cfg.sigma_tol)
    motion = classify_motion(N)
    Tb = translation_basis(N)

    def min_ov(TT: np.ndarray) -> float:
        return min(overlap(transform_lf(s, TT), t) for s, t in zip(desc.selected, targets))

    def interferes(TT: np.ndarray) -> bool:
        return not checker.check(TT, h.instance_ids)[0]

    travels, two_sided = [], False
    tgt_v = np.vstack([t.verts for ts in targets for t in ts])
    for u in Tb.T:
        selv = np.vstack([transform_lf(s, T).verts for s in desc.selected]) @ u
        tv = tgt_v @ u
        tr = travel_along(min_ov, interferes, T, u, bands, cfg, (selv.min(), selv.max()), (tv.min(), tv.max()))
        if isinstance(tr, ReasonCode):
            return _rej(tr, h, instances)
        T = shifted(T, u, tr.seat)
        travels.append(TravelInterval(u, tr.seat - tr.s_lo, tr.s_hi - tr.seat))
        if tr.s_hi - tr.s_lo >= 2 * bands.delta(float(selv.max() - selv.min())):
            two_sided = True
    sel_w = [transform_lf(s, T) for s in desc.selected]
    ev, reason, measured = evaluate_contacts(sel_w, targets, bands)
    if reason is not None:
        return _rej(reason, h, instances, measured, bands.as_dict())
    gmin = min(e.gap_min for e in ev.values())
    gmax = max(e.gap_max for e in ev.values())
    v, r, flags = verdict(gmin, gmax, two_sided, bands)
    if r is not None:
        return _rej(r, h, instances, {"gap_min": gmin, "gap_max": gmax}, bands.as_dict())
    ok, vol, depth, unverified = checker.check(T, h.instance_ids)
    if not ok:
        return _rej(ReasonCode.INTERFERENCE, h, instances, {"depth": depth or 0.0, "volume": vol or 0.0},
                    {"i_max": bands.i_max})
    flags["unverified_interference"] = unverified
    tf: dict[str, list[int]] = {}
    corr_out: dict[int, list[tuple[str, int]]] = {}
    for k, tlist in h.corr.items():
        sel_fid = desc.node_face_ids[k][0]
        for iid, lid in tlist:
            members = instances[iid].logical[lid].members
            tf.setdefault(iid, []).extend(members)
            corr_out.setdefault(sel_fid, []).extend((iid, f) for f in members)
    per_face = {desc.node_face_ids[k][0]: e for k, e in ev.items()}
    return Match(
        instances=h.instance_ids, products=[instances[i].product for i in h.instance_ids],
        target_faces={k: sorted(set(v)) for k, v in tf.items()}, correspondence=corr_out, transform=T,
        verdict=v, motion=motion, flags=flags, travel=travels, per_face=per_face,
        interference_volume=vol, score=score(per_face, bands),
    )


def _self_check(desc: Descriptor, index: TargetIndex, self_ids: list[str], instances: dict[str, Instance],
                bands: Bands, matches: list[Match]) -> dict:
    rows = []
    for sid in self_ids:
        W = instances[sid].world
        h = complete(desc, W[:3, :3], W[:3, 3], True, {}, index, bands)
        if isinstance(h, Rejection):
            rows.append({"instance": sid, "status": "not_in_contact"})
            continue
        targets = [[index.lf(iid, lid) for iid, lid in h.corr[k]] for k in range(len(desc.selected))]
        _, reason, _ = evaluate_contacts([transform_lf(s, W) for s in desc.selected], targets, bands)
        if reason is not None:
            rows.append({"instance": sid, "status": "not_in_contact", "reason": reason.value})
            continue
        found = any(set(m.instances) == set(h.instance_ids) for m in matches)
        rows.append({"instance": sid, "contacts": h.instance_ids, "status": "pass" if found else "fail"})
    statuses = {r["status"] for r in rows}
    overall = "fail" if "fail" in statuses else ("pass" if "pass" in statuses else "not_applicable")
    return {"status": overall, "instances": rows}


def run_match(part_path, face_ids: list[int], assembly_path, out_dir: Path, cfg: Config,
              render: bool = True) -> MatchResult:
    out_dir = Path(out_dir)
    t0 = time.perf_counter()
    timings: dict[str, float] = {}
    run: dict = {"part": str(part_path), "assembly": str(assembly_path), "face_ids": list(face_ids),
                 "config_digest": cfg.digest(), "versions": occ.versions()}

    def tick(name: str, start: float) -> float:
        now = time.perf_counter()
        timings[name] = round(now - start, 3)
        return now

    def finish(status: RunStatus, matches: list[Match], rejlog: RejectionLog, selection: dict, extra: dict) -> MatchResult:
        run.update(extra)
        run["status"] = status.value
        run["timings_s"] = {**timings, "total": round(time.perf_counter() - t0, 3)}
        write_results(out_dir, run, selection, matches, rejlog.items, dict(rejlog.counts))
        return MatchResult(status, matches, rejlog.items, run)

    rejlog = RejectionLog(cfg.max_rejections_logged)
    try:
        part = load_part(part_path, cfg)
        t = tick("load_part", t0)
        instances = load_assembly(assembly_path, cfg)
        t = tick("load_assembly", t)
        desc = build_descriptor(part, list(face_ids), cfg)
    except SelectionError as e:
        status = RunStatus.UNSUPPORTED_SELECTION if "no supported faces" in str(e) else RunStatus.INPUT_ERROR
        return finish(status, [], rejlog, {"face_ids": list(face_ids)}, {"error": str(e)})
    except (occ.OccError, ValueError, KeyError, OSError) as e:
        return finish(RunStatus.INPUT_ERROR, [], rejlog, {"face_ids": list(face_ids)}, {"error": str(e)})

    by_id = {i.instance_id: i for i in instances}
    bands = cfg.bands(desc.L, part.model_tol)
    self_ids = find_self_instances(part, instances)
    index = TargetIndex(instances, set() if cfg.include_self_shape else set(self_ids))
    anchor = choose_anchor(desc, bands, lambda i, j: len(anchor_pairs(desc, index, i, j, bands)))
    t = tick("index", t)
    checker = InterferenceChecker(part, by_id, cfg, bands)
    raw: list[Match] = []
    n_hyp = 0
    log_lines: list[str] = []
    for h in generate(desc, index, anchor, bands, cfg, log=log_lines.append):
        if isinstance(h, Rejection):
            rejlog.add(h)
            continue
        n_hyp += 1
        r = _evaluate(h, desc, index, bands, cfg, checker, by_id)
        if isinstance(r, Rejection):
            rejlog.add(r)
        else:
            raw.append(r)
    t = tick("search_verify", t)
    matches, dups = dedupe(raw)
    for d in dups:
        rejlog.add(d)
    sc = _self_check(desc, index, self_ids, by_id, bands, matches) if self_ids else {"status": "not_applicable", "instances": []}
    t = tick("dedupe_selfcheck", t)
    selection = {"part": str(part_path), "face_ids": list(face_ids), "logical_faces": len(desc.nodes),
                 "node_face_ids": desc.node_face_ids, "skipped_face_ids": desc.skipped_face_ids,
                 "symmetries": len(desc.symmetries), "anchor": list(anchor), "L": desc.L,
                 "degenerate": desc.degenerate, "bands": bands.as_dict()}
    counts = {"instances": len(instances), "target_logical_faces": len(index.faces), "self_instances": self_ids,
              "hypotheses": n_hyp, "accepted": len(matches), "rejected": dict(rejlog.counts)}
    if desc.degenerate:
        status = RunStatus.DEGENERATE_SELECTION
    else:
        status = RunStatus.OK if matches else RunStatus.NO_MATCH
    result = finish(status, matches, rejlog, selection, {"counts": counts, "self_check": sc, "log": log_lines})
    if render:
        render_all(out_dir, part, list(face_ids), matches, by_id)
        tick("render", t)
    return result
```

- [ ] **Step 4: Run tests**

Run: `$PY -m pytest -q tests/scenario/test_pipeline_smoke.py`
Expected: `3 passed`. Runtime should be well under a minute.

Diagnose failures with the outputs, not guesses: open `rejections.json` to see which check rejected a true counterpart (reason + measured values + thresholds), and `matches.json` for gap/overlap statistics of a false positive. Fix the responsible module with a regression unit test in that module's test file.

- [ ] **Step 5: Commit**

```bash
git add automate/pipeline.py tests/scenario/test_pipeline_smoke.py
git commit -m "feat(pipeline): end-to-end match run with seating, verdict, dedupe, self-check, outputs

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

- [ ] **Step 6: CLI end-to-end check**

```bash
$PY -m automate.cli fixtures --out outputs/tmp/fx
$PY -m automate.cli match --part outputs/tmp/fx/chuck4/part.step \
    --faces "$($PY -c "import json;print(','.join(map(str,json.load(open('outputs/tmp/fx/chuck4/truth.json'))['faces'])))")" \
    --assembly outputs/tmp/fx/chuck4/assembly.step --out outputs/tmp/out/chuck4
```

Expected last line: `{"status": "OK", "matches": 4, "out": "outputs/tmp/out/chuck4"}` (`outputs/tmp/` is git-ignored).
