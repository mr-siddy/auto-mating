# T09 — Scenario acceptance, lathe run, invariance, evaluation (Wave 4)

**Design sections:** 1 (Evaluation), 12, 13.
**Owns:** `automate/evaluate.py`, `tests/scenario/test_scenarios.py`, `tests/scenario/test_lathe.py`, `tests/scenario/test_invariance.py`. **May fix any module**, but every fix must come with a regression test in that module's unit test file and its own commit (`fix(<module>): …`).
**Required skill for failures:** superpowers:systematic-debugging — read `rejections.json` / `matches.json` measured values before changing code; never loosen a threshold in `config/default.yaml` to make a scenario pass without writing the reason in the commit message and in `WRITEUP.md` (T10).

The brief's evaluation is the acceptance bar:

| Brief criterion | Test |
|---|---|
| ≥ 3 mating scenarios handled correctly | `test_scenarios.py` (chuck4, vice ×2, keyed shaft, pulley) + `test_lathe.py` |
| Every instance found | expected `count` per instance (chuck4: 4 on one body; lathe: 3 pinions) |
| Exact vs sliding told apart | verdict per expected instance (+ `modelled_zero_gap` where stated) |
| No false positives | no match outside `expected`; `forbidden` never matched |
| Clean, reproducible | invariance under rigid motion (seeds); deterministic outputs |

Public API:

```python
def score_scenario(truth: dict, result: MatchResult) -> dict
#   {"scenario", "status", "n_matches", "tp", "expected_total", "precision", "recall", "verdict_ok",
#    "forbidden_hits", "unexpected", "runtime_s", "pass"}
def run_eval(fixtures_dir: Path, out_dir: Path, lathe: str | None = None, cfg: Config | None = None) -> dict
#   builds fixtures if fixtures_dir has none; runs every scenario + the lathe (if found);
#   writes out_dir/<scenario>/... (run_match outputs), out_dir/metrics.json, out_dir/metrics.md
```

---

### Task 9.1: Scoring and evaluation runner

**Files:** Create `automate/evaluate.py`, `tests/scenario/test_scenarios.py`.

- [ ] **Step 1: Write the failing test `tests/scenario/test_scenarios.py`**

```python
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
```

- [ ] **Step 2: Run to verify it fails**

Run: `$PY -m pytest -q tests/scenario/test_scenarios.py`
Expected: FAIL with `ModuleNotFoundError: No module named 'automate.evaluate'`.

- [ ] **Step 3: Write `automate/evaluate.py`**

```python
"""Evaluation against ground truth: per-scenario precision/recall, verdict/motion accuracy,
forbidden hits, runtime; metrics.json and metrics.md."""
from __future__ import annotations

import json
import os
from collections import Counter
from pathlib import Path

from automate.config import Config, load_config
from automate.fixtures import build_all, load_truth
from automate.load import extract_instance
from automate.pipeline import MatchResult, run_match

REPO = Path(__file__).resolve().parent.parent
LATHE_TRUTH = REPO / "fixtures" / "lathe_chuck_key" / "truth.json"


def score_scenario(truth: dict, result: MatchResult) -> dict:
    per_inst = Counter(i for m in result.matches for i in m.instances)
    expected = {e["instance"]: e for e in truth["expected"]}
    tp = sum(min(per_inst.get(i, 0), e["count"]) for i, e in expected.items())
    n_matches = len(result.matches)
    exp_total = sum(e["count"] for e in expected.values())
    verdict_ok = True
    for m in result.matches:
        for i in m.instances:
            e = expected.get(i)
            if e is None:
                continue
            if m.verdict.value != e["verdict"] or m.motion.value != e["motion"]:
                verdict_ok = False
            if "modelled_zero_gap" in e and bool(m.flags.get("modelled_zero_gap")) != e["modelled_zero_gap"]:
                verdict_ok = False
    unexpected = sorted({i for m in result.matches for i in m.instances} - set(expected))
    forbidden = sorted(set(unexpected) & set(truth.get("forbidden", [])))
    precision = tp / n_matches if n_matches else (1.0 if exp_total == 0 else 0.0)
    recall = tp / exp_total if exp_total else 1.0
    out = {
        "scenario": truth["scenario"], "status": result.status.value, "n_matches": n_matches, "tp": tp,
        "expected_total": exp_total, "precision": round(precision, 4), "recall": round(recall, 4),
        "verdict_ok": verdict_ok, "forbidden_hits": forbidden, "unexpected": unexpected,
        "runtime_s": result.run.get("timings_s", {}).get("total"),
        "self_check": result.run.get("self_check", {}).get("status"),
    }
    out["pass"] = precision == 1.0 and recall == 1.0 and verdict_ok and not forbidden
    return out


def _lathe_path(lathe: str | None) -> Path | None:
    t = json.loads(LATHE_TRUTH.read_text())
    p = Path(lathe or os.environ.get(t["assembly_path_env"], t["assembly_path_default"]))
    return p if p.exists() else None


def run_eval(fixtures_dir: Path, out_dir: Path, lathe: str | None = None, cfg: Config | None = None) -> dict:
    cfg = cfg or load_config()
    fixtures_dir, out_dir = Path(fixtures_dir), Path(out_dir)
    dirs = sorted(d for d in fixtures_dir.glob("*") if (d / "truth.json").exists())
    if not dirs:
        dirs = build_all(fixtures_dir)
    rows = []
    for d in dirs:
        t = load_truth(d)
        res = run_match(d / t["part"], t["faces"], d / t["assembly"], out_dir / t["scenario"], cfg, render=True)
        rows.append(score_scenario(t, res))
    lp = _lathe_path(lathe)
    if lp is not None:
        t = json.loads(LATHE_TRUTH.read_text())
        od = out_dir / t["scenario"]
        od.mkdir(parents=True, exist_ok=True)
        part = od / "key.step"
        extract_instance(lp, t["extract_instance"], part)
        res = run_match(part, t["faces"], lp, od, cfg, render=True)
        rows.append(score_scenario(t, res))
    summary = {"scenarios": len(rows), "passed": sum(r["pass"] for r in rows),
               "all_pass": all(r["pass"] for r in rows), "config_digest": cfg.digest()}
    metrics = {"summary": summary, "scenarios": rows}
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
    lines = ["| Scenario | Status | Matches | Precision | Recall | Verdict+motion | Forbidden hits | Self-check | Runtime (s) |",
             "|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        lines.append(f"| {r['scenario']} | {r['status']} | {r['n_matches']} | {r['precision']:.2f} | {r['recall']:.2f} | "
                     f"{'ok' if r['verdict_ok'] else 'WRONG'} | {', '.join(r['forbidden_hits']) or '—'} | "
                     f"{r['self_check']} | {r['runtime_s']} |")
    (out_dir / "metrics.md").write_text("\n".join(lines) + "\n")
    return metrics
```

- [ ] **Step 4: Run the scenario tests and fix until green**

Run: `$PY -m pytest -q tests/scenario/test_scenarios.py`
Expected: `5 passed`.

For each failure: read the score dict printed by the assertion, then that run's `rejections.json` / `matches.json` (rerun with `render=False` into `outputs/tmp/<name>`). Typical root causes and where to fix them:

| Symptom | Look at | Likely fix location |
|---|---|---|
| Expected counterpart missing, `INCOMPLETE_COVERAGE` | which node had no counterpart; moved node vs target offsets | `search.complete` tolerance / `_coincident` |
| Missing, `LOW_OVERLAP` | per-face overlap at the seat | `verify.overlap` frames, or `fit.travel_along` window |
| Missing, `INTERFERENCE` | depth, which probes are inside | `verify.InterferenceChecker` probes, or the seat stops short |
| Wrong verdict (EXACT vs SLIDING) | `travel` intervals in matches.json vs `2·δ` | `fit.travel_along` boundaries, `pipeline._evaluate` extent |
| Wrong motion | contact rows / free twists | `motion.contact_rows`, `classify_motion` |
| Forbidden instance matched | measured gaps vs `g_max` | fixture sizing vs bands (design amendment 9) before touching code |

- [ ] **Step 5: Commit**

```bash
git add automate/evaluate.py tests/scenario/test_scenarios.py
git commit -m "feat(evaluate): scenario scoring, eval runner, metrics tables; all brief scenarios pass

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task 9.2: The brief's own assembly (lathe chuck + key)

**Files:** Create `tests/scenario/test_lathe.py`.

- [ ] **Step 1: Write the test**

```python
import json
from pathlib import Path

import pytest

from automate.evaluate import LATHE_TRUTH, score_scenario
from automate.load import extract_instance
from automate.pipeline import run_match

pytestmark = pytest.mark.lathe


def test_lathe_chuck_key(lathe_path, tmp_path, cfg):
    t = json.loads(LATHE_TRUTH.read_text())
    part = tmp_path / "key.step"
    extract_instance(lathe_path, t["extract_instance"], part)
    res = run_match(part, t["faces"], lathe_path, tmp_path / "out", cfg, render=False)
    s = score_scenario(t, res)
    assert s["pass"], s
    assert res.run["self_check"]["status"] == "pass"        # Key.1 sits in Pinion.1
    for m in res.matches:
        gaps = [f.gap_mean for f in m.per_face.values()]
        assert all(0.15 <= g <= 0.25 for g in gaps)          # 0.2 mm clearance per side
        assert m.travel and m.travel[0].t_plus > 3.0 and m.travel[0].t_minus < 0.5
```

- [ ] **Step 2: Run it**

Run: `$PY -m pytest -q tests/scenario/test_lathe.py`
Expected: `1 passed`. Record the runtime from the output; if total runtime exceeds 5 minutes, profile with `run.json` `timings_s` and fix the dominant stage (usually interference checks: cache, bbox prefilter) before continuing.

- [ ] **Step 3: Bonus "or similar" scenarios on the lathe (report-only)**

Find selections with `$PY -m automate.cli inspect --part <extracted part>`:
1. Extract `TOS Svitavy 125.1/Assem1.1/Jaw 1 Internal.1`; select its planar guide faces that touch `Main Body.1` (use the in-situ contact list from a quick script: faces of Jaw 1 whose plane coincides, opposed, within 0.25 mm with a Main Body plane). Expect matches on `Main Body.1` (3 slots) with SLIDING_FIT.
2. Extract `Pinion M1.8 10T.1`; select its two journal half-cylinders r=4 (faces 252, 253). Expect 3 bores in `Main Body.1`.

Write `fixtures/lathe_jaw/truth.json` and `fixtures/lathe_pinion_journal/truth.json` with the face ids you chose and the results you observe, with `"report_only": true`. `run_eval` must skip truths with `report_only` from `all_pass` but still list them; add that one-line change (`summary["all_pass"] = all(r["pass"] for r in rows if not r.get("report_only"))`, and copy the flag into the row). Do not change matching code to make bonus cases pass; describe outcomes in the T10 write-up.

- [ ] **Step 4: Commit**

```bash
git add tests/scenario/test_lathe.py fixtures/lathe_jaw fixtures/lathe_pinion_journal automate/evaluate.py
git commit -m "test(lathe): brief's chuck-key case passes; bonus jaw/journal selections recorded

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task 9.3: Invariance

**Files:** Create `tests/scenario/test_invariance.py`.

- [ ] **Step 1: Write the test**

```python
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
```

- [ ] **Step 2: Run, fix if needed, commit**

Run: `$PY -m pytest -q tests/scenario/test_invariance.py`
Expected: `2 passed`.

```bash
git add tests/scenario/test_invariance.py
git commit -m "test(invariance): results unchanged under random rigid placement

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task 9.4: Full run

- [ ] **Step 1: Whole suite**

Run: `$PY -m pytest -q -m "not lathe"` then `$PY -m pytest -q -m lathe`
Expected: all pass. Report the counts.

- [ ] **Step 2: Evaluation outputs for the write-up**

```bash
rm -rf outputs/eval fixtures/generated
$PY -m automate.cli fixtures --out fixtures/generated --seed 0
$PY -m automate.cli eval --fixtures fixtures/generated --out outputs/eval
cat outputs/eval/metrics.md
```

Expected: every non-report-only row `ok`, precision/recall 1.00, no forbidden hits. Paste the table into your final report.
