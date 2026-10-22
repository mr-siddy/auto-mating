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
# the brief's case first, then the report-only "or similar" selections on the same file
LATHE_TRUTHS = [LATHE_TRUTH, REPO / "fixtures" / "lathe_jaw" / "truth.json",
                REPO / "fixtures" / "lathe_pinion_journal" / "truth.json"]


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
        "report_only": bool(truth.get("report_only", False)),
    }
    out["pass"] = precision == 1.0 and recall == 1.0 and verdict_ok and not forbidden
    return out


def _lathe_path(lathe: str | None, truth_path: Path = LATHE_TRUTH) -> Path | None:
    t = json.loads(truth_path.read_text())
    p = Path(lathe or os.environ.get(t["assembly_path_env"], t["assembly_path_default"]))
    return p if p.exists() else None


def run_lathe_case(truth_path: Path, lathe: Path, out_dir: Path, cfg: Config, render: bool = True) -> tuple[dict, MatchResult]:
    t = json.loads(Path(truth_path).read_text())
    od = Path(out_dir) / t["scenario"]
    od.mkdir(parents=True, exist_ok=True)
    part = od / "part.step"
    extract_instance(lathe, t["extract_instance"], part)
    res = run_match(part, t["faces"], lathe, od, cfg, render=render)
    return score_scenario(t, res), res


def metrics_table(rows: list[dict]) -> str:
    lines = ["| Scenario | Status | Matches | Precision | Recall | Verdict+motion | Forbidden hits | Self-check | Runtime (s) |",
             "|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        name = r["scenario"] + (" (report only)" if r.get("report_only") else "")
        lines.append(f"| {name} | {r['status']} | {r['n_matches']} | {r['precision']:.2f} | {r['recall']:.2f} | "
                     f"{'ok' if r['verdict_ok'] else 'WRONG'} | {', '.join(r['forbidden_hits']) or '—'} | "
                     f"{r['self_check']} | {r['runtime_s']} |")
    return "\n".join(lines) + "\n"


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
    for tp in LATHE_TRUTHS:
        lp = _lathe_path(lathe, tp) if tp.exists() else None
        if lp is not None:
            rows.append(run_lathe_case(tp, lp, out_dir, cfg, render=True)[0])
    summary = {"scenarios": len(rows), "passed": sum(r["pass"] for r in rows),
               "all_pass": all(r["pass"] for r in rows if not r.get("report_only")),
               "config_digest": cfg.digest()}
    metrics = {"summary": summary, "scenarios": rows}
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
    (out_dir / "metrics.md").write_text(metrics_table(rows))
    return metrics
