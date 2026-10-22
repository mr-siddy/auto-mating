# Auto-mating Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking. This plan is organised in **waves**: every task inside a wave is independent and runs in its own git worktree in parallel.

**Goal:** A CLI (`automate match`) that, given a part STEP, selected face IDs and an assembly STEP, finds every place in the assembly where the selected faces fit or mate, classifies each as EXACT / SLIDING / INTERFERENCE fit, and writes JSON + highlighted renders.

**Architecture:** Deterministic geometric matcher. The selection is complemented (normals flipped), described by pose-invariant pairwise relations, matched against target face pairs, posed by Kabsch + least squares, verified analytically (overlap, gaps, normals) and against the target solid (interference), then classified by a motion-first verdict (two-sided travel = sliding). Only `automate/occ.py` imports OpenCascade; everything else is numpy/scipy/shapely and unit-testable.

**Tech Stack:** Python 3.12, cadquery-ocp-novtk 8.0.1.1 (OCP bindings to OCCT 7.8), build123d 0.13.0 (fixtures), numpy, scipy, shapely, trimesh, matplotlib, pyyaml, pytest.

**Design:** `docs/superpowers/specs/2026-10-22-auto-mating-design.md` (read sections 4–9 before any task).

---

## Waves and dependencies

```text
Wave 0 (controller, serial)      T00 foundation: pyproject, config, model, geometry, occ, cli, test helpers
                                     │
Wave 1 (5 agents in parallel)    T01 load+features   T02 descriptor   T03 pose+motion   T04 fixtures   T05 report
                                     │                   │                │
Wave 2 (2 agents in parallel)    T06 search (needs T01–T03)          T07 verify (needs T01)
                                     │                                   │
Wave 3 (1 agent)                 T08 fit + pipeline + dedupe + self-check (needs T03, T05–T07)
                                     │
Wave 4 (1 agent)                 T09 scenario tests + eval on fixtures and the lathe (needs everything; may fix any module)
                                     │
Wave 5 (1 agent)                 T10 outputs, README, WRITEUP
```

| Task | File | Creates (owned files — touch nothing else) |
|---|---|---|
| T00 | [T00-foundation.md](T00-foundation.md) | `pyproject.toml`, `config/default.yaml`, `automate/{__init__,config,model,geometry,occ,cli}.py`, `tests/conftest.py`, `tests/helpers.py`, `tests/unit/test_{config,geometry,occ,cli}.py`, `.gitignore` |
| T01 | [T01-load-features.md](T01-load-features.md) | `automate/features.py`, `automate/load.py`, `tests/unit/test_features.py`, `tests/unit/test_load.py` |
| T02 | [T02-descriptor.md](T02-descriptor.md) | `automate/descriptor.py`, `tests/unit/test_descriptor.py` |
| T03 | [T03-pose-motion.md](T03-pose-motion.md) | `automate/pose.py`, `automate/motion.py`, `tests/unit/test_pose.py`, `tests/unit/test_motion.py` |
| T04 | [T04-fixtures.md](T04-fixtures.md) | `automate/fixtures.py`, `fixtures/lathe_chuck_key/truth.json`, `tests/unit/test_fixtures.py` |
| T05 | [T05-report.md](T05-report.md) | `automate/report.py`, `tests/unit/test_report.py` |
| T06 | [T06-search.md](T06-search.md) | `automate/search.py`, `tests/unit/test_search.py` |
| T07 | [T07-verify.md](T07-verify.md) | `automate/verify.py`, `tests/unit/test_verify.py` |
| T08 | [T08-pipeline.md](T08-pipeline.md) | `automate/fit.py`, `automate/dedupe.py`, `automate/pipeline.py`, `tests/unit/test_fit.py`, `tests/unit/test_dedupe.py`, `tests/scenario/test_pipeline_smoke.py` |
| T09 | [T09-scenarios-eval.md](T09-scenarios-eval.md) | `automate/evaluate.py`, `tests/scenario/test_scenarios.py`, `tests/scenario/test_lathe.py`, `tests/scenario/test_invariance.py` (+ fixes anywhere, each with a regression test) |
| T10 | [T10-docs-outputs.md](T10-docs-outputs.md) | `README.md`, `WRITEUP.md`, `outputs/**` |

## Known scope differences from the design

- Design 13 lists invariance under shuffled face order and unit changes. The plan tests rigid-motion invariance (T09.3) only: face order is defined by `MapShapes` and preserved by `extract` (verified in T00/T01), and OCCT normalises units to mm on read. Both are stated in the write-up rather than tested.
- Gauss–Newton pose refinement is dropped (design amendment 3).

## Shared conventions (every task)

- **Repo root:** `/Users/sidgraph/cad_design/automate`. Agents in a worktree use their worktree root instead; all paths below are relative to the root.
- **Python:** always the shared venv by absolute path, run from the worktree root so `import automate` resolves to *your* checkout (pytest adds `.` via `pythonpath`; the package is deliberately **not** pip-installed):

  ```bash
  PY=/Users/sidgraph/cad_design/automate/.venv/bin/python
  $PY -m pytest -q tests/unit/test_<module>.py
  $PY -m automate.cli --help
  ```

- **Lathe STEP:** `AUTOMATE_LATHE` env var, default `/Users/sidgraph/cad_design/lathe-wm290-1.snapshot.7/WM290V_RedrawStart.stp`. Tests needing it are marked `@pytest.mark.lathe` and are skipped when the file is missing. Loading it takes tens of seconds; use the session fixture `lathe_instances` from `tests/conftest.py`.
- **Only `automate/occ.py` imports `OCP`.** `fixtures.py` may import `build123d` (it builds geometry) but reads faces back only through `occ`.
- **No thresholds in code.** Every tolerance comes from `Config` / `Bands` (`automate/config.py`).
- **No shape special-casing.** Never write logic like "if hole" or "if keyway".
- **Units:** millimetres; angles in config are degrees, in `Bands` radians.
- **Frames:** `Instance.world` maps part frame → world (`x_w = R x_p + t`). A hypothesis pose `(R, p)` maps the *selected part's* frame → world.
- **TDD:** write the test, see it fail, implement, see it pass, commit. Do not weaken a test to make it pass; if a test in this plan is wrong, fix it and say why in the commit message.
- **Commits:** only your owned files; message `feat(<module>): …` / `test(<module>): …`, ending with

  ```text
  Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
  ```

## Controller protocol (how the waves are executed)

1. Controller executes T00 directly on `main`, runs `$PY -m pytest -q`, commits.
2. For each wave, controller dispatches one subagent per task **in a single message** (parallel), each with `isolation: "worktree"` and the prompt template below.
3. When all agents of a wave report, controller merges each worktree branch into `main` (`git merge --no-ff <branch>`), runs the full suite (`$PY -m pytest -q -m "not lathe"` then `$PY -m pytest -q -m lathe`), fixes integration breaks with a regression test, and only then starts the next wave.
4. A failing acceptance test blocks the next wave.

### Subagent prompt template

```text
You are implementing task <TID> of the auto-mating plan.
Repo (your worktree root): <path>. Read, in order:
  1. docs/superpowers/plans/2026-10-22-auto-mating/README.md (conventions)
  2. docs/superpowers/plans/2026-10-22-auto-mating/<TID>-*.md (your task)
  3. docs/superpowers/specs/2026-10-22-auto-mating-design.md sections named in your task
  4. automate/model.py, automate/config.py, automate/geometry.py (shared contracts; do not edit)
Follow the task's steps exactly (TDD, commit per step group). Touch only the files your task owns.
Use PY=/Users/sidgraph/cad_design/automate/.venv/bin/python and run tests from your worktree root.
If a contract in model.py/config.py/geometry.py/occ.py is insufficient, do NOT edit it: work around it
inside your module and report the gap.
Report at the end: files created, test command + full pass/fail summary, commits (hashes), any
deviations from the plan and why, any contract gaps.
```
