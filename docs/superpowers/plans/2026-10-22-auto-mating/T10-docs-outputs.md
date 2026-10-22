# T10 — Deliverables: README, WRITEUP, committed outputs (Wave 5)

**Brief deliverables (p. 4–5):** private GitHub repo with README + run instructions; short write-up (what properties/semantics were matched and why, what breaks, what you'd do with another week); output per test assembly (highlighted render or list of matched face IDs).
**Owns:** `README.md`, `WRITEUP.md`, `outputs/**` (except `outputs/tmp/`).
**Inputs:** `outputs/eval/` from T09 Task 9.4 (re-run it if missing), the design doc, `config/default.yaml`.

Every number in README/WRITEUP must come from `outputs/eval/metrics.json`, a `run.json`, or the design doc's verified facts. Do not state results that were not produced by a command in this repo.

---

### Task 10.1: Committed outputs

- [ ] **Step 1: Regenerate**

```bash
rm -rf outputs/eval fixtures/generated
$PY -m automate.cli fixtures --out fixtures/generated --seed 0
$PY -m automate.cli eval --fixtures fixtures/generated --out outputs/eval
ls outputs/eval/*/
```

Expected: one directory per scenario (chuck4, vice_clearance, vice_zero_gap, keyed_shaft, pulley_dshaft, lathe_chuck_key and the report-only lathe bonus cases) each with `matches.json`, `rejections.json`, `run.json`, `scene.glb`, `render_overview.png`, `render_match_*.png`.

- [ ] **Step 2: Look at every render** (Read tool on each PNG). Each must show the selected part's ghost seated in each highlighted counterpart. If a render is unreadable (camera, clipping), fix `report.write_png` with a regression test in `tests/unit/test_report.py` and regenerate.

- [ ] **Step 3: Commit outputs**

```bash
git add outputs/eval
git commit -m "chore(outputs): evaluation results, matched face IDs and renders per assembly

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task 10.2: README.md

- [ ] **Step 1: Write `README.md` with exactly these sections**

1. **What it does** — the brief's task sentence; inputs/outputs.
2. **Install** — `uv venv --python 3.12 .venv && uv pip install --python .venv/bin/python -e ".[dev]"`; note OCP comes from `cadquery-ocp-novtk==8.0.1.1.0` (pinned by build123d 0.13.0).
3. **Quick start on the brief's lathe** — the exact `extract` + `match` commands for the chuck key (`--faces 1,3,15,17`) and where results land.
4. **Commands** — `inspect`, `extract`, `match` (flags incl. `--faces-freecad`), `fixtures`, `eval`; run statuses.
5. **Face IDs** — 0-based `TopExp::MapShapes(FACE)` order; FreeCAD `FaceN` = ID `N−1`; preserved by `extract` (verified).
6. **Matching criterion** — the five conditions from design section 9, verbatim, plus the motion-first verdict table from design 8.4 with the default bands.
7. **Outputs** — files and the `matches.json` fields.
8. **Tests** — `pytest -m "not lathe"`, `pytest -m lathe`, `AUTOMATE_LATHE`.

- [ ] **Step 2: Verify every command in the README runs** (copy-paste each into the shell from a clean checkout path; fix README, not code, if a command line is wrong).

---

### Task 10.3: WRITEUP.md

- [ ] **Step 1: Write `WRITEUP.md` (≈ 2–4 pages) with these sections**

1. **Approach in one paragraph** — complement + pairwise relations + rigid pose + analytic verification + motion-first verdict; why (SOLIDWORKS mate references / SmartMates generalised from one entity pair to a group; geometric hashing + interpretation tree on B-rep primitives; kinematic pairs).
2. **What is matched and why** — table: property → why it is needed → which brief difficulty it answers (type & convexity; size band; pairwise angles/offsets; one rigid pose; overlap; signed gaps; normal opposition; interference against the target part; free motion + travel interval).
3. **Exact vs sliding** — the rule, the bands, and the lathe key example (0.2 mm clearance, ≈4.6 mm one-sided travel → EXACT) vs the vice (SLIDING); why gap alone is not enough.
4. **Results** — paste `outputs/eval/metrics.md`; one render per scenario (relative links to `outputs/eval/<scenario>/render_overview.png`); the lathe's three pinions with matched face IDs from `matches.json`.
5. **Findings about the supplied model** — from design section 11: key seated in Pinion.1, sheet-body motor, Ø20 bush on Ø24 shaft (why pulley-on-motor-shaft uses a generated assembly), pre-existing overlaps (why interference is checked against the target only), sketch-only leaves.
6. **What breaks** — design section 16 table, plus anything observed in T09 (e.g. any bonus case that failed and why, threshold sensitivities such as L-scaled bands on elongated selections).
7. **With another week** — freeform via analytic-anchor + ICP; thread recognition; higher pairs; PMI tolerances from AP242 to replace modelled-zero-gap inference; a FreeCAD macro for interactive selection; learned re-ranking for single-face selections.

- [ ] **Step 2: Commit**

```bash
git add README.md WRITEUP.md
git commit -m "docs: README with run instructions and matching criterion; write-up with results and limits

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task 10.4: Final verification (superpowers:verification-before-completion)

- [ ] **Step 1:** `$PY -m pytest -q` (all, including lathe). Paste the summary line.
- [ ] **Step 2:** `git status` clean; `git log --oneline | head -40` lists one commit group per task.
- [ ] **Step 3:** Report: tests passed/failed counts, metrics table, any deviations from the plan and why. Pushing to a private GitHub repo is the user's decision — do not push.
