# automate — find every place a part's faces mate in a STEP assembly

> Given a STEP assembly and a set of faces selected on one part in it, **find every place in the assembly where those faces fit or mate**, say which part each match is on, and classify each fit as **exact**, **sliding** or **interference**.

![The brief's lathe: the chuck key's four tip flats (green) are found in all three pinion sockets of the chuck (red, blue, orange)](outputs/eval/lathe_chuck_key/render_overview.png)

*The brief's own example on `WM290V_RedrawStart.stp`: the chuck key's four tip flats (faces 1, 3, 15, 17) are matched to the square sockets of all three chuck pinions and nothing else. Each is an `EXACT_FIT` with 0.20 mm clearance per side; the key can only be withdrawn (0 / 3.36 mm of free travel).*

**Highlights**

- **Generic:** no shape-specific logic. The selection is described as analytic surfaces (planes, cylinders, cones, spheres) plus pose-invariant pairwise relations, so keys, keyways, D-bores, slides and journals use the same code path.
- **Rigid-group matching:** faces are never matched one by one. Every pairwise angle and offset must agree, and one rigid pose must place all selected faces at once.
- **Every instance:** all matches are reported, not the first or best. Symmetric poses of the same socket collapse to one match.
- **Exact vs sliding from motion:** the free motion is computed from the contacts (kinematic pair), the part is seated, and its free travel decides the verdict. A seated key can only withdraw (exact); a vice jaw slides both ways (sliding).
- **Auditable:** every rejected hypothesis gets exactly one reason code with its measured values and thresholds, so "no false positives" can be checked.
- **Verified on the brief's assembly** and on generated assemblies with exact ground truth: precision and recall 1.00 on every required scenario. 130 tests.

## Contents

[Results](#results) · [How it works](#how-it-works) · [Install](#install) · [Quick start](#quick-start-on-the-briefs-lathe) · [Commands](#commands) · [Face IDs](#face-ids) · [Matching criterion](#matching-criterion) · [Outputs](#outputs) · [Tests](#tests) · [Repository layout](#repository-layout) · [Write-up](WRITEUP.md)

## Results

All results below are committed in [`outputs/eval/`](outputs/eval/) and regenerate with `automate eval` (see [Commands](#commands)). Scores are against ground truth: the generated assemblies carry their own truth files, and the lathe cases are labelled by hand in [`fixtures/`](fixtures/).

| Scenario (brief case) | Assembly | Selected faces | Matches | Precision | Recall | Verdict | Motion | Gap / side | Free travel (mm) | Runtime |
|---|---|---|---|---|---|---|---|---|---|---|
| **Chuck + key** | brief's lathe | key tip flats `1,3,15,17` | 3 pinions | 1.00 | 1.00 | EXACT_FIT | PRISMATIC | 0.20 mm | 0 / 3.36 | 56 s |
| Chuck + key, 4 sockets | generated | key tip flats | 4 sockets | 1.00 | 1.00 | EXACT_FIT | PRISMATIC | 0.20 mm | 0 / 4.50 | 1.0 s |
| **Bench vice**, clearance | generated | jaw underside + guide sides | 1 | 1.00 | 1.00 | SLIDING_FIT | PRISMATIC | 0.20 mm | 50.2 / 74.6 | 0.4 s |
| **Bench vice**, zero gap | generated | jaw underside + guide sides | 1 | 1.00 | 1.00 | SLIDING_FIT ¹ | PRISMATIC | 0 | 50.2 / 74.8 | 0.5 s |
| **Keyed shaft** | generated | key sides + bottom | shaft pocket, hub keyway | 1.00 | 1.00 | EXACT_FIT (pocket), SLIDING_FIT ¹ (hub) | PRISMATIC | 0 | 0 / 0 (pocket), 26.6 / 27.1 (hub) | 5.1 s |
| **Pulley on motor shaft** | generated | D-bore + flat | 1 | 1.00 | 1.00 | SLIDING_FIT ¹ | PRISMATIC | 0 | 2.85 / 14.65 | 0.4 s |
| *Bonus:* chuck jaws in body slots | brief's lathe | jaw guide faces | 3 slots | 1.00 | 1.00 | SLIDING_FIT ¹ | PRISMATIC | 0 | 16.6 / 17.0 | 195 s |
| *Bonus:* pinion journal r = 4 | brief's lathe | one journal cylinder | 21 | 0.14 ² | 1.00 | EXACT_FIT | CYLINDRICAL | 0.007–0.51 mm | 0 / 6.15 | 196 s |

¹ Flagged `modelled_zero_gap`: sliding because the part can travel, though the CAD model draws no clearance.
² A single cylinder is under-constrained: it legitimately fits the 3 intended bores and 18 other r ≈ 4 mm holes in the lathe. Adding faces to the selection constrains it.

No distractor was ever matched. The generated assemblies place a wrong-width socket, a same-size boss, a wider keyway, rails with a wider channel, a Ø26 shaft and a shaft without a flat next to every true counterpart, and each is rejected with a logged reason code. The pulley-on-motor-shaft case uses a generated assembly because the brief's motor is a surface model and its taper bush has a Ø20 bore on a Ø24 shaft; see [WRITEUP.md](WRITEUP.md#5-findings-about-the-supplied-model).

### Gallery

Each match is rendered seated (left) and exploded along its free direction (right). Colours: **green** = the selected faces, **blue ghost** = the selected part placed at the match, **one colour per match** = the matched target faces, grey = the target part (see-through).

**Chuck + key on the brief's lathe** — one of the three pinion matches, seated and withdrawn:

![Lathe chuck key, match 1](outputs/eval/lathe_chuck_key/render_match_1.png)

<table>
<tr>
<td width="50%"><b>Chuck with 4 key sockets</b> (generated): all four sockets found, distractor sockets and boss rejected<br><img src="outputs/eval/chuck4/render_overview.png" alt="Chuck with four sockets"></td>
<td width="50%"><b>Chuck jaws in the lathe's body slots</b> (bonus, brief's file): all three slots, sliding<br><img src="outputs/eval/lathe_jaw/render_overview.png" alt="Lathe chuck jaws"></td>
</tr>
<tr>
<td><b>Keyed shaft</b> (generated): exact in the shaft's closed pocket (red), sliding in the hub's through keyway (blue)<br><img src="outputs/eval/keyed_shaft/render_overview.png" alt="Keyed shaft"></td>
<td><b>Pinion journal</b> (bonus, brief's file): a single cylinder fits 21 holes of the same size<br><img src="outputs/eval/lathe_pinion_journal/render_overview.png" alt="Pinion journal"></td>
</tr>
</table>

**Bench vice** (generated, 0.2 mm clearance): the jaw slides along the body's ways — free travel 50 mm one way, 75 mm the other.

![Bench vice](outputs/eval/vice_clearance/render_match_1.png)

**Pulley on motor shaft** (generated): the D-bore pulley on a D-shaft with a shoulder; the flat stops rotation, so the only freedom is axial sliding.

![Pulley on D-shaft](outputs/eval/pulley_dshaft/render_match_1.png)

Each scenario folder in [`outputs/eval/`](outputs/eval/) also holds `matches.json` (matched face IDs per part), `rejections.json`, `run.json` and an interactive `scene.glb` (open it in any glTF viewer).

## How it works

```mermaid
flowchart LR
  A["Part STEP<br/>+ face IDs"] --> B["Featurise<br/>surface type, params,<br/>outward normals, convexity"]
  C["Assembly STEP"] --> B
  B --> D["Selection descriptor<br/>complement (flip normals)<br/>+ pairwise relations"]
  D --> E["Candidates<br/>target face pairs with<br/>equal relations"]
  E --> F["Pose<br/>Kabsch + least squares,<br/>complete all faces"]
  F --> G["Verify<br/>overlap, signed gaps,<br/>normals, interference"]
  G --> H["Motion<br/>contact Jacobian,<br/>seat + travel interval"]
  H --> I["Verdict<br/>EXACT / SLIDING /<br/>INTERFERENCE"]
  I --> J["Matches + reasons<br/>JSON, GLB, renders"]
```

1. **Complement.** The selected faces' normals are flipped and their convexity inverted, giving the shape a counterpart must have. Finding a mate becomes finding *equal* geometry, which is why a square socket matches the key's square tip but a boss of the same size never can.
2. **Relations.** Pairwise angles, signed offsets and axis distances of the complemented selection are pose-invariant, so a match can be anywhere in the assembly, in any orientation.
3. **Candidates and pose.** The most selective pair of selected faces that fixes rotation is looked up among target face pairs with equal relations. Each hit gives a rigid pose (Kabsch for rotation, least squares for translation), and the remaining faces are completed from that pose.
4. **Verification.** Contact overlap is computed analytically (polygon intersection for planes, axial interval × angular span for cylinders and cones), along with signed gaps and normal opposition. The whole part is then checked for solid interference against the target part.
5. **Motion and verdict.** The null space of the contact constraints gives the free motion (prismatic, revolute, cylindrical, …). The part is seated along its free translations and its feasible travel interval is measured. Travel of at least half its own guide length means sliding; otherwise the fit is exact (or interference, for a press fit).

The full reasoning, the matching criterion and the limits are in [WRITEUP.md](WRITEUP.md); the design is in [`docs/superpowers/specs/`](docs/superpowers/specs/2026-10-22-auto-mating-design.md).

## Install

Python 3.12 and [uv](https://docs.astral.sh/uv/):

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -e ".[dev]"
```

OpenCascade comes from `cadquery-ocp-novtk==8.0.1.1.0` (OCP bindings to OCCT 7.8), the version pinned by `build123d==0.13.0`. build123d is used only to generate the test assemblies.

The `-e` install provides the `automate` command. Without installing, run the same CLI from the repository root as a module:

```bash
.venv/bin/python -m automate.cli --help        # equivalent to: automate --help
```

The commands below are written as `automate ...`; use `.venv/bin/python -m automate.cli ...` instead if the package is not installed. Run them from the repository root.

## Quick start on the brief's lathe

The lathe model is not included in this repository. Download `WM290V_RedrawStart.stp` from the [WM290V lathe page on GrabCAD](https://grabcad.com/library/lathe-wm290-1). The brief supplies only the assembly, so first write the chuck key out as a part STEP, then match its four tip flats (face IDs `1,3,15,17`) against the assembly:

```bash
LATHE=/path/to/WM290V_RedrawStart.stp
mkdir -p outputs/chuck_key                               # extract does not create directories

automate extract --assembly "$LATHE" \
    --instance "TOS Svitavy 125.1/Assem1.1/Key.1" --out outputs/chuck_key/key.step

automate inspect --part outputs/chuck_key/key.step        # lists face IDs, types, sizes

automate match --part outputs/chuck_key/key.step --faces 1,3,15,17 \
    --assembly "$LATHE" --out outputs/chuck_key
```

The run takes about a minute and prints `{"status": "OK", "matches": 3, ...}`. Results land in `outputs/chuck_key/`: three `EXACT_FIT`, `PRISMATIC` matches on `Pinion M1.8 10T.1`, `.2` and `.3`, each on socket faces `3, 5, 7, 11`. The committed copy of this run is in [`outputs/eval/lathe_chuck_key/`](outputs/eval/lathe_chuck_key/).

## Commands

| Command | Purpose |
|---|---|
| `automate inspect --part P.step [--config C.yaml]` | One JSON line per face: `face_id`, FreeCAD name, type, size, convexity, area, centroid, logical face |
| `automate extract --assembly A.step --instance PATH --out P.step` | Write one assembly instance as a part STEP (face order preserved; the output directory must exist) |
| `automate match --part P.step (--faces 1,3,15,17 \| --faces-freecad Face2,Face4,Face16,Face18) --assembly A.step --out DIR [--config C.yaml] [--no-render]` | Find every fit of the selected faces and write the outputs below |
| `automate fixtures --out fixtures/generated [--seed 0]` | Generate the test assemblies (chuck with 4 key sockets, bench vice with clearance and with zero gap, keyed shaft, pulley on a D-shaft) with ground truth |
| `automate eval --fixtures fixtures/generated --out outputs/eval [--lathe A.step] [--config C.yaml]` | Run every scenario, score it against its truth, write `metrics.json` and `metrics.md` |

`eval` also runs the lathe cases when the lathe STEP is found (`--lathe`, else `$AUTOMATE_LATHE`). Regenerating everything takes about 8 minutes, mostly the three lathe runs:

```bash
automate fixtures --out fixtures/generated --seed 0
automate eval --fixtures fixtures/generated --out outputs/eval --lathe "$LATHE"
```

**Run status** (`run.json`, `matches.json`):

| Status | Meaning | `match` exit code |
|---|---|---|
| `OK` | At least one match | 0 |
| `NO_MATCH` | Search completed, nothing accepted | 0 |
| `DEGENERATE_SELECTION` | The selection cannot fix a pose (e.g. a single plane); matches are still listed, ranked | 0 |
| `UNSUPPORTED_SELECTION` | Only freeform or torus faces selected | 2 |
| `INPUT_ERROR` | Unreadable STEP or bad face IDs | 2 |

Tolerances live in [`config/default.yaml`](config/default.yaml); no threshold is hard-coded.

## Face IDs

A face ID is the 0-based index of the face in `TopExp::MapShapes(shape, TopAbs_FACE)` order on the part file's root shape. FreeCAD's `FaceN` is ID `N−1`, so `--faces-freecad Face2` is `--faces 1`. `extract` preserves this order: a STEP write and re-read keeps the face order (`tests/unit/test_occ.py::test_step_roundtrip_preserves_face_order`), and the extracted lathe key still has its tip flats at IDs 1, 3, 15, 17 (`tests/unit/test_load.py::test_lathe_key_tip_and_pinion_socket`). Matched target face IDs in the outputs use the same numbering on each target part.

## Matching criterion

A set of target faces is reported as a mate for the selection **if and only if**:

1. **Type:** each selected face has a counterpart of the same canonical type, with opposite convexity for curved faces.
2. **Size:** radii and half-angles agree within `[−i_max, +g_max]`.
3. **Group consistency:** every pairwise relation of the complemented selection equals the target's within tolerance.
4. **Rigid placement:** one rigid transform aligns all faces with residuals inside the band.
5. **Real contact:** normals oppose, every selected face has overlap ≥ `overlap_min`, and the selected part does not penetrate the target beyond `i_max`.

The verdict is then decided **motion first**. The part is seated along its free translations. The travel interval along each free translation `u` is the longest contiguous range of positions where every selected face keeps overlap ≥ `overlap_min` without interference.

```text
max_gap > g_max                                  → reject GAP_OUT_OF_BAND
min_gap < −i_max                                 → reject INTERFERENCE
min_gap < −ε_exact                               → INTERFERENCE_FIT  (press fit; depth reported)
travel interval ≥ 2·δ(u) on some free u          → SLIDING_FIT       (flag modelled_zero_gap if max|gap| ≤ ε_exact)
otherwise                                        → EXACT_FIT         (clearance reported, e.g. 0.2 mm for the key)
```

The bands scale with `L`, the bounding-box diagonal of the selected faces. Defaults come from `config/default.yaml`:

| Band | Formula | Default |
|---|---|---|
| `ε_exact` | `max(exact_gap_abs, exact_gap_rel·L)` | `max(0.02 mm, 0.2 % L)` |
| `g_max` (clearance) | `max(clearance_abs, clearance_rel·L)` | `max(0.5 mm, 3 % L)` |
| `i_max` (interference) | `max(interference_abs, interference_rel·L)` | `max(0.1 mm, 0.5 % L)` |
| `δ(u)` (sliding) | `max(slide_abs, slide_rel·extent of the selected faces along u)` | `max(2 mm, 25 %)`: sliding iff the part can travel at least half its own guide length, and at least 4 mm |
| `overlap_min` | | 0.5 |
| `lin_tol`, `ang_tol` | `lin_tol` = max(config, 10 × model tolerance) | 0.005 mm, 0.5° |

Rotation alone never changes the verdict; it is reported in `motion`. Every rejected hypothesis gets exactly one reason code, the first failing check in this order: `RELATION_MISMATCH`, `INCOMPLETE_COVERAGE`, `GAP_OUT_OF_BAND`, `NORMALS_NOT_OPPOSED`, `LOW_OVERLAP`, `INTERFERENCE`. Symmetric duplicates of an accepted match are logged as `DUPLICATE`.

## Outputs

Each `match` run writes to `--out`:

| File | Content |
|---|---|
| `matches.json` | `run` header, `selection` (face IDs, logical faces, symmetries, anchor, `L`, `bands`) and the ranked `matches` |
| `rejections.json` | counts per reason code, and up to 20 logged rejections per (instance, reason), each with its measurements and thresholds |
| `run.json` | status, input paths, config digest, package versions, counts and timings per stage, self-check |
| `scene.glb` | the target parts (translucent), matched faces (one colour per match), and the selected part posed at every match (translucent) with its selected faces in green |
| `render_overview.png` | all matches in one view, with nearby assembly parts as faint context |
| `render_match_N.png` | match N, seated (left) and exploded along its free direction (right) |

Fields of each entry in `matches.json["matches"]`:

| Field | Meaning |
|---|---|
| `rank`, `score` | for ranking only (coverage, overlap, gap spread, normal opposition); acceptance never depends on them |
| `instances`, `products` | the instance path(s) in the assembly and the product name(s) the match is on |
| `target_faces` | `{instance: [face IDs]}`: the matched counterpart faces, in that part's own numbering |
| `correspondence` | `{selected face ID: [[instance, target face ID], ...]}` |
| `transform` | 4×4 matrix placing the selected part (in its own frame) at the seated pose, world mm |
| `verdict` | `EXACT_FIT`, `SLIDING_FIT` or `INTERFERENCE_FIT` |
| `motion` | free motion class: `FIXED`, `PRISMATIC`, `REVOLUTE`, `CYLINDRICAL`, `PLANAR`, `SPHERICAL`, `OTHER` |
| `travel` | per free translation: `direction` (world unit vector), `t_minus`, `t_plus` (mm of free travel from the seated pose) |
| `per_face` | per selected face: `overlap`, signed `gap_mean`, `gap_std`, `gap_min`, `gap_max` (mm, + = clearance), `normal_opposition` |
| `flags` | `modelled_zero_gap` (sliding with no modelled clearance), `unverified_interference` (sheet-body target) |
| `interference_volume` | common volume with the target part(s) at the seated pose, mm³ (`null` when not checkable) |

## Tests

```bash
.venv/bin/python -m pytest -q -m "not lathe"     # unit + scenario tests on generated assemblies (~35 s)
AUTOMATE_LATHE=/path/to/WM290V_RedrawStart.stp \
  .venv/bin/python -m pytest -q -m lathe         # the brief's lathe (~2 min; skipped if the file is missing)
```

The suite has 130 tests: unit tests per module (geometry, descriptor, pose, motion, search, verification, fit, report) plus scenario tests that run the full pipeline on every generated assembly, an invariance test under random rigid placement, and the lathe acceptance test.

## Repository layout

```text
automate/
  occ.py          the only module importing OpenCascade (OCP)
  load.py         STEP/XCAF loading, extract, inspect
  features.py     surface recognition, outward normals, convexity, meshes, logical faces
  descriptor.py   complement, pairwise relations, symmetries, anchor choice
  search.py       candidate pairs, pose hypotheses, completion
  pose.py         Kabsch rotation, least-squares translation, free subspace
  verify.py       overlap, signed gaps, normal opposition, interference
  motion.py       contact Jacobian, kinematic-pair classes, verdict
  fit.py          seating and travel interval
  pipeline.py     end-to-end run, de-duplication, self-check
  report.py       JSON, GLB and PNG outputs
  fixtures.py     generated test assemblies with ground truth
  evaluate.py     scoring and metrics
config/default.yaml   every tolerance
fixtures/             ground truth for the lathe cases
outputs/eval/         committed results, matched face IDs and renders
tests/                unit and scenario tests
docs/superpowers/     design specification and implementation plan
WRITEUP.md            approach, matching criterion, results, limits, next steps
```
