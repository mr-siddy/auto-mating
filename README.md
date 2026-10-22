# automate: auto-mating in a STEP assembly

## What it does

> Given a STEP assembly and a set of faces selected on one part in it, find every place in the assembly where those faces fit or mate, and highlight all of them.

**Inputs:** a STEP file of a single part, the IDs of the faces selected on it, and the STEP file of the assembly the part belongs to.

**Outputs:** every face group in the assembly that the selection fits against, the part (instance) each match is on, all matching instances (not only the best one), and a fit verdict per match: `EXACT_FIT`, `SLIDING_FIT` or `INTERFERENCE_FIT`, with the free motion (`PRISMATIC`, `CYLINDRICAL`, ...) and the free travel. Results are written as JSON (with the matched face IDs per part), a GLB scene and PNG renders.

The method in one line: complement the selection (flip its normals), describe it by pose-invariant pairwise relations, find target face groups with equal relations, solve one rigid pose, verify contact analytically and against the target solid, then classify by the free motion. See [WRITEUP.md](WRITEUP.md) for the reasoning and results.

## Install

Python 3.12 and [uv](https://docs.astral.sh/uv/):

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -e ".[dev]"
```

OpenCascade comes from `cadquery-ocp-novtk==8.0.1.1.0` (OCP bindings to OCCT 7.8), the version pinned by `build123d==0.13.0`, which is used only to generate the test assemblies.

The `-e` install provides an `automate` command. Without installing the package, run the same CLI from the repository root as a module:

```bash
.venv/bin/python -m automate.cli --help        # equivalent to: automate --help
```

All commands below are written as `automate ...`; replace that with `.venv/bin/python -m automate.cli ...` if the package is not installed. Run them from the repository root.

## Quick start on the brief's lathe

The brief supplies only the assembly (`WM290V_RedrawStart.stp`), so first write the chuck key out as a part STEP, then match its four tip flats (face IDs `1,3,15,17`) against the assembly:

```bash
LATHE=/path/to/WM290V_RedrawStart.stp
mkdir -p outputs/chuck_key                               # extract does not create directories

automate extract --assembly "$LATHE" \
    --instance "TOS Svitavy 125.1/Assem1.1/Key.1" --out outputs/chuck_key/key.step

automate inspect --part outputs/chuck_key/key.step        # lists face IDs, types, sizes

automate match --part outputs/chuck_key/key.step --faces 1,3,15,17 \
    --assembly "$LATHE" --out outputs/chuck_key
```

The run takes about a minute (56 s in the committed evaluation) and prints `{"status": "OK", "matches": 3, ...}`. Results land in `outputs/chuck_key/`: three `EXACT_FIT`, `PRISMATIC` matches on `Pinion M1.8 10T.1`, `.2` and `.3`, each on socket faces `3, 5, 7, 11`. The committed copy of this run is in [`outputs/eval/lathe_chuck_key/`](outputs/eval/lathe_chuck_key/).

## Commands

| Command | Purpose |
|---|---|
| `automate inspect --part P.step [--config C.yaml]` | One JSON line per face: `face_id`, FreeCAD name, type, size, convexity, area, centroid, logical face |
| `automate extract --assembly A.step --instance PATH --out P.step` | Write one assembly instance as a part STEP (face order preserved; the output directory must exist) |
| `automate match --part P.step (--faces 1,3,15,17 \| --faces-freecad Face2,Face4,Face16,Face18) --assembly A.step --out DIR [--config C.yaml] [--no-render]` | Find every fit of the selected faces; write the outputs below |
| `automate fixtures --out fixtures/generated [--seed 0]` | Generate the test assemblies (chuck with 4 key sockets, bench vice with clearance and with zero gap, keyed shaft, pulley on a D-shaft) with ground truth |
| `automate eval --fixtures fixtures/generated --out outputs/eval [--lathe A.step] [--config C.yaml]` | Run every scenario, score it against its truth, write `metrics.json` and `metrics.md` |

`eval` also runs the lathe cases when the lathe STEP is found (`--lathe`, else `$AUTOMATE_LATHE`, else the default path in `fixtures/lathe_chuck_key/truth.json`). Regenerating everything takes about 8 minutes, mostly the three lathe runs:

```bash
automate fixtures --out fixtures/generated --seed 0
automate eval --fixtures fixtures/generated --out outputs/eval
```

**Run status** (`run.json`, `matches.json`): `OK` (at least one match), `NO_MATCH`, `DEGENERATE_SELECTION` (the selection cannot fix a pose, e.g. a single plane: matches are still listed, ranked), `UNSUPPORTED_SELECTION` (only freeform or torus faces selected), `INPUT_ERROR`. `match` exits with 0 for the first three and 2 otherwise.

Tolerances live in [`config/default.yaml`](config/default.yaml); no threshold is hard-coded.

## Face IDs

A face ID is the 0-based index of the face in `TopExp::MapShapes(shape, TopAbs_FACE)` order on the part file's root shape. FreeCAD's `FaceN` is ID `N−1` (so `--faces-freecad Face2` is `--faces 1`). `extract` preserves this order: a STEP write and re-read keeps the face order (`tests/unit/test_occ.py::test_step_roundtrip_preserves_face_order`), and the lathe key extracted with OCCT still has its tip flats at IDs 1, 3, 15, 17 (`tests/unit/test_load.py::test_lathe_key_tip_and_pinion_socket`). Matched target face IDs in the outputs use the same numbering on each target part.

## Matching criterion

A set of target faces is reported as a mate for the selection **if and only if**:

1. **Type:** each selected face has a counterpart of the same canonical type, opposite convexity for curved faces.
2. **Size:** radii and half-angles agree within `[−i_max, +g_max]`.
3. **Group consistency:** every pairwise relation of the complemented selection equals the target's within tolerance.
4. **Rigid placement:** one rigid transform aligns all faces with residuals inside the band.
5. **Real contact:** normals oppose, every required face has overlap ≥ `overlap_min`, and the selected part does not penetrate the target beyond `i_max`.

The verdict is then decided **motion first**. The part is seated along its free translations, and the travel interval along each free translation `u` is the longest contiguous range of positions where every selected face keeps overlap ≥ `overlap_min` without interference:

```text
max_gap > g_max                                  → reject GAP_OUT_OF_BAND
min_gap < −i_max                                 → reject INTERFERENCE
min_gap < −ε_exact                               → INTERFERENCE_FIT  (press fit; depth reported)
travel interval ≥ 2·δ(u) on some free u          → SLIDING_FIT       (flag modelled_zero_gap if max|gap| ≤ ε_exact)
otherwise                                        → EXACT_FIT         (clearance reported, e.g. 0.2 mm for the key)
```

Bands, scaled by `L` (the bounding-box diagonal of the selected faces), with the defaults from `config/default.yaml`:

| Band | Formula | Default |
|---|---|---|
| `ε_exact` | `max(exact_gap_abs, exact_gap_rel·L)` | `max(0.02 mm, 0.2 % L)` |
| `g_max` (clearance) | `max(clearance_abs, clearance_rel·L)` | `max(0.5 mm, 3 % L)` |
| `i_max` (interference) | `max(interference_abs, interference_rel·L)` | `max(0.1 mm, 0.5 % L)` |
| `δ(u)` (sliding) | `max(slide_abs, slide_rel·extent of the selected faces along u)` | `max(2 mm, 25 %)`: sliding iff the part can travel at least half its own guide length (and at least 4 mm) |
| `overlap_min` | | 0.5 |
| `lin_tol`, `ang_tol` | `lin_tol` = max(config, 10 × model tolerance) | 0.005 mm, 0.5° |

Rotation alone never changes the verdict; it is reported in `motion`. Every rejected hypothesis gets exactly one reason code, the first failing check in this order: `RELATION_MISMATCH`, `INCOMPLETE_COVERAGE`, `GAP_OUT_OF_BAND`, `NORMALS_NOT_OPPOSED`, `LOW_OVERLAP`, `INTERFERENCE`; symmetric duplicates of an accepted match are logged as `DUPLICATE`.

## Outputs

Each `match` run writes to `--out`:

| File | Content |
|---|---|
| `matches.json` | `run` header, `selection` (face IDs, logical faces, symmetries, anchor, `L`, `bands`) and the ranked `matches` |
| `rejections.json` | counts per reason code and up to 20 logged rejections per (instance, reason), each with its measurements and thresholds |
| `run.json` | status, input paths, config digest, package versions, counts and timings per stage, self-check |
| `scene.glb` | the target parts (translucent), matched faces (one colour per match), the selected part posed at every match (translucent) with its selected faces in green |
| `render_overview.png` | all matches in one view, with nearby assembly parts as faint context |
| `render_match_N.png` | match N: seated (left) and exploded along its free direction (right) |

Fields of each entry in `matches.json["matches"]`:

| Field | Meaning |
|---|---|
| `rank`, `score` | ranking only (coverage, overlap, gap spread, normal opposition); acceptance never depends on it |
| `instances`, `products` | instance path(s) in the assembly and product name(s) the match is on |
| `target_faces` | `{instance: [face IDs]}`: the matched counterpart faces, in that part's own numbering |
| `correspondence` | `{selected face ID: [[instance, target face ID], ...]}` |
| `transform` | 4×4 matrix placing the selected part (its own frame) at the seated pose, world mm |
| `verdict` | `EXACT_FIT`, `SLIDING_FIT` or `INTERFERENCE_FIT` |
| `motion` | free motion class: `FIXED`, `PRISMATIC`, `REVOLUTE`, `CYLINDRICAL`, `PLANAR`, `SPHERICAL`, `OTHER` |
| `travel` | per free translation: `direction` (world unit vector), `t_minus`, `t_plus` (mm of free travel from the seated pose) |
| `per_face` | per selected face: `overlap`, signed `gap_mean`, `gap_std`, `gap_min`, `gap_max` (mm, + = clearance), `normal_opposition` |
| `flags` | `modelled_zero_gap` (sliding with no modelled clearance), `unverified_interference` (sheet-body target) |
| `interference_volume` | common volume with the target part(s) at the seated pose, mm³ (`null` when not checkable) |

## Tests

```bash
.venv/bin/python -m pytest -q -m "not lathe"     # unit + scenario tests on generated assemblies (~35 s)
.venv/bin/python -m pytest -q -m lathe           # the brief's lathe (~2 min)
.venv/bin/python -m pytest -q                    # everything
```

The lathe tests read `$AUTOMATE_LATHE` (default `/Users/sidgraph/cad_design/lathe-wm290-1.snapshot.7/WM290V_RedrawStart.stp`) and are skipped when the file is missing:

```bash
AUTOMATE_LATHE=/path/to/WM290V_RedrawStart.stp .venv/bin/python -m pytest -q -m lathe
```
