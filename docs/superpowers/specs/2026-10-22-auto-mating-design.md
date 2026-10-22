# Auto-mating in an assembly: design

**Date:** 22 October 2026
**Contract:** the task brief *Auto-mating in an assembly* (Hanomi, 5 pages). Where this design and the brief disagree, the brief wins.
**Sources:** the supplied solution (*Auto-mating in an assembly: solution*, v2) and its spec (*Auto-mating_SPEC_for_Claude_Code.md*). This design keeps their core method, trims what the brief does not ask for, and fixes defects found by checking them against the real STEP file (section 11).
**Status:** approved design, not yet implemented. No results are claimed.

## 1. Task

Given a STEP assembly and a set of faces selected on one part in it, find every place in the assembly where those faces fit or mate, and highlight all of them.

**Inputs (brief p. 1–2):**

- a STEP file of a single part;
- the IDs of the faces selected on that part;
- the STEP file of the assembly the part belongs to.

**Outputs (brief p. 2–3):**

- every other face or face group in the assembly that the selection fits against or mates with;
- which part each match is on;
- all matching instances, not just one;
- a highlighted render or a list of matched face IDs, per test assembly.

**What makes it hard (brief p. 3), and where each point is handled:**

| Difficulty | Handled by |
|---|---|
| Any selection; hard-coded "circular hole" matching fails | Generic descriptor (section 5); no shape-specific code anywhere |
| Planes, cylinders, cones, spheres (freeform optional) | Featuriser with canonical recognition (section 4.2) |
| The selection is a rigid group; per-face matching gives false positives | Pairwise relations + one rigid pose (sections 5–6) |
| Exact/interference fit vs sliding/clearance fit | Motion-first verdict (section 8) |
| Matches anywhere, any position or orientation | Pose-invariant relations; poses solved, never assumed (section 6) |
| All instances, not the first or best | Exhaustive enumeration; de-duplication only by (instance, face set) (section 9) |

**Evaluation (brief p. 4):** at least 3 mating scenarios (keyed shaft, chuck + key, bench vice, pulley on motor shaft, or similar); every instance found; exact told apart from sliding; a clear matching criterion; no false positives on clearly non-matching faces; clean, reproducible code.

**Deliverables (brief p. 4–5):** private GitHub repo with README and run instructions; a short write-up (what was matched and why, what breaks, what another week would add); output per test assembly.

### Non-goals

- HRep or drawing-pipeline integration (in the source solution, not the brief).
- Freeform-surface matching beyond canonical recognition; threads and gear teeth (higher pairs).
- Interactive selection UI. Face IDs come from the CLI; `inspect` lists them.

## 2. Definitions

| Term | Meaning |
|---|---|
| Face ID | 0-based index in `TopExp::MapShapes(root, FACE)` order on the part file's root shape. FreeCAD's `FaceN` is ID `N−1`. Verified: exporting the lathe key with OCCT and re-reading it preserves this order. |
| Instance | One placed occurrence of a part in the assembly, with its path, product name and 4×4 world transform |
| Logical face | One or more faces of a part on the same analytic surface (for example the four r=5 corner remnants of the key tip). Matching runs on logical faces; outputs report original face IDs. |
| Complement | The selection with every outward normal flipped and every convexity inverted: the shape a counterpart must have |
| L | Feature size: bounding-box diagonal of the selected faces (≈17 mm for the lathe key tip) |
| Gap | Signed separation between a selected face and its counterpart at the solved pose; positive = clearance, negative = overlap |

## 3. Architecture

```text
 part.step + face IDs          assembly.step
        │                            │
        ▼                            ▼
 [1 load] ── instances, transforms, shapes (sketch-only leaves skipped, sheet bodies flagged)
        │
 [2 featurise] ── per face: type, params, outward normal, convexity, extents, samples
        │
 [3 logical faces] ── merge faces on the same surface
        │
 [4 descriptor] ── complement, pairwise relations, symmetries, anchor pair
        │
 [5 candidates] ── per target instance: face pairs whose relation equals the anchor's
        │
 [6 pose] ── weighted Kabsch + least squares → complete remaining faces → refine
        │
 [7 verify] ── overlap, gaps, normal opposition, interference vs target part(s)
        │
 [8 motion + verdict] ── contact Jacobian null space, seating, two-sided travel test
        │
 [9 de-duplicate + rank]
        │
 [10 outputs] ── matches.json, rejections.json, run.json, scene.glb, render.png
```

Stages 1–4 run once per input. Stages 5–8 run for every hypothesis, and each hypothesis ends as an **accepted match** or a **rejection with exactly one reason code**. Nothing stops at the first match.

### Modules

```text
automate/
  pyproject.toml  README.md  WRITEUP.md  config/default.yaml
  automate/
    occ.py          # the ONLY module importing OCP; wraps OCP 8 naming quirks
    config.py       # typed Config loaded from YAML; no thresholds in code
    cli.py          # inspect | extract | match | fixtures | eval
    load.py         # stage 1
    features.py     # stages 2–3 (featurise, canonical recognition, logical faces)
    descriptor.py   # stage 4 (complement, relations, symmetries, anchor)
    search.py       # stages 5–6 (candidates, pose, completion, refinement)
    verify.py       # stage 7 (overlap, gaps, normals, interference)
    motion.py       # stage 8 (mobility, seating, travel, verdict)
    report.py       # stages 9–10 (dedupe, ranking, JSON, GLB, PNG)
    model.py        # dataclasses: FaceFeature, LogicalFace, Instance, Relation, Descriptor,
                    #              Hypothesis, Evidence, Match, Rejection, enums
  fixtures/
    build.py        # build123d generators for the scenario assemblies + ground truth
  tests/  unit/  scenario/
  outputs/          # committed per-scenario results and renders
```

Dependency rule: only `occ.py` imports OCP. `descriptor.py`, `search.py` (pose maths) and `motion.py` (Jacobian, verdict) are numpy/scipy only and are unit-tested without OCCT.

## 4. Loading and featurising

### 4.1 Load (`load.py`)

- Read the assembly with `STEPCAFControl_Reader` into an XCAF document. Walk `XCAFDoc_ShapeTool` free shapes and components, composing `TopLoc_Location` into 4×4 world matrices. Record instance path and product name.
- **Skip leaves with no faces.** In the lathe file these are CATIA sketches and points exported as `GEOMETRIC_SET` (8 leaves, including `Main Body_Duplicated_4`).
- **Flag sheet bodies** (faces but no solid, like the lathe motor's 53 open shells). They are matched, but interference cannot be checked against them, so their matches carry `flags.unverified_interference = true`.
- Featurise each unique shape once and share it across instances (the 3 pinions share one shape).
- Units: OCCT converts to millimetres on read.
- `model_tol` = max face tolerance of the part; effective `lin_tol = max(cfg.lin_tol, 10·model_tol)`.
- **Self-instances:** instances whose shape matches the selected part (face count, volume, area within relative 1e-4) are excluded as targets and used for the in-situ self-check (section 8.5).
- `load_part(path)` reads the single-part STEP and returns its faces in `MapShapes` order. `extract` (CLI) writes one instance of an assembly out as a part STEP, because the brief supplies only the assembly.

### 4.2 Featurise (`features.py`)

Per face:

- **Type** from `BRepAdaptor_Surface.GetType()`. For B-spline, Bézier, revolution, extrusion and offset surfaces, try `ShapeAnalysis_CanonicalRecognition` (plane, cylinder, cone, sphere) and accept when the reported gap ≤ `tol_canonical`; otherwise the type is `freeform`.
- **Params:** plane (point, normal); cylinder (axis point, axis, radius); cone (apex, axis, half-angle); sphere (centre, radius). Torus is recorded but not matched in this version.
- **Outward normal** from `BRepGProp_Face.Normal`, normalised (OCCT already reverses it for reversed faces).
- **Convexity:** cylinders and cones `sign(n · (P − foot_on_axis(P)))`, spheres `sign(n · (P − c))`: +1 shaft or ball, −1 hole or socket; planes 0.
- **Extents:** planes, a shapely polygon in the plane frame (outer wire minus inner wires); cylinders and cones, axial interval and angular span from UV bounds (seams handled); spheres, samples only.
- **Samples:** up to `n_samples_per_face` area-weighted points with normals, from `BRepMesh_IncrementalMesh`.

### 4.3 Logical faces

Faces of one part are merged (union-find) when they lie on the same surface: planes with the same normal (≤ `ang_tol`) and offset (≤ `lin_tol`); cylinders, cones and spheres with the same axis or centre, size and convexity. Extents are unioned.

## 5. Selection descriptor (`descriptor.py`)

1. **Complement** the selected logical faces: flip normals, invert convexity. Target faces keep their natural normals, so matching means *finding equal descriptors*. This is why a square socket matches a square peg and a boss of the same size does not.
2. **Pairwise relations** on the complement (n = normal, a = axis, x = point on plane, c = point on axis, s = centre):

| Pair | Invariants |
|---|---|
| plane–plane | `cos = n1·n2`; if parallel: signed offset `n1·(x2 − x1)` (positive = facing, as in a slot) |
| plane–axis | `cos = |n·a|`; if the axis is parallel to the plane: signed distance `n·(c − x)` |
| axis–axis | `cos = |a1·a2|`; if parallel: axis distance; otherwise skew distance |
| plane/axis/sphere–sphere | signed plane distance of the centre / distance from the axis / centre distance |
| cone–cone | as axis–axis, plus apex distance along a shared axis |

3. **Consistency** of a selected relation with a target relation: angles within `ang_tol`; offsets within `2·g_max + lin_tol`; sizes (radius, half-angle) within `[−i_max, +g_max]` in the correct direction (a hole may be larger than its shaft, not smaller, except within the interference band).
4. **Symmetries:** match the descriptor against itself using relations only and keep the node permutations. Used only to collapse duplicate poses. For four flats alone this is the dihedral group of the square, **8**, not 4: relations cannot tell the key from itself flipped end-to-end. The flipped poses are rejected later by interference.
5. **Anchor pair:** among complemented pairs whose directions are not parallel (they fix rotation), choose the one with the fewest candidate target pairs in this assembly; that is the most selective lookup. If no pair fixes rotation, take the most selective pair; one-face selections use the face alone and set run status `DEGENERATE_SELECTION`.

## 6. Hypotheses and pose (`search.py`)

1. **Candidates.** For each target instance, form pairs of logical faces whose world bounding boxes lie within `span + g_max` of each other (`scipy.spatial.cKDTree` on box centres). Keep pairs with the anchor's types, convexities and a consistent relation. Each surviving pair, in both orderings when the anchor is symmetric, is an anchor hypothesis.
2. **Rotation:** weighted Kabsch over direction pairs: plane normals (complement vs target), axes (both target signs tried), and common-perpendicular vectors between parallel elements. `H = Σ wᵢ uᵢ vᵢᵀ; U S Vᵀ = svd(H); R = V diag(1, 1, det(VUᵀ)) Uᵀ`. If directions span one dimension, rotation about it is marked free.
3. **Translation:** least squares on `A p = b`: one row per plane (`n_tᵀ p = n_t·x_t − n_t·R x_s`), two per axis, one per cone apex along its axis, three per sphere centre. Singular values below `sigma_tol·L` span the free translation subspace.
4. **Completion:** transform the remaining selected faces by `(R, p)`; for each, query a global `cKDTree` of target sample points within `g_max + lin_tol`; keep faces of the same type, opposite convexity, coincident surface within band and opposed normals, on any part (a match may span several parts). No counterpart for a required face → `INCOMPLETE_COVERAGE`. Re-solve the pose with all correspondences and recheck every relation → `RELATION_MISMATCH` on failure.
5. **Fallback:** when the anchor leaves rotation undetermined (for example a purely coaxial selection), run a relation-checked depth-first assignment (interpretation tree) over single-face candidates.
6. **Refinement:** at most 10 Gauss–Newton steps on point-to-analytic-surface residuals of the selected samples, restricted to the constrained subspace.
7. Cap: `max_hypotheses_per_instance`; reaching it is logged, never silent.

## 7. Verification (`verify.py`)

For each required selected face against its counterpart(s) at the solved pose:

- **Overlap** (fraction of the selected face in contact): planes, polygon intersection in the shared plane (`area(sel ∩ ∪targets) / area(sel)`); cylinders and cones, axial-interval overlap × angular-span overlap (wrap-around handled); spheres, sampled solid angle.
- **Signed gap:** plane, offset difference; cylinder, `r_hole − r_shaft` when coaxial; cone, axial seat difference converted to normal distance; sphere, `r_socket − r_ball`. Per-sample signed distances give mean, std, min, max.
- **Normal opposition:** mean `n_sel'·n_tgt ≥ cos(ang_tol)`.
- **Interference, against the target part(s) only.** After a bounding-box test, `BRepAlgoAPI_Common(moved selected part, target part)`; volume via `BRepGProp.VolumeProperties`. If the volume is ≤ `common_volume_rel · volume(selected part)`, it passes. Otherwise compute the **penetration depth**: the maximum, over the selected part's samples that `BRepClass3d_SolidClassifier` places inside the target, of their distance to the target boundary (`BRepExtrema_DistShapeShape`). Fail if depth > `i_max`. A −0.05 mm press fit therefore passes here and is classified by its gaps; a key flipped end-to-end penetrates deeply and fails. Checking only target parts matters on real data: the lathe file has pre-existing overlaps unrelated to any mate (spindle ↔ adapter plate 6,945 mm³, headstock ↔ bed 1,932 mm³). Sheet targets skip this check and are flagged.

A hypothesis is accepted only if every required face has overlap ≥ `overlap_min`, gaps in `[−i_max, g_max]`, opposed normals, and interference passes. Otherwise it gets exactly one primary reason code: the first failing check in the order of section 9.1.

## 8. Motion and the fit verdict (`motion.py`)

### 8.1 Mobility

Each contact constrains a small rigid motion (twist ξ = (ω, v); a point moves by v + ω × x):

| Contact | Jacobian rows |
|---|---|
| plane, normal n | for 3 non-collinear contact points `x_k`: `[(x_k × n)ᵀ, nᵀ]` |
| axis a through c1, c2 | for x ∈ {c1, c2} and two unit e ⊥ a: `[(x × e)ᵀ, eᵀ]` |
| sphere centre s | `[[s]×, I]` |
| cone | sphere rows at the apex + axis rows |

The SVD null space gives the free twists, classified as FIXED, PRISMATIC, REVOLUTE, CYLINDRICAL, PLANAR, SPHERICAL or OTHER.

### 8.2 Seating and travel

- **Seat:** along each free translation, take the displacement that maximises the minimum overlap over required faces without interference; ties go to the deepest non-interfering position toward the target.
- **Travel:** from the seated pose, march along +u and −u in steps of `L/20` up to `travel_max_L · L`, then bisect, while overlap ≥ `overlap_min` on every required face and interference passes. Result: `(t_minus, t_plus)` per free translation.
- **Two-sided** if `min(t_minus, t_plus) ≥ δ(u)` for some free translation u.

### 8.3 Bands (L-scaled, configurable, reported with every match)

```text
ε_exact = max(exact_gap_abs, exact_gap_rel·L)        # 0.02 mm, 0.2 %
g_max   = max(clearance_abs, clearance_rel·L)        # 0.5 mm, 3 %
i_max   = max(interference_abs, interference_rel·L)  # 0.1 mm, 0.5 %
δ(u)    = max(slide_abs, slide_rel·extent of selected faces along u)   # 2 mm, 50 %
```

### 8.4 Verdict: motion first

Approved during design review. It replaces the source spec's gap-first rule, which classified the real lathe key (0.2 mm clearance) as sliding and made `INTERFERENCE_FIT` unreachable (section 11).

```text
max_gap > g_max                       → reject GAP_OUT_OF_BAND
min_gap < −i_max                      → reject INTERFERENCE
min_gap < −ε_exact                    → INTERFERENCE_FIT  (press fit; depth reported)
two-sided travel on any free u        → SLIDING_FIT       (flag modelled_zero_gap if max|gap| ≤ ε_exact)
otherwise                             → EXACT_FIT         (clearance reported, e.g. 0.2 mm for the key)
```

Rotation alone never changes the verdict; it is reported in `motion`. A pin in a hole with no shoulder can travel both ways and is SLIDING; a key bottomed in its socket can only withdraw and is EXACT.

### 8.5 In-situ self-check

If the selected part also sits in the assembly (the lathe key sits in Pinion.1), compute its contacts at its current placement. The general search must reproduce them as a match at the identity pose relative to that instance. `run.json` records `self_check: pass | fail`.

## 9. Matching criterion, reason codes, de-duplication

A set of target faces is reported as a mate for the selection **if and only if**:

1. **Type:** each selected face has a counterpart of the same canonical type, opposite convexity for curved faces.
2. **Size:** radii and half-angles agree within `[−i_max, +g_max]`.
3. **Group consistency:** every pairwise relation of the complemented selection equals the target's within tolerance.
4. **Rigid placement:** one rigid transform aligns all faces with residuals inside the band.
5. **Real contact:** normals oppose, every required face has overlap ≥ `overlap_min`, and the selected part does not penetrate the target beyond `i_max`.

The verdict then follows section 8.4. The README states this criterion verbatim.

### 9.1 Reason codes (primary = first failing, in this order)

`RELATION_MISMATCH`, `INCOMPLETE_COVERAGE`, `GAP_OUT_OF_BAND`, `NORMALS_NOT_OPPOSED`, `LOW_OVERLAP`, `INTERFERENCE`; `DUPLICATE` is assigned by de-duplication. Each rejection stores the instance, target faces, failing measurements and thresholds.

### 9.2 De-duplication and ranking

Key: `(frozenset(instances), frozenset((instance, face_id) for contacted faces))`. Symmetric poses of one socket collapse to one match (the best); the rest are logged as `DUPLICATE`. Score, for ranking only (acceptance never depends on it): `0.4·coverage + 0.3·mean overlap + 0.2·(1 − gap_std/g_max) + 0.1·normal opposition`. Output order: score, then instance path.

## 10. Outputs and CLI

```bash
automate inspect --part key.step                      # face IDs: type, size, convexity, FreeCAD name
automate extract --assembly lathe.step --instance "TOS Svitavy 125.1/Assem1.1/Key.1" --out key.step
automate match   --part key.step --faces 1,3,15,17 --assembly lathe.step --out outputs/chuck_key
automate fixtures --out fixtures/generated            # regenerate scenario assemblies + ground truth
automate eval    --out outputs/eval                   # run all scenarios; metrics.json + tables
```

Run statuses: `OK`, `NO_MATCH`, `DEGENERATE_SELECTION`, `UNSUPPORTED_SELECTION`, `INPUT_ERROR`.

Each `match` run writes:

- `matches.json`: per match, rank, instance path(s), product name(s), target face IDs per part (FreeCAD-compatible), correspondence, 4×4 transform, verdict, flags, motion, travel intervals, per-face gap and overlap statistics, interference volume, score;
- `rejections.json`: same run header, list of `{instances, target_faces, reason, measured, thresholds}`;
- `run.json`: status, config hash, versions, timings and counts per stage, self-check;
- `scene.glb`: selected faces green, each match its own colour, translucent ghost of the selected part at each seated pose (trimesh);
- `render.png`: offscreen matplotlib render of the same scene, one overview plus one zoom per match.

## 11. Verified facts about the brief's assembly (`WM290V_RedrawStart.stp`)

Checked on 22 October 2026 with cadquery-ocp 8.0.1.1. These drive several decisions above.

| Fact | Consequence |
|---|---|
| CATIA V5 AP203, mm, model tolerance 1e-7; 73 leaves, 8 of them face-less (sketches, points) | Loader skips face-less leaves |
| Chuck key = `TOS Svitavy 125/Assem1/Key.1`; tip = Ø10 bar with 4 flats 7.8 mm across: **face IDs 1, 3, 15, 17**; corners 0, 7, 11, 19 are coaxial r=5 remnants | Brief's selection reproduced; logical-face merge needed on real data |
| The key is **seated** in `Pinion M1.8 10T.1`: socket 8.2 mm square (walls 3, 5, 7, 11; floor 13), **0.2 mm clearance per side**, tip 0.04 mm above the floor | Motion-first verdict (EXACT); in-situ self-check applies |
| 3 pinion instances share one shape | Expected answer: 3 matches, as in the brief's figure |
| Motor `M90S B34` is a surface model (53 open shells); taper-lock bush has a Ø20 pilot bore on a Ø24 motor shaft | Pulley-on-motor-shaft cannot be demonstrated on this file; a generated assembly is used (section 12) |
| Pre-existing overlaps: spindle ↔ adapter plate 6,945 mm³, headstock ↔ bed 1,932 mm³, fasteners and pins vs holes | Interference checked against target parts only |
| Other real contacts: chuck jaws ↔ body slots (planes, 0 / 0.2 mm), pinion journals ↔ 3 body bores (r=4, r=11, gap 0), taper-lock bush ↔ pulley cones (4°, 0.03 and 0.07 mm) | Bonus "or similar" scenarios on the brief's own file |
| OCP 8 renames: maps and sequences in `OCP.collections` (`IndexedMap_TopoDS_Shape_TopTools_ShapeMapHasher`, `Sequence_TDF_Label`); `TopoDS.Face(…)` not `Face_s`; `Bnd_Box.Get()` unbound (use `CornerMin/CornerMax`) | All absorbed in `occ.py` |

### Corrections to the source spec

| Source spec | Problem found | This design |
|---|---|---|
| "The chuck key lies off to the side" | It is seated in Pinion.1 | Self-check uses it |
| Gap-first verdict | Real key (0.2 mm) would be SLIDING; brief calls it exact | Motion-first (8.4) |
| Size band `[−ε_int, g_max]` and `INTERFERENCE_FIT if gap < −ε_int` | INTERFERENCE_FIT unreachable; a −0.02 mm press fit reads as EXACT | Separate `i_max` acceptance band and `−ε_exact` classification threshold |
| "Square tip has 4 automorphisms" | Flats-only relations give 8 (end-flip) | Expect 8; flipped poses die on interference |
| Interference vs whole target solid set | Real file has unrelated overlaps | Target part(s) of the match only |
| Pair-signature hash table, three.js + Playwright renders, HRep export, 13 fixtures | Beyond the brief | Pair filter per instance; matplotlib + GLB; brief's scenarios + distractors |

## 12. Scenarios and test data

The brief names four scenarios. The given file contains one; the brief encourages more assemblies, so the other three are generated with build123d (exact, reproducible ground truth). Each generated assembly is also placed at a seeded random pose.

| Brief scenario | Assembly | Selection | Expected |
|---|---|---|---|
| **Chuck + key** | `WM290V_RedrawStart.stp` (given) | Key faces 1, 3, 15, 17 | `Pinion M1.8 10T.1/.2/.3`: 3 × EXACT_FIT, PRISMATIC, one-sided (withdrawal only); self-check pass on .1 |
| **Chuck + key, 4-jaw** (brief's "4 identical key slots") | Generated: body with 4 square 8.2 mm sockets at different angles; distractors: 8.2 × 10 socket, 7.8 mm square boss, 12 mm socket; plus a separate 7.8 mm key | Key tip flats | 4 × EXACT_FIT; all distractors absent from matches, each with a logged reason or never proposed |
| **Bench vice** | Generated: body with ways, movable jaw (0.10 mm clearance), screw | Jaw underside + guide sides | Body ways: SLIDING_FIT, PRISMATIC two-sided |
| **Bench vice, zero gap** | Same, modelled touching | Same | SLIDING_FIT with `modelled_zero_gap` |
| **Keyed shaft** | Generated: shaft with closed keyway, key, hub with through keyway | Key sides + bottom | Shaft keyway EXACT_FIT; hub keyway rejected `INCOMPLETE_COVERAGE` (no floor) |
| **Keyed shaft, sides only** | Same | Key sides | Shaft keyway EXACT_FIT (closed ends block travel); hub keyway SLIDING_FIT (through slot, two-sided) |
| **Pulley on motor shaft** | Generated: motor (one part: body with shoulder + Ø24 shaft with flat), pulley with D-bore; distractors: a Ø24 shaft stub without flat, a Ø26 shaft with flat | Pulley bore + flat | Motor shaft: EXACT_FIT, FIXED (flat blocks rotation, shoulder blocks one direction); stub → `INCOMPLETE_COVERAGE`; Ø26 shaft → `INTERFERENCE` (−1 mm) or never proposed |
| Bonus, given file | Lathe | One jaw's guide faces | 3 body slots: SLIDING_FIT |
| Bonus, given file | Lathe | One pinion's journal cylinders | 3 bores in `Main Body.1` |

Evaluation per scenario: precision and recall over (instance, face set); verdict and motion correct; runtime. Reported in `WRITEUP.md` with renders committed under `outputs/`.

## 13. Testing

- **Unit (no OCCT):** relations, complement, symmetries (square flats = 8), Kabsch and least-squares pose recovery under random rigid motions (to 1e-6), Jacobian classes (square peg PRISMATIC, pin CYLINDRICAL, taper REVOLUTE, ball SPHERICAL, D-shaft FIXED), verdict table including the key's 0.2 mm case and a −0.05 mm press fit → INTERFERENCE_FIT.
- **OCCT unit:** box has 6 outward normals; convexity +1 shaft / −1 hole; split cylinder → one logical face; key tip reads as 4 flats at 7.8 mm plus one merged r=5 cylinder; extract/re-read preserves face IDs.
- **Scenario:** every row of section 12.
- **Invariance:** results unchanged after a random rigid motion of each generated assembly (5 seeds) and after shuffling face order.

## 14. Build steps

| Step | Delivers | Done when |
|---|---|---|
| 0 | Repo, uv env (Python 3.12, cadquery-ocp, build123d, numpy, scipy, shapely, trimesh, pyyaml, pytest, matplotlib), `occ.py`, `config.py` | Smoke test imports every OCCT class used; box normals test passes |
| 1 | `load.py`, `features.py`, `inspect` and `extract` commands | Key tip and pinion socket read exactly as in section 11 |
| 2 | `descriptor.py`, candidate pairs, pose solver | Pose recovery tests pass; key descriptor yields hypotheses on all 3 pinions |
| 3 | `verify.py`, `motion.py`, reason codes, de-duplication | Lathe key → 3 × EXACT_FIT; self-check passes |
| 4 | `fixtures/build.py` and scenario tests | All section 12 rows pass |
| 5 | `report.py` outputs, renders, README, WRITEUP | One render per scenario; README states the criterion; WRITEUP covers what breaks and the next week |

## 15. Configuration (`config/default.yaml`)

```yaml
# mm and degrees
lin_tol: 0.005            # effective = max(lin_tol, 10 * model tolerance)
ang_tol: 0.5
sigma_tol: 1.0e-6         # × L, free-subspace threshold
tol_canonical: 0.01
exact_gap_abs: 0.02
exact_gap_rel: 0.002
clearance_abs: 0.5
clearance_rel: 0.03
interference_abs: 0.1
interference_rel: 0.005
common_volume_rel: 1.0e-4
overlap_min: 0.5
slide_abs: 2.0
slide_rel: 0.5
travel_max_L: 20
n_samples_per_face: 64
mesh_linear_deflection: 0.1
mesh_angular_deflection: 0.3
include_self_shape: false
max_hypotheses_per_instance: 20000
```

## 16. Known limits (stated in WRITEUP.md)

| Limit | Behaviour | With another week |
|---|---|---|
| True freeform faces | `UNSUPPORTED_SELECTION`, or the face is skipped when optional | Seed pose from analytic faces, then point-to-surface ICP |
| Threads, gear teeth (higher pairs) | Not matched | Thread recognition by nominal diameter and pitch; tangency relations |
| Single-plane selections | `DEGENERATE_SELECTION`, many ranked matches | Require more faces or rank by in-situ contact |
| Sheet-body targets | Matched but interference unverified, flagged | Shell-to-solid repair where closed |
| Unilateral contact | Mobility treated as bilateral; the travel test covers insertion | Repelling-screw analysis |
| Very large assemblies | Verification dominates runtime | Cache per shape, parallelise per instance |

## 17. Amendments made while planning (22 October 2026)

1. **Logical faces merge only edge-adjacent faces** on the same surface. This prevents disjoint coplanar faces (e.g. two sockets whose walls line up) from fusing into one counterpart. The lathe key's four r=5 corner remnants therefore stay four logical faces, which is harmless.
2. **Sphere-centre Jacobian rows are `[−[s]×, I]`** (since ω × s = −[s]× ω); section 8.1's table is corrected by this.
3. **Gauss–Newton refinement is dropped.** The pose is solved exactly from the analytic constraints (Kabsch over all direction correspondences + least squares over all constraint rows).
4. **Anchor pairs are taken within one target instance**; completion may add faces of other instances, so a match can still span parts.
5. **Keyed shaft:** with key sides + bottom selected, the shaft's closed keyway is EXACT_FIT, and a hub's through keyway that is longer than the key is also a valid fit (key inverted, bottom against the hub's roof) and is SLIDING_FIT. Section 12's "hub rejected for incomplete coverage" is superseded.
6. **Pulley on D-shaft:** the generated motor shaft is only slightly longer than the pulley and has a shoulder, giving a short travel interval → EXACT_FIT, motion PRISMATIC (rotation blocked by the flat).
7. **Seating and travel** evaluate the cheap analytic overlap on a grid (step L/20) and the solid interference only at candidate positions, refining boundaries by bisection.
8. **Two-sided travel is defined on the travel interval, not from the seat.** Along a free translation u, [s_lo, s_hi] is the maximal contiguous interval of positions with overlap ≥ overlap_min on every selected face and no interference; the fit is sliding iff s_hi − s_lo ≥ 2·δ(u). Measuring from a seat is ambiguous (a vice jaw "seated" against the fixed jaw would look one-sided). The lathe key's interval is 3.36 mm (measured, outputs/eval) against a 14.0 mm guide → EXACT_FIT (the 4.6 mm first estimated while planning ignored the overlap limit).
9. **Bands scale with L**, the selection's bounding-box diagonal, so elongated selections tolerate more clearance (a 40 mm key: g_max ≈ 1.24 mm). Fixture distractors are sized beyond the band, and the write-up states this sensitivity.
10. **Sliding threshold lowered to half the guide length (`slide_rel = 0.25`, decided 22 October 2026).** With `slide_rel = 0.5` a fit was sliding only if it could travel its own guide length, which classified the lathe chuck's jaw (33.6 mm of travel for ≈34 mm of guide) as EXACT. Now sliding iff the travel interval ≥ 2·δ(u) = max(4 mm, 0.5 × extent of the selected faces along u). Measured travel ÷ guide extent (outputs/eval, WRITEUP.md): lathe key 3.36/14.0 = 0.24 → EXACT; generated chuck key ≈ 0.35 → EXACT; D-bore pulley 0.70 → SLIDING (modelled zero gap: a D-bore pulley without a set screw slides along its shaft); chuck jaw 33.58 mm over the measured 49.1 mm extent of its selected faces = 0.68 ≥ 0.5 → SLIDING (the ≈34 mm guide length quoted at decision time was an estimate); vice 3.1 → SLIDING. Amendment 6's EXACT expectation for the pulley is superseded.
11. **Completion keeps only the nearest coincident counterparts** of each selected face (within eps_exact + lin_tol of the nearest), and the pose uses one constraint per selected face. Stepped geometry (the chuck's jaw slots) otherwise pulled the pose between two parallel walls.
