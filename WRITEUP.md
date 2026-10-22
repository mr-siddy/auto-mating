# Auto-mating in an assembly: write-up

## 1. Approach in one paragraph

The selected faces are treated as one rigid group and **complemented**: every outward normal is flipped and every convexity inverted, which gives the shape a counterpart must have (a square peg becomes a square socket). The complemented group is described by **pose-invariant pairwise relations** (angles between normals and axes, signed offsets between parallel planes, axis distances, radii). For each assembly instance, face pairs whose relation equals the most selective pair of the selection are anchor hypotheses; each one fixes a **rigid pose** (weighted Kabsch for rotation, least squares for translation), the remaining selected faces are completed against the nearest coincident counterparts, and the pose is re-solved with all of them. Each pose is then **verified analytically** (overlap of every face with its counterpart, signed gaps, normal opposition) and against the **target solid** (OCCT boolean common, penetration depth). Finally the free motion is computed from the contact Jacobian, the part is seated and walked along each free translation, and the verdict is decided **motion first**: a fit that can travel a substantial part of its guide in both directions is sliding, otherwise exact (or interference if the faces overlap). This is how CAD mating works, generalised: SOLIDWORKS mate references and SmartMates pair *one* entity with one counterpart by type and alignment; here the whole group must align under one transform, which is what removes per-face false positives. The search itself is classic model-based recognition (geometric hashing of pair invariants, then an interpretation tree when the anchor leaves rotation free) on B-rep primitives instead of points, and the verdict borrows from kinematic pairs: a prismatic pair with a long travel interval is a slide, a bottomed one is a fixed fit.

## 2. What is matched and why

| Property | Why it is needed | Brief difficulty it answers |
|---|---|---|
| Canonical surface type (plane, cylinder, cone, sphere; B-splines recognised as these when within 0.01 mm) and convexity (shaft +1 / hole −1) | A hole mates a shaft, not another hole; a square peg mates a socket, not a boss of the same size | "faces come in different types"; no "circular hole" code |
| Size: radius, half-angle within `[−i_max, +g_max]`, in the right direction | A hole may be larger than its shaft (clearance) but only slightly smaller (press fit) | exact vs clearance; no false positives |
| Pairwise angles and offsets of the complemented group | The selection is rigid: four flats 7.8 mm across must find four walls ≈ 7.8 mm across at 90°, not any four planes | "a group with fixed geometry relative to each other" |
| One rigid pose for all faces | Relations can agree pairwise and still not be realisable together; the pose also tells where the part sits | "anywhere, any position or orientation" |
| Overlap ≥ 0.5 per face | Coincident planes far apart (two coplanar slots) are not a contact | false positives |
| Signed gaps per face (mean, std, min, max) | Measures the clearance (0.2 mm for the lathe key) or press (−) and rejects faces that are only nearby | exact vs sliding vs interference |
| Normal opposition | Coincident but co-facing surfaces are not a contact | false positives |
| Interference against the target part(s) only, as penetration depth | Rejects poses that are geometrically aligned but impossible (the key flipped end-to-end into the pinion); the real lathe has unrelated pre-existing overlaps, so the whole assembly cannot be used | false positives on real data |
| Free motion (contact Jacobian null space) + travel interval along each free translation | Gap alone cannot tell a key in a socket from a jaw in a slide: both have small clearance; what differs is how far the part can move | "two different fit behaviours" |

## 3. Exact vs sliding

**Rule (motion first).** After verification the part is seated along each free translation `u` (found from the contact Jacobian), and the **travel interval** is measured: the longest contiguous range of positions along `u` where every selected face keeps overlap ≥ `overlap_min` (0.5) and the part does not penetrate the target. Then:

```text
max_gap > g_max                              → reject GAP_OUT_OF_BAND
min_gap < −i_max                             → reject INTERFERENCE
min_gap < −ε_exact                           → INTERFERENCE_FIT   (press fit)
travel interval ≥ 2·δ(u) on some free u      → SLIDING_FIT        (modelled_zero_gap if max|gap| ≤ ε_exact)
otherwise                                    → EXACT_FIT          (clearance reported)
```

with `ε_exact = max(0.02 mm, 0.2 % L)`, `g_max = max(0.5 mm, 3 % L)`, `i_max = max(0.1 mm, 0.5 % L)`, `δ(u) = max(2 mm, slide_rel × extent of the selected faces along u)` and **`slide_rel = 0.25`**: a fit is sliding when the part can travel at least **half of its own guide length** (and at least 4 mm). `L` is the bounding-box diagonal of the selected faces.

**Why gap alone is not enough.** The brief's two examples have the same kind of clearance. The lathe key's flats sit **0.20 mm** from the pinion socket walls on every side (`per_face.gap_mean` = 0.200 mm on faces 1, 3, 15, 17), yet the brief calls it an exact fit; a vice jaw can be modelled with zero gap and still slides. A gap-first rule (gap ≤ ε → exact, else sliding) calls the key sliding and the zero-gap vice exact. What actually differs is kinematic: the key bottoms in its socket and can only be withdrawn a short way before its flats leave the walls, while the jaw can run a long way along its ways in both directions.

**The numbers behind the rule** (from `matches.json`):

| Case | Free travel (−/+), mm | Travel interval, mm | Guide extent along u, mm | 2δ, mm | Interval ÷ guide | Verdict |
|---|---|---|---|---|---|---|
| Lathe key in pinion socket | 0.00 / 3.36 | 3.36 | 14.0 | 7.0 | 0.24 | EXACT_FIT, 0.20 mm clearance |
| Generated 4-socket chuck key | 0.00 / 4.50 | 4.50 | 13.0 | 6.5 | 0.35 | EXACT_FIT, 0.20 mm clearance |
| Keyed shaft, key in closed pocket | 0.00 / 0.00 | 0.00 | 40.0 | 20.0 | 0.00 | EXACT_FIT, zero gap |
| Keyed shaft, key in hub's through keyway | 26.64 / 27.07 | 53.71 | 40.0 | 20.0 | 1.34 | SLIDING_FIT, `modelled_zero_gap` |
| Pulley D-bore on D-shaft | 2.85 / 14.65 | 17.50 | 25.0 | 12.5 | 0.70 | SLIDING_FIT, `modelled_zero_gap` |
| Lathe chuck jaw in body slot (bonus) | 16.64 / 16.95 | 33.58 | 49.1 | 24.5 | 0.68 | SLIDING_FIT |
| Bench vice jaw, 0.2 mm clearance | 50.19 / 74.59 | 124.79 | 40.0 | 20.0 | 3.12 | SLIDING_FIT, 0.2 mm clearance on the guide sides |
| Bench vice jaw, modelled zero gap | 50.21 / 74.79 | 125.00 | 40.0 | 20.0 | 3.12 | SLIDING_FIT, `modelled_zero_gap` |

**Why `slide_rel = 0.25` (user decision, 22 October 2026).** The design first used 0.5, i.e. sliding only if the travel interval was at least the selected faces' own extent along the axis. That classified the lathe chuck's jaw, which travels 33.6 mm with guide faces 49.1 mm long, as EXACT, although a chuck jaw in its slot is the textbook slide. Halving the threshold fixes the jaw and keeps every key exact: interval ÷ guide is 0.24 for the lathe key and 0.35 for the generated chuck key, against 0.68 for the jaw, 0.70 for the pulley, 1.34 for the key in the hub's through keyway and 3.12 for the vice (table above). The gap between 0.35 and 0.68 is where the threshold sits (0.5 of the interval ÷ guide ratio). One consequence was accepted deliberately: the D-bore pulley on its 30 mm shaft can slide 17.5 mm and now reads SLIDING_FIT with `modelled_zero_gap` (true for a D-bore without a set screw), and its fixture truth was changed to say so. (Design amendment 10 quotes the jaw as 0.99 of a ≈34 mm guide; the guide extent the pipeline actually measures along the slide is 49.1 mm, ratio 0.68. The conclusion is the same.)

**Interference fits** are separated by gaps, not motion: faces overlapping by more than `ε_exact` but less than `i_max` are a press fit; deeper than `i_max` the pose is rejected. The unit tests cover a −0.05 mm press fit → INTERFERENCE_FIT; none of the test assemblies contains one.

## 4. Results

`automate eval` over the five generated assemblies and the brief's lathe (`outputs/eval/metrics.md`, produced by the current code; precision and recall over (instance, face set) matches; "report only" rows are extra selections on the lathe that are not part of the pass/fail summary):

| Scenario | Status | Matches | Precision | Recall | Verdict+motion | Forbidden hits | Self-check | Runtime (s) |
|---|---|---|---|---|---|---|---|---|
| chuck4 | OK | 4 | 1.00 | 1.00 | ok | — | not_applicable | 1.045 |
| keyed_shaft | OK | 2 | 1.00 | 1.00 | ok | — | not_applicable | 5.056 |
| pulley_dshaft | OK | 1 | 1.00 | 1.00 | ok | — | not_applicable | 0.365 |
| vice_clearance | OK | 1 | 1.00 | 1.00 | ok | — | pass | 0.44 |
| vice_zero_gap | OK | 1 | 1.00 | 1.00 | ok | — | pass | 0.523 |
| lathe_chuck_key | OK | 3 | 1.00 | 1.00 | ok | — | pass | 56.088 |
| lathe_jaw (report only) | OK | 3 | 1.00 | 1.00 | ok | — | pass | 194.994 |
| lathe_pinion_journal (report only) | OK | 21 | 0.14 | 1.00 | ok | — | not_applicable | 195.775 |

Summary line of the run: 8 scenarios, all six required ones pass (`all_pass: true`); the jaw passes too; the journal is the expected under-constrained case below. Runtimes are wall-clock seconds for the whole `match` run, including loading and rendering.

**No false positives on the distractors.** Every generated assembly contains near-miss parts, none of which appears in any match: the chuck's 8.2 × 10 mm socket, 12 mm socket and 7.8 mm boss (`Distractors`, rejected `INCOMPLETE_COVERAGE`); the keyed shaft's 12 mm pocket (`Shaft2`, `INCOMPLETE_COVERAGE`); the vice's 28 mm channel (`OtherRails`, `INCOMPLETE_COVERAGE`); the Ø26 D-shaft and the Ø24 shaft without a flat (`Motor2`, `Motor3`, never proposed: no face pair has the selection's relations). Every generated assembly is placed at a seeded random pose, and `tests/scenario/test_invariance.py` checks the results are unchanged under further random rigid motions.

**The brief's case: chuck key on the lathe** (selection: `Key.1` faces 1, 3, 15, 17). Three matches, one per pinion, each `EXACT_FIT`, `PRISMATIC`, flats 0.200 mm from the socket walls, overlap 0.75 per flat, free travel 0 mm inward / 3.36 mm outward, seated common volume 0.085 mm³ (touching the floor), score 0.924. The in-situ self-check passes (the search reproduces `Key.1`'s actual placement in Pinion.1). Matched face IDs, from `outputs/eval/lathe_chuck_key/matches.json`:

| Match | Instance | Matched faces | Correspondence (key face → pinion face) |
|---|---|---|---|
| 1 | `TOS Svitavy 125.1/Assem1.1/Pinion M1.8 10T.1` | 3, 5, 7, 11 | 1 → 3, 3 → 5, 15 → 7, 17 → 11 |
| 2 | `TOS Svitavy 125.1/Assem1.1/Pinion M1.8 10T.2` | 3, 5, 7, 11 | 1 → 3, 3 → 5, 15 → 7, 17 → 11 |
| 3 | `TOS Svitavy 125.1/Assem1.1/Pinion M1.8 10T.3` | 3, 5, 7, 11 | 1 → 3, 3 → 5, 15 → 7, 17 → 11 |

![lathe chuck key](outputs/eval/lathe_chuck_key/render_overview.png)

In every render the selected part is the blue see-through ghost at its seated pose with the selected faces in green; target parts are see-through grey, the matched faces are opaque in one colour per match, and nearby parts are faint context. Each `render_match_N.png` shows the match seated (left) and exploded along its free direction (right), so the green faces and their coloured counterparts are both visible.

| Scenario | Overview | Matches |
|---|---|---|
| Chuck with 4 key sockets (generated) | [render_overview.png](outputs/eval/chuck4/render_overview.png) | 4 × EXACT_FIT on `Body` faces 3–6, 7–10, 11–14, 15–18 |
| Keyed shaft (generated) | [render_overview.png](outputs/eval/keyed_shaft/render_overview.png) | `Shaft` pocket faces 2, 5, 7 EXACT_FIT; `Hub` keyway faces 4, 5, 6 SLIDING_FIT (key inverted in the through keyway) |
| Pulley on D-shaft (generated) | [render_overview.png](outputs/eval/pulley_dshaft/render_overview.png) | `Motor` shaft faces 6, 8, SLIDING_FIT, `modelled_zero_gap` |
| Bench vice, 0.2 mm clearance (generated) | [render_overview.png](outputs/eval/vice_clearance/render_overview.png) | `Body` ways faces 3, 5, 6, 8, SLIDING_FIT |
| Bench vice, zero gap (generated) | [render_overview.png](outputs/eval/vice_zero_gap/render_overview.png) | `Body` ways faces 3, 5, 6, 8, SLIDING_FIT, `modelled_zero_gap` |
| Lathe chuck key (brief) | [render_overview.png](outputs/eval/lathe_chuck_key/render_overview.png) | above |
| Lathe chuck jaw (bonus) | [render_overview.png](outputs/eval/lathe_jaw/render_overview.png) | 3 × SLIDING_FIT on `Main Body.1` slots |
| Lathe pinion journal (bonus) | [render_overview.png](outputs/eval/lathe_pinion_journal/render_overview.png) | 21 × EXACT_FIT CYLINDRICAL, 3 on `Main Body.1` |

**Bonus cases on the brief's file** ("or similar" scenarios, report only):

- **Chuck jaw** (`Jaw 1 Internal.1` faces 22, 23, 25, 29, 31, 32: the slot walls and T-guide flanges that coincide with the body in situ). Three matches, one per slot of `Main Body.1` (faces 315, 341, 342, 344, 345, 347 / 313, 401, 403, 404, 406, 407 / 389, 391, 392, 394, 395, 397), all `SLIDING_FIT`, `PRISMATIC`, travel 16.64 / 16.95 mm, self-check pass. It passes only after two changes made during evaluation: nearest-counterpart completion (before it, `NO_MATCH`: the stepped slot walls pulled the pose) and `slide_rel` 0.5 → 0.25 (before it, EXACT).
- **Pinion journal r = 4** (`Pinion M1.8 10T.1` faces 252, 253, one logical cylinder). 21 matches, precision 0.14, recall 1.00: the three bores of `Main Body.1` (gap 0.0068 mm, overlap 0.50, travel 0.60 / 0.78 mm, `EXACT_FIT`, `CYLINDRICAL`) are found, plus 18 other holes of radius 4.0–4.5 mm elsewhere in the lathe (in `Test00-01`, `-08`, `-09`, `-13` and the taper-lock bush's pilot bore), with gaps 0.007–0.507 mm. These are not bugs: **a single cylinder is an under-constrained selection.** It fixes only a radius and an axis line, so any hole of that radius within `[−i_max, g_max]` (here g_max = 0.54 mm) with room for the journal genuinely accepts it; there are no relations between faces to reject anything, which is the whole point of matching a group. The tool reports this honestly as many matches rather than guessing; ranking or asking for one more face (the pinion's shoulder) is the remedy. For comparison, the record in `fixtures/lathe_pinion_journal/truth.json` notes that selecting the pinion's r = 11 journal (faces 14, 15, fully in contact in situ) gives exactly the 3 body bores. The r = 4 journal is also why the self-check reads `not_applicable` here: in situ only 25 % of it lies in its bore, below `overlap_min`.

## 5. Findings about the supplied model

Checked on `WM290V_RedrawStart.stp` with OCCT 7.8 (cadquery-ocp 8.0.1.1); design section 11.

- **The chuck key is seated**, not lying aside: `Key.1` sits in `Pinion M1.8 10T.1`, tip flats 7.8 mm across in an 8.2 mm square socket (0.2 mm per side), tip 0.04 mm above the socket floor. This gives a free ground-truth check: the search must reproduce the key's in-situ contacts as a match on Pinion.1 at the identity pose (`run.json` → `self_check: pass`). The 3 pinions share one shape, so the expected answer is 3 matches, as in the brief's figure.
- **The key's tip has 8 symmetries, not 4**: relations between four flats cannot tell the key from itself flipped end-to-end. The flipped poses are geometrically aligned and only die on interference (the handle goes through the pinion), which is why the solid check is needed at all.
- **The motor `M90S B34` is a sheet model** (53 open shells, no solid), and the taper-lock bush has a **Ø20 pilot bore on a Ø24 motor shaft**: the pulley-on-motor-shaft scenario cannot be demonstrated on this file, so it uses a generated assembly. Sheet bodies are still matched, with `flags.unverified_interference = true`.
- **Pre-existing overlaps** unrelated to any mate: spindle ↔ adapter plate 6,945 mm³, headstock ↔ bed 1,932 mm³, fasteners and pins in holes. Interference is therefore checked against the matched target part(s) only, never against the whole assembly.
- **8 of 73 leaves are face-less** (CATIA sketches and points exported as `GEOMETRIC_SET`, e.g. `Main Body_Duplicated_4`); the loader skips them. 65 instances remain (`run.json` counts).
- **Real faces are split**: the key's r = 5 corner remnants are four faces on one cylinder, and the pinion journal is two faces (252, 253); faces are merged into logical faces when they are edge-adjacent on the same surface.

## 6. What breaks

| Limit | What happens | Seen in this repo |
|---|---|---|
| Under-constrained selections (one cylinder, one plane) | Every counterpart of the right size fits; one plane gives `DEGENERATE_SELECTION` and a ranked list | Lathe journal r = 4: 21 matches, precision 0.14 (below) |
| L-scaled bands on elongated selections | `g_max = 3 % L` grows with the selection: a 40 mm key tolerates 1.24 mm of clearance, so a slightly wider slot also "fits" | Fixture distractors are sized beyond the band; a distractor inside it would be a false positive |
| Sliding threshold is a ratio | `slide_rel = 0.25` separates keys (≤ 0.35 of their guide) from slides (≥ 0.68) in every case here; a fit near the threshold (a long key in a short pocket with room to shuffle) can flip | D-bore pulley reads SLIDING (0.70); correct here, debatable for a pulley with a set screw |
| Freeform faces (true B-splines) | Skipped when other faces fix the pose; `UNSUPPORTED_SELECTION` if only freeform is selected | Not exercised by the scenarios |
| Threads, gear teeth (higher pairs) | Not matched (no tangency relations) | Pinion teeth are ignored |
| Sheet-body targets | Matched, but interference cannot be checked; flagged `unverified_interference` | Lathe motor (no run here matches it) |
| Unilateral contact | Mobility is computed as if contacts were bilateral; the travel walk, not the Jacobian, finds that a bottomed key can only withdraw | |
| OCCT booleans | `BRepAlgoAPI_Common` sometimes returns an empty result for deeply interfering poses (seen on the flipped lathe key: 0 mm³ at one pose, ≈3,700 mm³ at ±0.85 mm) | Guarded: an empty common is confirmed at a nudged pose and the depth measured with the point classifier (fix 93e5f5c); `run.json` reports `interference_empty_booleans` |
| Large assemblies | Verification dominates: the three lathe runs take 56 s, 195 s, 196 s, of which loading and indexing the lathe is ≈18 s | Pairs are local (k-d tree), but shapes are not cached across runs or parallelised |

**Fixes made during evaluation** (each with a regression test; commit hashes in the git log):

1. **Seating at true contact** (f923bae, 54e174b, d0c80f3). The key used to bottom out where the penetration reached `i_max` = 0.1 mm (≈5 mm³ common volume), because the checker could not tell a shallow penetration from touching. Seating and travel now stop at `lin_tol` (true contact), and acceptance still allows `i_max`. Lathe after the fix: seated interference volume 0.085 mm³ (was 5.02), withdrawal travel 3.36 mm (was 3.45). A grid-missed zero-play seat (the keyed shaft's exact-length key) is found by a depth-guided pattern search.
2. **OCCT empty-boolean hardening** (93e5f5c, 695e857), above.
3. **Nearest-counterpart completion** (fe5aab6). Completion accepted every parallel wall within `2·g_max`; on the chuck body's stepped jaw slots a second wall 2–3 mm away joined and the least-squares pose was pulled between the two, so the true slots failed the gap check (lathe jaw: `NO_MATCH`). Completion now keeps only counterparts within `ε_exact + lin_tol` of the nearest one, with one pose constraint per selected face.

**Fixture changes made during evaluation** (3400a6c), because two generated assemblies did not physically have the mates their truth stated:

- *Vice with clearance:* 0.10 mm per side was below `ε_exact` = 0.2 % of L = 0.145 mm for the jaw selection (L ≈ 72.6 mm), so the pipeline correctly flagged it as a modelled zero gap. The channel was widened from 20.2 to 20.4 mm (0.2 mm per side, the lathe key's clearance). Bands were not touched.
- *Keyed shaft:* the hub was mounted on the shaft over the key pocket, so the in-situ key touched shaft and hub walls at once and the independent mates in the truth did not exist. The hub became a separate part; the shaft pocket was made 1 mm deeper (walls 4.46 mm, more than half the 7 mm key side, so `overlap_min` = 0.5 can be met); the hub keyway is 80 mm long so the inverted key can travel more than 2δ = 40 mm.

## 7. With another week

- **Freeform faces:** seed the pose from the analytic faces in the selection, then refine with point-to-surface ICP on the freeform ones and verify them by sampled distance.
- **Threads:** recognise threaded cylinders by nominal diameter and pitch (helical edges, or the modelled minor/major cylinders) and match them as one feature.
- **Higher pairs:** tangency relations (cylinder on plane, gear flank on flank) so cams and gears can be found.
- **PMI tolerances:** read AP242 dimensional tolerances and fits (H7/g6) where present, and use them instead of inferring exact vs clearance from the modelled gap (`modelled_zero_gap` exists only because CAD models usually carry nominal sizes).
- **Interactive selection:** a FreeCAD macro that sends the selected `FaceN` list to `automate match --faces-freecad` and colours the results back into the document.
- **Ranking under-constrained selections:** a learned re-ranker (or simply in-situ contact statistics from the assembly itself) for single-face selections, so that the r = 4 journal lists the three body bores first.
- **Speed:** cache featurised shapes across runs, check interference per shape pair once, and verify instances in parallel; the lathe runs spend most of their time in OCCT booleans.
