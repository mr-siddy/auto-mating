# T05 — Report: JSON outputs and renders (Wave 1, parallel)

**Design sections:** 10.
**Owns:** `automate/report.py`, `tests/unit/test_report.py`.
**Uses (read-only):** `automate/model.py`, `automate/geometry.py`, `tests/helpers.py`. No OCCT (meshes come from `FaceFeature.verts/tris`).

Public API (fixed; T08 calls it):

```python
PALETTE: list[tuple[float, float, float]]                  # match colours (selection is green)
def to_jsonable(obj) -> object                              # dataclasses, enums, numpy -> JSON types
def write_results(out_dir: Path, run: dict, selection: dict, matches: list[Match],
                  rejections: list[Rejection], rejection_counts: dict[str, int]) -> None
#   writes matches.json {"run", "selection", "matches"}, rejections.json {"run", "counts", "rejections"}, run.json
def scene_meshes(part: Instance, selected_face_ids: list[int], matches: list[Match],
                 instances: dict[str, Instance]) -> list[dict]
#   each dict: {"name", "verts" (n,3) world, "tris" (m,3), "rgba" (4,) floats 0..1}
def write_glb(path: Path, meshes: list[dict]) -> None
def write_png(path: Path, meshes: list[dict], title: str, focus: tuple[np.ndarray, np.ndarray] | None = None) -> None
def render_all(out_dir: Path, part: Instance, selected_face_ids: list[int], matches: list[Match],
               instances: dict[str, Instance]) -> list[Path]  # scene.glb, render_overview.png, render_match_<k>.png
```

Scene contents: for every instance that appears in a match, its full mesh in light grey and its contacted faces in that match's colour; for every match a ghost of the selected part at `match.transform` (alpha 0.35) with the selected faces in green (alpha 0.9). Instances not involved in any match are not drawn (the lathe has 64 parts; drawing all is unreadable).

---

### Task 5.1: JSON writing

- [ ] **Step 1: Write the failing test `tests/unit/test_report.py`**

```python
import json

import numpy as np
import pytest

from automate.model import (FaceEvidence, FaceFeature, Instance, Match, Motion, ReasonCode, Rejection,
                            TravelInterval, Verdict)
from automate.report import render_all, scene_meshes, to_jsonable, write_glb, write_png, write_results
from tests.helpers import plane_patch


def _instance(iid: str, offset) -> Instance:
    lfs = [plane_patch(np.array(offset, float) + [0, 0, 0], [0, 0, 1], 10, 10, lid=0, members=(0,)),
           plane_patch(np.array(offset, float) + [5, 0, -5], [1, 0, 0], 10, 10, lid=1, members=(1,))]
    feats = [FaceFeature(i, lf.surface, lf.area, lf.samples.mean(axis=0), lf.verts, lf.tris, lf.samples,
                         lf.weights, lf.normals) for i, lf in enumerate(lfs)]
    return Instance(iid, iid, np.eye(4), False, None, feats, lfs, {0: 0, 1: 1}, 1e-7, 1.0, 1.0, iid)


def _match(iid: str) -> Match:
    T = np.eye(4)
    T[:3, 3] = [0, 0, 1]
    fe = FaceEvidence(0.9, 0.2, 0.0, 0.2, 0.2, 1.0)
    return Match([iid], [iid], {iid: [0, 1]}, {0: [(iid, 0)], 1: [(iid, 1)]}, T, Verdict.EXACT_FIT,
                 Motion.PRISMATIC, {"modelled_zero_gap": False}, [TravelInterval(np.array([0, 0, 1.0]), 0.0, 4.5)],
                 {0: fe, 1: fe}, 0.0, 0.97)


def test_to_jsonable_handles_numpy_enums_dataclasses():
    out = to_jsonable({"a": np.float64(1.5), "b": np.arange(3), "v": Verdict.EXACT_FIT, "m": _match("X")})
    s = json.dumps(out)
    assert '"EXACT_FIT"' in s and out["b"] == [0, 1, 2] and out["m"]["transform"][2][3] == 1.0


def test_write_results_files_and_schema(tmp_path):
    rej = Rejection(ReasonCode.LOW_OVERLAP, ["Y"], {"Y": [3]}, {"overlap": 0.1}, {"overlap_min": 0.5})
    write_results(tmp_path, {"status": "OK"}, {"face_ids": [0, 1]}, [_match("X")], [rej], {"LOW_OVERLAP": 7})
    m = json.loads((tmp_path / "matches.json").read_text())
    assert set(m) == {"run", "selection", "matches"}
    mm = m["matches"][0]
    for k in ("rank", "instances", "products", "target_faces", "correspondence", "transform", "verdict",
              "motion", "flags", "travel", "per_face", "interference_volume", "score"):
        assert k in mm
    assert mm["rank"] == 1 and mm["target_faces"] == {"X": [0, 1]}
    r = json.loads((tmp_path / "rejections.json").read_text())
    assert r["counts"] == {"LOW_OVERLAP": 7} and r["rejections"][0]["reason"] == "LOW_OVERLAP"
    assert json.loads((tmp_path / "run.json").read_text())["status"] == "OK"


def test_scene_and_renders(tmp_path):
    part = _instance("PART", [0, 0, 0])
    inst = {"X": _instance("X", [30, 0, 0])}
    meshes = scene_meshes(part, [0], [_match("X")], inst)
    names = [m["name"] for m in meshes]
    assert any(n.startswith("X") for n in names) and any("ghost" in n for n in names)
    assert all(m["verts"].shape[1] == 3 and m["tris"].shape[1] == 3 and len(m["rgba"]) == 4 for m in meshes)
    write_glb(tmp_path / "scene.glb", meshes)
    write_png(tmp_path / "r.png", meshes, "test")
    assert (tmp_path / "scene.glb").stat().st_size > 0 and (tmp_path / "r.png").stat().st_size > 0
    paths = render_all(tmp_path / "out", part, [0], [_match("X")], inst)
    assert [p.name for p in paths] == ["scene.glb", "render_overview.png", "render_match_1.png"]
```

- [ ] **Step 2: Run to verify it fails**

Run: `$PY -m pytest -q tests/unit/test_report.py`
Expected: FAIL with `ModuleNotFoundError: No module named 'automate.report'`.

- [ ] **Step 3: Write `automate/report.py`**

```python
"""Stage 10: JSON outputs, GLB scene and PNG renders (design 10)."""
from __future__ import annotations

import dataclasses
import json
from enum import Enum
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import trimesh  # noqa: E402
from mpl_toolkits.mplot3d.art3d import Poly3DCollection  # noqa: E402

from automate.geometry import transform_points  # noqa: E402
from automate.model import Instance, Match, Rejection  # noqa: E402

GREY = (0.78, 0.78, 0.80, 1.0)
GREEN = (0.10, 0.75, 0.25, 0.9)
GHOST = (0.55, 0.55, 0.60, 0.35)
PALETTE = [(0.90, 0.30, 0.20), (0.20, 0.45, 0.90), (0.95, 0.65, 0.10), (0.60, 0.25, 0.80),
           (0.10, 0.70, 0.75), (0.85, 0.20, 0.55), (0.45, 0.65, 0.15), (0.55, 0.35, 0.20)]


def to_jsonable(obj):
    if isinstance(obj, Enum):
        return obj.value
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return {f.name: to_jsonable(getattr(obj, f.name)) for f in dataclasses.fields(obj)}
    if isinstance(obj, dict):
        return {str(to_jsonable(k)) if not isinstance(k, str) else k: to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_jsonable(x) for x in obj]
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, Path):
        return str(obj)
    return obj


def _dump(path: Path, data) -> None:
    path.write_text(json.dumps(to_jsonable(data), indent=2, sort_keys=False))


def write_results(out_dir: Path, run: dict, selection: dict, matches: list[Match],
                  rejections: list[Rejection], rejection_counts: dict[str, int]) -> None:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ranked = [{"rank": k + 1, **to_jsonable(m)} for k, m in enumerate(matches)]
    _dump(out_dir / "matches.json", {"run": run, "selection": selection, "matches": ranked})
    _dump(out_dir / "rejections.json", {"run": run, "counts": rejection_counts, "rejections": rejections})
    _dump(out_dir / "run.json", run)


def _mesh_of(inst: Instance, face_ids: list[int] | None, T: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    verts, tris, off = [], [], 0
    for f in inst.faces:
        if face_ids is not None and f.face_id not in face_ids:
            continue
        if len(f.tris) == 0:
            continue
        verts.append(transform_points(T, f.verts))
        tris.append(f.tris + off)
        off += len(f.verts)
    if not verts:
        return np.zeros((0, 3)), np.zeros((0, 3), int)
    return np.vstack(verts), np.vstack(tris)


def scene_meshes(part: Instance, selected_face_ids: list[int], matches: list[Match],
                 instances: dict[str, Instance]) -> list[dict]:
    meshes: list[dict] = []
    involved = sorted({iid for m in matches for iid in m.instances})
    for iid in involved:
        inst = instances[iid]
        v, t = _mesh_of(inst, None, inst.world)
        meshes.append({"name": f"{iid}", "verts": v, "tris": t, "rgba": np.array(GREY)})
    for k, m in enumerate(matches):
        color = PALETTE[k % len(PALETTE)]
        for iid, fids in m.target_faces.items():
            inst = instances[iid]
            v, t = _mesh_of(inst, fids, inst.world)
            meshes.append({"name": f"{iid}::match{k + 1}", "verts": v, "tris": t, "rgba": np.array((*color, 1.0))})
        v, t = _mesh_of(part, None, m.transform)
        meshes.append({"name": f"ghost{k + 1}", "verts": v, "tris": t, "rgba": np.array(GHOST)})
        v, t = _mesh_of(part, selected_face_ids, m.transform)
        meshes.append({"name": f"ghost{k + 1}::selection", "verts": v, "tris": t, "rgba": np.array(GREEN)})
    if not matches:
        v, t = _mesh_of(part, None, np.eye(4))
        meshes.append({"name": "part", "verts": v, "tris": t, "rgba": np.array(GHOST)})
        v, t = _mesh_of(part, selected_face_ids, np.eye(4))
        meshes.append({"name": "part::selection", "verts": v, "tris": t, "rgba": np.array(GREEN)})
    return [m for m in meshes if len(m["tris"])]


def write_glb(path: Path, meshes: list[dict]) -> None:
    scene = trimesh.Scene()
    for m in meshes:
        tm = trimesh.Trimesh(vertices=m["verts"], faces=m["tris"], process=False)
        tm.visual.face_colors = np.tile((np.asarray(m["rgba"]) * 255).astype(np.uint8), (len(m["tris"]), 1))
        scene.add_geometry(tm, node_name=m["name"], geom_name=m["name"])
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_bytes(scene.export(file_type="glb"))


def write_png(path: Path, meshes: list[dict], title: str,
              focus: tuple[np.ndarray, np.ndarray] | None = None) -> None:
    fig = plt.figure(figsize=(9, 7), dpi=110)
    ax = fig.add_subplot(111, projection="3d")
    allv = np.vstack([m["verts"] for m in meshes]) if meshes else np.zeros((1, 3))
    lo, hi = focus if focus is not None else (allv.min(axis=0), allv.max(axis=0))
    pad = 0.1 * max(float(np.max(hi - lo)), 1.0)
    lo, hi = lo - pad, hi + pad
    for m in meshes:
        polys = m["verts"][m["tris"]]
        keep = np.all((polys >= lo).all(axis=2) & (polys <= hi).all(axis=2), axis=1) if focus is not None else slice(None)
        pc = Poly3DCollection(polys[keep], facecolor=tuple(m["rgba"]), edgecolor="none", linewidths=0)
        ax.add_collection3d(pc)
    c, r = (lo + hi) / 2, float(np.max(hi - lo)) / 2
    ax.set_xlim(c[0] - r, c[0] + r)
    ax.set_ylim(c[1] - r, c[1] + r)
    ax.set_zlim(c[2] - r, c[2] + r)
    ax.set_box_aspect((1, 1, 1))
    ax.view_init(elev=25, azim=-60)
    ax.set_title(title, fontsize=9)
    ax.set_axis_off()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def render_all(out_dir: Path, part: Instance, selected_face_ids: list[int], matches: list[Match],
               instances: dict[str, Instance]) -> list[Path]:
    out_dir = Path(out_dir)
    meshes = scene_meshes(part, selected_face_ids, matches, instances)
    paths = [out_dir / "scene.glb", out_dir / "render_overview.png"]
    write_glb(paths[0], meshes)
    write_png(paths[1], meshes, f"{len(matches)} match(es); selection green, each match its own colour")
    for k, m in enumerate(matches):
        sub = [x for x in meshes if x["name"].endswith(f"match{k + 1}") or x["name"].startswith(f"ghost{k + 1}")]
        v = np.vstack([x["verts"] for x in sub]) if sub else np.zeros((1, 3))
        p = out_dir / f"render_match_{k + 1}.png"
        write_png(p, meshes, f"match {k + 1}: {', '.join(m.instances)} — {m.verdict.value}, {m.motion.value}",
                  focus=(v.min(axis=0), v.max(axis=0)))
        paths.append(p)
    return paths
```

- [ ] **Step 4: Run tests**

Run: `$PY -m pytest -q tests/unit/test_report.py`
Expected: `3 passed`.

- [ ] **Step 5: Commit**

```bash
git add automate/report.py tests/unit/test_report.py
git commit -m "feat(report): JSON outputs, GLB scene and matplotlib renders

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```
