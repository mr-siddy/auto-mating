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
