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

from automate.geometry import transform_points  # noqa: E402
from automate.model import Instance, Match, Rejection  # noqa: E402

# Presentation constants (rendering only; no matching tolerance lives here).
GREY = (0.70, 0.71, 0.74, 0.25)          # target instances: see-through so the matched faces inside show
CONTEXT = (0.62, 0.63, 0.66, 0.07)       # other assembly instances near the matches: faint context
GREEN = (0.10, 0.75, 0.25, 0.85)         # the selected faces on the posed part
GHOST = (0.35, 0.45, 0.70, 0.30)         # the posed part (ghost)
PALETTE = [(0.90, 0.30, 0.20), (0.20, 0.45, 0.90), (0.95, 0.65, 0.10), (0.60, 0.25, 0.80),
           (0.10, 0.70, 0.75), (0.85, 0.20, 0.55), (0.45, 0.65, 0.15), (0.55, 0.35, 0.20)]
# Draw order: context, target bodies, ghost part, selection, matched faces (opaque, last).
LAYER = {"context": 0, "target": 1, "ghost": 2, "selection": 3, "matched": 4}
CONTEXT_MAX_TRIS = 60000                 # cap on context triangles (largest kept) for render speed
CONTEXT_RADIUS_REL = 0.75                # context region = match bbox padded by this x its size
AMBIENT = 0.35                           # Lambert shading: ambient + (1 - ambient) * |n . light|
VIEW_TILT = 0.30                         # preferred |cos| between view direction and motion axes
ZOOM_PAD_REL = 0.25                      # per-match render: padding around the part and its matched faces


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
    """Coloured meshes of the scene, each tagged with a draw `layer` (see LAYER)."""
    meshes: list[dict] = []

    def add(name, layer, rgba, v, t):
        meshes.append({"name": name, "layer": LAYER[layer], "verts": v, "tris": t, "rgba": np.array(rgba, float)})

    involved = sorted({iid for m in matches for iid in m.instances})
    for iid in involved:
        inst = instances[iid]
        add(f"{iid}", "target", GREY, *_mesh_of(inst, None, inst.world))
    for k, m in enumerate(matches):
        color = PALETTE[k % len(PALETTE)]
        for iid, fids in m.target_faces.items():
            inst = instances[iid]
            add(f"{iid}::match{k + 1}", "matched", (*color, 1.0), *_mesh_of(inst, fids, inst.world))
        add(f"ghost{k + 1}", "ghost", GHOST, *_mesh_of(part, None, m.transform))
        add(f"ghost{k + 1}::selection", "selection", GREEN, *_mesh_of(part, selected_face_ids, m.transform))
    if not matches:
        add("part", "ghost", GHOST, *_mesh_of(part, None, np.eye(4)))
        add("part::selection", "selection", GREEN, *_mesh_of(part, selected_face_ids, np.eye(4)))
    return [m for m in meshes if len(m["tris"])]


def context_meshes(instances: dict[str, Instance], exclude: set[str], lo: np.ndarray, hi: np.ndarray,
                   max_tris: int = CONTEXT_MAX_TRIS) -> list[dict]:
    """Faint meshes of the other instances whose triangles touch the box [lo, hi]; at most `max_tris`
    triangles in total (the largest are kept, they carry most of the silhouette)."""
    found = []
    for iid in sorted(instances):
        if iid in exclude:
            continue
        inst = instances[iid]
        v, t = _mesh_of(inst, None, inst.world)
        if not len(t) or np.any(v.min(axis=0) > hi) or np.any(v.max(axis=0) < lo):
            continue
        tv = v[t]
        keep = np.all((tv.max(axis=1) >= lo) & (tv.min(axis=1) <= hi), axis=1)
        if keep.any():
            t = t[keep]
            area = np.linalg.norm(np.cross(v[t[:, 1]] - v[t[:, 0]], v[t[:, 2]] - v[t[:, 0]]), axis=1)
            found.append((iid, v, t, area))
    if not found:
        return []
    areas = np.concatenate([a for *_, a in found])
    keep_all = np.zeros(len(areas), bool)
    keep_all[np.argsort(-areas, kind="stable")[:max_tris]] = True    # exactly the largest max_tris
    out, off = [], 0
    for iid, v, t, a in found:
        sel = keep_all[off:off + len(a)]
        off += len(a)
        if sel.any():
            out.append({"name": f"context::{iid}", "layer": LAYER["context"], "verts": v, "tris": t[sel],
                        "rgba": np.array(CONTEXT)})
    return out


def _fibonacci_sphere(n: int = 400) -> np.ndarray:
    i = np.arange(n) + 0.5
    phi = np.arccos(1 - 2 * i / n)
    th = np.pi * (1 + 5 ** 0.5) * i
    return np.stack([np.cos(th) * np.sin(phi), np.sin(th) * np.sin(phi), np.cos(phi)], axis=1)


def choose_view(axes: list[np.ndarray]) -> np.ndarray:
    """Unit view direction (camera -> scene) oblique to every motion axis: |cos| close to VIEW_TILT, so a
    part travelling along an axis is seen from the side with some depth, never end-on. Deterministic."""
    d = _fibonacci_sphere()
    pref = np.array([-0.55, 0.65, -0.52])                     # default iso-like view, slightly from above
    pref /= np.linalg.norm(pref)
    score = 0.15 * (1 - d @ pref)
    A = [a / np.linalg.norm(a) for a in axes if a is not None and np.linalg.norm(a) > 1e-9]
    if A:
        score = score + np.mean([np.abs(np.abs(d @ a) - VIEW_TILT) for a in A], axis=0)
    return d[int(np.argmin(score))]


def _camera(view: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    d = np.asarray(view, float) / np.linalg.norm(view)
    up0 = np.array([0.0, 0.0, 1.0]) if abs(d[2]) < 0.95 else np.array([0.0, 1.0, 0.0])
    right = np.cross(d, up0)
    right /= np.linalg.norm(right)
    up = np.cross(right, d)
    return d, right, up


def shade(rgb, normals: np.ndarray, light: np.ndarray, ambient: float = AMBIENT) -> np.ndarray:
    """Two-sided Lambert: per-triangle RGB = rgb * (ambient + (1 - ambient) |n . light|)."""
    k = ambient + (1 - ambient) * np.abs(normals @ (np.asarray(light) / np.linalg.norm(light)))
    return np.clip(np.asarray(rgb, float)[None, :3] * k[:, None], 0, 1)


def draw_order(meshes: list[dict]) -> list[dict]:
    """Meshes sorted by layer (stable): context first, matched faces last."""
    return sorted(meshes, key=lambda m: m.get("layer", LAYER["target"]))


def _draw(ax, meshes: list[dict], view: np.ndarray, box: tuple[np.ndarray, np.ndarray] | None) -> None:
    from matplotlib.collections import PolyCollection
    d, right, up = _camera(view)
    light = -d + 0.6 * up - 0.4 * right                       # from the viewer's upper left
    xs, ys = [], []
    for m in draw_order(meshes):
        v, t = m["verts"], m["tris"]
        if box is not None:
            tv = v[t]
            t = t[np.all((tv.max(axis=1) >= box[0]) & (tv.min(axis=1) <= box[1]), axis=1)]
        if not len(t):
            continue
        p = v[t]                                               # (m,3,3)
        n = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
        n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
        depth = (p @ d).mean(axis=1)
        order = np.argsort(-depth)                             # painter: far first
        p2 = np.stack([p @ right, p @ up], axis=2)[order]
        rgba = np.concatenate([shade(m["rgba"], n[order], light),
                               np.full((len(order), 1), float(m["rgba"][3]))], axis=1)
        ax.add_collection(PolyCollection(p2, facecolors=rgba, edgecolors=rgba if rgba[0, 3] >= 0.99 else "none",
                                         linewidths=0.2 if rgba[0, 3] >= 0.99 else 0))
        if box is None and m.get("layer") != LAYER["context"]:
            xs.append(p2[..., 0].ravel())
            ys.append(p2[..., 1].ravel())
    if box is not None:
        corners = np.array([[box[i][0], box[j][1], box[k][2]] for i in (0, 1) for j in (0, 1) for k in (0, 1)])
        xs, ys = [corners @ right], [corners @ up]
    if xs:
        x, y = np.concatenate(xs), np.concatenate(ys)
        cx, cy = (x.min() + x.max()) / 2, (y.min() + y.max()) / 2
        r = max(x.max() - x.min(), y.max() - y.min(), 1e-6) / 2 * 1.05
        ax.set_xlim(cx - r, cx + r)
        ax.set_ylim(cy - r, cy + r)
    ax.set_aspect("equal")
    ax.set_axis_off()


def write_glb(path: Path, meshes: list[dict]) -> None:
    scene = trimesh.Scene()
    for m in meshes:
        tm = trimesh.Trimesh(vertices=m["verts"], faces=m["tris"], process=False)
        tm.visual.face_colors = np.tile((np.asarray(m["rgba"]) * 255).astype(np.uint8), (len(m["tris"]), 1))
        scene.add_geometry(tm, node_name=m["name"], geom_name=m["name"])
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_bytes(scene.export(file_type="glb"))


def write_png(path: Path, meshes: list[dict], title: str,
              focus: tuple[np.ndarray, np.ndarray] | None = None, view: np.ndarray | None = None,
              panels: list[tuple[list[dict], str, tuple[np.ndarray, np.ndarray] | None]] | None = None,
              legend: list[tuple[str, tuple]] | None = None) -> None:
    """Shaded orthographic render. `panels` (meshes, subtitle, focus) replaces the single panel; every
    panel uses the same camera `view` (default: choose_view([]))."""
    from matplotlib.patches import Patch
    view = choose_view([]) if view is None else np.asarray(view, float)
    panels = [(ms, sub, _pad(box)) for ms, sub, box in (panels or [(meshes, "", focus)])]
    fig, axs = plt.subplots(1, len(panels), figsize=(7.5 * len(panels), 7.2), dpi=110, squeeze=False)
    for ax, (ms, sub, box) in zip(axs[0], panels):
        _draw(ax, ms, view, box)
        if sub:
            ax.set_title(sub, fontsize=9)
    fig.suptitle(title, fontsize=10)
    if legend:
        fig.legend(handles=[Patch(facecolor=c, edgecolor="none", label=lab) for lab, c in legend],
                   loc="lower center", ncol=min(len(legend), 2 * len(panels)), fontsize=8, frameon=False)
    fig.tight_layout(rect=(0, 0.06 if legend else 0, 1, 0.96))
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)


def _pad(box, rel: float = 0.1):
    if box is None:
        return None
    lo, hi = np.asarray(box[0], float), np.asarray(box[1], float)
    pad = rel * max(float(np.max(hi - lo)), 1.0)
    return lo - pad, hi + pad


def _bbox(meshes: list[dict]) -> tuple[np.ndarray, np.ndarray]:
    v = np.vstack([m["verts"][np.unique(m["tris"])] for m in meshes]) if meshes else np.zeros((1, 3))
    return v.min(axis=0), v.max(axis=0)


def withdraw_direction(m: Match, part: Instance, selected_face_ids: list[int]) -> np.ndarray:
    """Direction to pull the part out of its seat for the exploded panel: the travel direction with the
    longer free travel; else away from the selected faces' mean outward normal; else the part's long axis."""
    best = max(m.travel, key=lambda tr: max(tr.t_plus, tr.t_minus), default=None)
    if best is not None and max(best.t_plus, best.t_minus) > 0:
        u = np.asarray(best.direction, float)
        return u if best.t_plus >= best.t_minus else -u
    R = m.transform[:3, :3]
    sel = [f for f in part.faces if f.face_id in selected_face_ids]
    if sel:
        n = sum((f.normals * f.weights[:, None]).sum(axis=0) for f in sel)
        tot = sum(f.area for f in sel)
        if np.linalg.norm(n) > 0.3 * tot:
            return -(R @ n) / np.linalg.norm(n)
    v = np.vstack([f.verts for f in part.faces]) if part.faces else np.eye(3)
    _, _, vt = np.linalg.svd(v - v.mean(axis=0), full_matrices=False)
    return R @ vt[0]


def _legend(matches: list[Match], ks: list[int]) -> list[tuple[str, tuple]]:
    items = [("selected faces (posed part)", GREEN[:3]), ("posed part (ghost)", GHOST[:3]),
             ("target part (see-through)", GREY[:3])]
    for k in ks[:4]:
        m = matches[k]
        segs = [x for x in m.instances[0].split("/") if x and not x.startswith("=>")]
        name = segs[-1] if segs else m.instances[0]
        items.append((f"match {k + 1}: {name[:28] + '...' if len(name) > 31 else name}", PALETTE[k % len(PALETTE)]))
    if len(ks) > 4:
        items.append((f"... {len(ks) - 4} more matches", (1, 1, 1)))
    return items


def render_all(out_dir: Path, part: Instance, selected_face_ids: list[int], matches: list[Match],
               instances: dict[str, Instance]) -> list[Path]:
    out_dir = Path(out_dir)
    meshes = scene_meshes(part, selected_face_ids, matches, instances)
    paths = [out_dir / "scene.glb", out_dir / "render_overview.png"]
    write_glb(paths[0], meshes)
    involved = {iid for m in matches for iid in m.instances}
    focus_meshes = [x for x in meshes if x["layer"] in (LAYER["ghost"], LAYER["matched"])] or meshes
    lo, hi = _bbox(focus_meshes)
    r = CONTEXT_RADIUS_REL * float(np.max(hi - lo))
    ctx = context_meshes(instances, involved, lo - r, hi + r) if matches else []
    axes = [withdraw_direction(m, part, selected_face_ids) for m in matches]
    write_png(paths[1], ctx + meshes,
              f"{len(matches)} match(es)\nposed part = blue ghost, its selected faces = green, "
              "matched target faces = one colour per match", view=choose_view(axes),
              legend=_legend(matches, list(range(len(matches)))))
    for k, m in enumerate(matches):
        tag = f"match{k + 1}"
        own = [x for x in meshes
               if x["name"].endswith("::" + tag) or x["name"] in (f"ghost{k + 1}", f"ghost{k + 1}::selection")]
        targets = [x for x in meshes if x["name"] in m.instances]
        u = axes[k]
        sel_v = np.vstack([x["verts"] for x in own if x["name"].endswith("::selection")] or [np.zeros((1, 3))])
        ext = float(np.ptp(sel_v @ u)) if len(sel_v) > 1 else 0.0
        mv = [x for x in own if x["layer"] == LAYER["matched"]]
        mext = float(np.ptp(np.vstack([x["verts"][np.unique(x["tris"])] for x in mv]) @ u)) if mv else 0.0
        size = float(np.max(_bbox(own)[1] - _bbox(own)[0]))
        shift = max(0.5 * (ext + mext) + 0.25 * ext, 0.1 * size)
        moved = [{**x, "verts": x["verts"] + shift * u} if x["layer"] in (LAYER["ghost"], LAYER["selection"]) else x
                 for x in own]
        flo, fhi = _pad(_bbox(own), ZOOM_PAD_REL)
        elo, ehi = _pad(_bbox(moved), ZOOM_PAD_REL)
        rr = 0.5 * float(np.max(fhi - flo))
        lctx = context_meshes(instances, involved, flo - rr, fhi + rr)
        tr = "; ".join(f"free travel {t.t_minus:.2f} mm / {t.t_plus:.2f} mm (- / + along the axis)"
                       for t in m.travel) or "no free travel"
        p = out_dir / f"render_match_{k + 1}.png"
        write_png(p, [], f"match {k + 1}: {', '.join(m.instances)}\n{m.verdict.value}, {m.motion.value}, {tr}",
                  view=choose_view([u]), legend=_legend(matches, [k]),
                  panels=[(lctx + targets + own, "seated (as found)", (flo, fhi)),
                          (targets + moved, f"exploded: part withdrawn {shift:.1f} mm along the free direction",
                           (np.minimum(flo, elo), np.maximum(fhi, ehi)))])
        paths.append(p)
    return paths
