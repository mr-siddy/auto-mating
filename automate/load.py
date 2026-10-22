"""Stage 1: load STEP assemblies and parts into featurised Instances."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from automate import occ
from automate.config import Config
from automate.features import featurise_shape
from automate.model import Instance


def _shape_key(shape, stats: dict) -> str:
    box = occ.bbox(shape)
    lo, hi = box if box is not None else (np.zeros(3), np.zeros(3))
    return "|".join([str(int(stats["n_faces"])), f"{stats['volume']:.3f}", f"{stats['area']:.3f}",
                     *(f"{x:.3f}" for x in (*lo, *hi))])


def _make_instance(iid: str, product: str, shape, world: np.ndarray, cfg: Config, cache: dict) -> Instance | None:
    stats = occ.shape_stats(shape)
    if stats["n_faces"] == 0:
        return None
    key = _shape_key(shape, stats)
    if key not in cache:
        tol = occ.model_tolerance(shape)
        faces, logical, f2l = featurise_shape(shape, cfg, max(cfg.lin_tol, 10 * tol))
        cache[key] = (faces, logical, f2l, tol)
    faces, logical, f2l, tol = cache[key]
    return Instance(
        instance_id=iid, product=product, world=world, is_sheet=stats["n_solids"] == 0, shape=shape,
        faces=faces, logical=logical, face_to_lid=f2l, model_tol=tol, volume=stats["volume"],
        area=stats["area"], shape_key=key,
    )


def load_assembly(path, cfg: Config) -> list[Instance]:
    cache: dict = {}
    out = []
    for leaf in occ.read_assembly(path):
        inst = _make_instance(leaf.path, leaf.product, leaf.shape, leaf.world, cfg, cache)
        if inst is not None:
            out.append(inst)
    return out


def load_part(path, cfg: Config) -> Instance:
    shape = occ.read_part(path)
    inst = _make_instance("PART", Path(path).stem, shape, np.eye(4), cfg, {})
    if inst is None:
        raise ValueError(f"part has no faces: {path}")
    return inst


def find_self_instances(part: Instance, instances: list[Instance], rel_tol: float = 1e-4) -> list[str]:
    def close(a: float, b: float) -> bool:
        return abs(a - b) <= rel_tol * max(abs(a), abs(b), 1e-12)

    return [i.instance_id for i in instances
            if len(i.faces) == len(part.faces) and close(i.volume, part.volume) and close(i.area, part.area)]


def inspect_part(path, cfg: Config) -> list[dict]:
    part = load_part(path, cfg)
    rows = []
    for f in part.faces:
        s = f.surface
        rows.append({
            "face_id": f.face_id, "freecad": f"Face{f.face_id + 1}", "type": s.stype,
            "size": None if s.size is None else round(float(s.size), 6), "convexity": s.convexity,
            "area": round(f.area, 4), "centroid": [round(float(x), 4) for x in f.centroid],
            "logical_face": part.face_to_lid[f.face_id],
        })
    return rows


def extract_instance(assembly_path, instance_id: str, out_path) -> None:
    leaves = occ.read_assembly(assembly_path)
    for leaf in leaves:
        if leaf.path == instance_id:
            occ.write_step(leaf.shape, out_path)
            return
    near = [l.path for l in leaves if instance_id.split("/")[-1].split(".")[0] in l.path][:10]
    raise KeyError(f"instance {instance_id!r} not found; similar: {near or [l.path for l in leaves][:10]}")
