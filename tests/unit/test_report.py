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
