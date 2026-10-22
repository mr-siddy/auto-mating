"""Orchestration of stages 1–10 for one run: load, describe, search, verify, seat, classify,
de-duplicate, self-check, write outputs."""
from __future__ import annotations

import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from automate import occ
from automate.config import Bands, Config
from automate.dedupe import dedupe, score
from automate.descriptor import SelectionError, build_descriptor, choose_anchor
from automate.fit import shifted, travel_along
from automate.geometry import transform_lf
from automate.load import find_self_instances, load_assembly, load_part
from automate.model import (Descriptor, Hypothesis, Instance, Match, ReasonCode, Rejection, RunStatus,
                            TravelInterval)
from automate.motion import classify_motion, contact_rows, free_twists, translation_basis, verdict
from automate.report import render_all, write_results
from automate.search import TargetIndex, anchor_pairs, complete, generate
from automate.verify import InterferenceChecker, evaluate_contacts, overlap


@dataclass
class MatchResult:
    status: RunStatus
    matches: list[Match]
    rejections: list[Rejection]
    run: dict


class RejectionLog:
    def __init__(self, cap: int) -> None:
        self.cap = cap
        self.items: list[Rejection] = []
        self.counts: Counter[str] = Counter()
        self._per: Counter = Counter()

    def add(self, r: Rejection) -> None:
        self.counts[r.reason.value] += 1
        key = (tuple(r.instances), r.reason)
        if self._per[key] < self.cap:
            self.items.append(r)
            self._per[key] += 1


def _rej(reason: ReasonCode, h: Hypothesis, instances: dict[str, Instance], measured: dict | None = None,
         thresholds: dict | None = None) -> Rejection:
    tf: dict[str, list[int]] = {}
    for targets in h.corr.values():
        for iid, lid in targets:
            tf.setdefault(iid, []).extend(instances[iid].logical[lid].members)
    return Rejection(reason, h.instance_ids, {k: sorted(set(v)) for k, v in tf.items()},
                     {k: float(v) for k, v in (measured or {}).items()}, thresholds or {})


def _evaluate(h: Hypothesis, desc: Descriptor, index: TargetIndex, bands: Bands, cfg: Config,
              checker: InterferenceChecker, instances: dict[str, Instance]) -> Match | Rejection:
    n = len(desc.selected)
    targets = [[index.lf(iid, lid) for iid, lid in h.corr[k]] for k in range(n)]
    T = h.T
    sel_w = [transform_lf(s, T) for s in desc.selected]
    _, reason, measured = evaluate_contacts(sel_w, targets, bands)
    if reason in (ReasonCode.GAP_OUT_OF_BAND, ReasonCode.INTERFERENCE, ReasonCode.NORMALS_NOT_OPPOSED):
        return _rej(reason, h, instances, measured, bands.as_dict())
    J = np.vstack([contact_rows(t.surface, sw.samples, bands.L) for sw, ts in zip(sel_w, targets) for t in ts])
    N = free_twists(J, cfg.sigma_tol)
    motion = classify_motion(N)
    Tb = translation_basis(N)

    def min_ov(TT: np.ndarray) -> float:
        return min(overlap(transform_lf(s, TT), t) for s, t in zip(desc.selected, targets))

    def interferes(TT: np.ndarray) -> bool:
        return not checker.check(TT, h.instance_ids)[0]

    travels, two_sided = [], False
    tgt_v = np.vstack([t.verts for ts in targets for t in ts])
    for u in Tb.T:
        selv = np.vstack([transform_lf(s, T).verts for s in desc.selected]) @ u
        tv = tgt_v @ u
        tr = travel_along(min_ov, interferes, T, u, bands, cfg, (selv.min(), selv.max()), (tv.min(), tv.max()))
        if isinstance(tr, ReasonCode):
            return _rej(tr, h, instances)
        T = shifted(T, u, tr.seat)
        travels.append(TravelInterval(u, tr.seat - tr.s_lo, tr.s_hi - tr.seat))
        if tr.s_hi - tr.s_lo >= 2 * bands.delta(float(selv.max() - selv.min())):
            two_sided = True
    sel_w = [transform_lf(s, T) for s in desc.selected]
    ev, reason, measured = evaluate_contacts(sel_w, targets, bands)
    if reason is not None:
        return _rej(reason, h, instances, measured, bands.as_dict())
    gmin = min(e.gap_min for e in ev.values())
    gmax = max(e.gap_max for e in ev.values())
    v, r, flags = verdict(gmin, gmax, two_sided, bands)
    if r is not None:
        return _rej(r, h, instances, {"gap_min": gmin, "gap_max": gmax}, bands.as_dict())
    ok, vol, depth, unverified = checker.check(T, h.instance_ids)
    if not ok:
        return _rej(ReasonCode.INTERFERENCE, h, instances, {"depth": depth or 0.0, "volume": vol or 0.0},
                    {"i_max": bands.i_max})
    flags["unverified_interference"] = unverified
    tf: dict[str, list[int]] = {}
    corr_out: dict[int, list[tuple[str, int]]] = {}
    for k, tlist in h.corr.items():
        sel_fid = desc.node_face_ids[k][0]
        for iid, lid in tlist:
            members = instances[iid].logical[lid].members
            tf.setdefault(iid, []).extend(members)
            corr_out.setdefault(sel_fid, []).extend((iid, f) for f in members)
    per_face = {desc.node_face_ids[k][0]: e for k, e in ev.items()}
    return Match(
        instances=h.instance_ids, products=[instances[i].product for i in h.instance_ids],
        target_faces={k: sorted(set(v)) for k, v in tf.items()}, correspondence=corr_out, transform=T,
        verdict=v, motion=motion, flags=flags, travel=travels, per_face=per_face,
        interference_volume=vol, score=score(per_face, bands),
    )


def _self_check(desc: Descriptor, index: TargetIndex, self_ids: list[str], instances: dict[str, Instance],
                bands: Bands, matches: list[Match]) -> dict:
    rows = []
    for sid in self_ids:
        W = instances[sid].world
        h = complete(desc, W[:3, :3], W[:3, 3], True, {}, index, bands)
        if isinstance(h, Rejection):
            rows.append({"instance": sid, "status": "not_in_contact"})
            continue
        targets = [[index.lf(iid, lid) for iid, lid in h.corr[k]] for k in range(len(desc.selected))]
        _, reason, _ = evaluate_contacts([transform_lf(s, W) for s in desc.selected], targets, bands)
        if reason is not None:
            rows.append({"instance": sid, "status": "not_in_contact", "reason": reason.value})
            continue
        found = any(set(m.instances) == set(h.instance_ids) for m in matches)
        rows.append({"instance": sid, "contacts": h.instance_ids, "status": "pass" if found else "fail"})
    statuses = {r["status"] for r in rows}
    overall = "fail" if "fail" in statuses else ("pass" if "pass" in statuses else "not_applicable")
    return {"status": overall, "instances": rows}


def run_match(part_path, face_ids: list[int], assembly_path, out_dir: Path, cfg: Config,
              render: bool = True) -> MatchResult:
    out_dir = Path(out_dir)
    t0 = time.perf_counter()
    timings: dict[str, float] = {}
    run: dict = {"part": str(part_path), "assembly": str(assembly_path), "face_ids": list(face_ids),
                 "config_digest": cfg.digest(), "versions": occ.versions()}

    def tick(name: str, start: float) -> float:
        now = time.perf_counter()
        timings[name] = round(now - start, 3)
        return now

    def finish(status: RunStatus, matches: list[Match], rejlog: RejectionLog, selection: dict, extra: dict) -> MatchResult:
        run.update(extra)
        run["status"] = status.value
        run["timings_s"] = {**timings, "total": round(time.perf_counter() - t0, 3)}
        write_results(out_dir, run, selection, matches, rejlog.items, dict(rejlog.counts))
        return MatchResult(status, matches, rejlog.items, run)

    rejlog = RejectionLog(cfg.max_rejections_logged)
    try:
        part = load_part(part_path, cfg)
        t = tick("load_part", t0)
        instances = load_assembly(assembly_path, cfg)
        t = tick("load_assembly", t)
        desc = build_descriptor(part, list(face_ids), cfg)
    except SelectionError as e:
        status = RunStatus.UNSUPPORTED_SELECTION if "no supported faces" in str(e) else RunStatus.INPUT_ERROR
        return finish(status, [], rejlog, {"face_ids": list(face_ids)}, {"error": str(e)})
    except (occ.OccError, ValueError, KeyError, OSError) as e:
        return finish(RunStatus.INPUT_ERROR, [], rejlog, {"face_ids": list(face_ids)}, {"error": str(e)})

    by_id = {i.instance_id: i for i in instances}
    bands = cfg.bands(desc.L, part.model_tol)
    self_ids = find_self_instances(part, instances)
    index = TargetIndex(instances, set() if cfg.include_self_shape else set(self_ids))
    pair_cache: dict[tuple[int, int], list[tuple[int, int]]] = {}

    def count_pairs(i: int, j: int) -> int:
        pair_cache[(i, j)] = anchor_pairs(desc, index, i, j, bands)
        return len(pair_cache[(i, j)])

    anchor = choose_anchor(desc, bands, count_pairs)
    t = tick("index", t)
    checker = InterferenceChecker(part, by_id, cfg, bands)
    raw: list[Match] = []
    n_hyp = 0
    log_lines: list[str] = []
    for h in generate(desc, index, anchor, bands, cfg, log=log_lines.append, pairs=pair_cache.get(anchor)):
        if isinstance(h, Rejection):
            rejlog.add(h)
            continue
        n_hyp += 1
        r = _evaluate(h, desc, index, bands, cfg, checker, by_id)
        if isinstance(r, Rejection):
            rejlog.add(r)
        else:
            raw.append(r)
    t = tick("search_verify", t)
    matches, dups = dedupe(raw)
    for d in dups:
        rejlog.add(d)
    sc = _self_check(desc, index, self_ids, by_id, bands, matches) if self_ids else {"status": "not_applicable", "instances": []}
    t = tick("dedupe_selfcheck", t)
    selection = {"part": str(part_path), "face_ids": list(face_ids), "logical_faces": len(desc.nodes),
                 "node_face_ids": desc.node_face_ids, "skipped_face_ids": desc.skipped_face_ids,
                 "symmetries": len(desc.symmetries), "anchor": list(anchor), "L": desc.L,
                 "degenerate": desc.degenerate, "bands": bands.as_dict()}
    counts = {"instances": len(instances), "target_logical_faces": len(index.faces), "self_instances": self_ids,
              "hypotheses": n_hyp, "accepted": len(matches), "rejected": dict(rejlog.counts)}
    if desc.degenerate:
        status = RunStatus.DEGENERATE_SELECTION
    else:
        status = RunStatus.OK if matches else RunStatus.NO_MATCH
    if render:                                   # before finish() so run.json carries the render time
        render_all(out_dir, part, list(face_ids), matches, by_id)
        tick("render", t)
    return finish(status, matches, rejlog, selection, {"counts": counts, "self_check": sc, "log": log_lines})
