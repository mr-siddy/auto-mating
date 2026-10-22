"""Stages 5–6: candidate anchor pairs, pose hypotheses, completion and the interpretation-tree fallback."""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, Iterator

import numpy as np
from scipy.spatial import cKDTree

from automate.config import Bands, Config
from automate.descriptor import node_compatible, relation, relations_consistent
from automate.geometry import line_distance, make_T, transform_lf
from automate.model import (ANALYTIC, Descriptor, Hypothesis, Instance, LogicalFace, ReasonCode, Rejection,
                            Surface)
from automate.pose import rotation_candidates, solve_pose


@dataclass
class TargetFace:
    instance_id: str
    lid: int
    lf: LogicalFace          # WORLD frame


class TargetIndex:
    def __init__(self, instances: list[Instance], exclude: set[str]) -> None:
        self.faces: list[TargetFace] = []
        self._by_key: dict[tuple[str, int], int] = {}
        for inst in instances:
            if inst.instance_id in exclude:
                continue
            for lf in inst.logical:
                if lf.surface.stype not in ANALYTIC or len(lf.samples) == 0:
                    continue
                self._by_key[(inst.instance_id, lf.lid)] = len(self.faces)
                self.faces.append(TargetFace(inst.instance_id, lf.lid, transform_lf(lf, inst.world)))
        n = len(self.faces)
        self.inst_of = np.array([f.instance_id for f in self.faces], dtype=object)
        self.centers = np.array([(f.lf.lo + f.lf.hi) / 2 for f in self.faces]) if n else np.zeros((0, 3))
        self.radii = np.array([np.linalg.norm(f.lf.hi - f.lf.lo) / 2 for f in self.faces]) if n else np.zeros(0)
        pts = [f.lf.samples for f in self.faces]
        self._owner = np.concatenate([np.full(len(p), k) for k, p in enumerate(pts)]) if n else np.zeros(0, int)
        self._tree = cKDTree(np.vstack(pts)) if n else None
        self._center_tree = cKDTree(self.centers) if n else None
        self._compat_cache: dict[tuple, list[int]] = {}

    def lf(self, instance_id: str, lid: int) -> LogicalFace:
        return self.faces[self._by_key[(instance_id, lid)]].lf

    def index_of(self, instance_id: str, lid: int) -> int:
        return self._by_key[(instance_id, lid)]

    def compatible(self, node: Surface, bands: Bands) -> list[int]:
        key = (node.stype, node.convexity, None if node.size is None else round(node.size, 9), bands.g_max,
               bands.i_max, bands.ang_tol)
        if key not in self._compat_cache:
            self._compat_cache[key] = [k for k, f in enumerate(self.faces)
                                       if node_compatible(node, f.lf.surface, bands)]
        return self._compat_cache[key]

    def near_pairs(self, ia: list[int], ib: list[int], max_dist: float) -> list[tuple[int, int]]:
        if not ia or not ib:
            return []
        setb = np.zeros(len(self.faces), dtype=bool)
        setb[ib] = True
        rmax = float(self.radii.max())
        out = []
        for a in ia:
            for b in self._center_tree.query_ball_point(self.centers[a], max_dist + self.radii[a] + rmax):
                if b != a and setb[b] and self.inst_of[b] == self.inst_of[a]:
                    if np.linalg.norm(self.centers[a] - self.centers[b]) <= max_dist + self.radii[a] + self.radii[b]:
                        out.append((a, b))
        return sorted(out)

    def faces_near(self, pts: np.ndarray, radius: float) -> list[int]:
        if self._tree is None or len(pts) == 0:
            return []
        hits = self._tree.query_ball_point(np.atleast_2d(pts), radius)
        return sorted({int(self._owner[h]) for row in hits for h in row})
