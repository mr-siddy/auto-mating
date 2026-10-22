"""Shared data model. Plain dataclasses + numpy; no OCP imports.

Frames: geometry inside FaceFeature/LogicalFace/Instance is in the PART frame unless a function
says otherwise. Instance.world maps part -> world. A Hypothesis pose maps the SELECTED part's frame
-> world.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any

import numpy as np

ANALYTIC = ("plane", "cylinder", "cone", "sphere")  # matchable surface types


@dataclass(frozen=True, eq=False)
class Surface:
    """Analytic surface description.

    stype      "plane" | "cylinder" | "cone" | "sphere" | "torus" | "freeform"
    point      plane: a point on it | cylinder: a point on the axis | cone: apex | sphere: centre
               | torus/freeform: face centroid
    direction  plane: OUTWARD unit normal | cylinder: unit axis (sign arbitrary)
               | cone: unit axis from apex towards the opening | sphere/torus/freeform: None
    size       cylinder/sphere: radius | cone: half-angle (radians, > 0) | otherwise None
    convexity  +1 convex (shaft, ball, male cone) | -1 concave (hole, socket) | 0 plane/unknown
    """

    stype: str
    point: np.ndarray
    direction: np.ndarray | None
    size: float | None
    convexity: int


@dataclass(frozen=True, eq=False)
class FaceFeature:
    face_id: int                 # 0-based TopExp.MapShapes(FACE) index in its part
    surface: Surface
    area: float
    centroid: np.ndarray         # (3,)
    verts: np.ndarray            # (n,3) mesh vertices
    tris: np.ndarray             # (m,3) int, wound so the triangle normal points OUTWARD
    samples: np.ndarray          # (k,3) area-weighted sample points on the face
    weights: np.ndarray          # (k,) sample areas, summing to `area`
    normals: np.ndarray          # (k,3) outward unit normals at the samples


@dataclass(frozen=True, eq=False)
class LogicalFace:
    """One or more edge-adjacent faces of a part lying on the same analytic surface."""

    lid: int
    members: tuple[int, ...]     # face_ids
    surface: Surface
    area: float
    verts: np.ndarray
    tris: np.ndarray
    samples: np.ndarray
    weights: np.ndarray
    normals: np.ndarray
    lo: np.ndarray               # bbox min of verts
    hi: np.ndarray               # bbox max of verts


@dataclass(eq=False)
class Instance:
    instance_id: str             # unique path below the root, e.g. "TOS Svitavy 125.1/Assem1.1/Key.1"
    product: str
    world: np.ndarray            # (4,4) part -> world
    is_sheet: bool               # faces but no solid (e.g. a surface-model motor)
    shape: Any                   # OCP TopoDS_Shape in the part frame; opaque outside occ.py/verify.py
    faces: list[FaceFeature]
    logical: list[LogicalFace]
    face_to_lid: dict[int, int]
    model_tol: float
    volume: float
    area: float
    shape_key: str               # featurisation cache key (equal geometry in the same part frame)


@dataclass(frozen=True)
class Relation:
    """Pose-invariant relation between two surfaces, computed for an ORDERED pair (design 5)."""

    kind: str                    # e.g. "plane-plane", "axis-plane", "axis-axis", "sphere-plane"
    cos: float                   # angle measure (signed for plane-plane, absolute otherwise)
    dist: float | None           # signed offset / distance when defined, else None
    apex: float | None = None    # cone-cone apex separation along the shared axis


@dataclass(eq=False)
class Descriptor:
    selected: list[LogicalFace]          # part frame, natural orientation
    nodes: list[LogicalFace]             # complemented copies of `selected` (same order)
    node_face_ids: list[list[int]]       # original selected face ids per node
    relations: dict[tuple[int, int], Relation]  # every ordered pair i != j
    symmetries: list[tuple[int, ...]]    # node permutations preserving all relations (incl. identity)
    L: float                             # bbox diagonal of the selected faces
    skipped_face_ids: list[int]          # selected faces of unsupported type (torus/freeform)
    degenerate: bool                     # cannot fix a pose (e.g. a single plane)


class ReasonCode(str, Enum):
    RELATION_MISMATCH = "RELATION_MISMATCH"
    INCOMPLETE_COVERAGE = "INCOMPLETE_COVERAGE"
    GAP_OUT_OF_BAND = "GAP_OUT_OF_BAND"
    NORMALS_NOT_OPPOSED = "NORMALS_NOT_OPPOSED"
    LOW_OVERLAP = "LOW_OVERLAP"
    INTERFERENCE = "INTERFERENCE"
    DUPLICATE = "DUPLICATE"


REASON_ORDER = [
    ReasonCode.RELATION_MISMATCH,
    ReasonCode.INCOMPLETE_COVERAGE,
    ReasonCode.GAP_OUT_OF_BAND,
    ReasonCode.NORMALS_NOT_OPPOSED,
    ReasonCode.LOW_OVERLAP,
    ReasonCode.INTERFERENCE,
]


class Verdict(str, Enum):
    EXACT_FIT = "EXACT_FIT"
    SLIDING_FIT = "SLIDING_FIT"
    INTERFERENCE_FIT = "INTERFERENCE_FIT"


class Motion(str, Enum):
    FIXED = "FIXED"
    PRISMATIC = "PRISMATIC"
    REVOLUTE = "REVOLUTE"
    CYLINDRICAL = "CYLINDRICAL"
    PLANAR = "PLANAR"
    SPHERICAL = "SPHERICAL"
    OTHER = "OTHER"


class RunStatus(str, Enum):
    OK = "OK"
    NO_MATCH = "NO_MATCH"
    DEGENERATE_SELECTION = "DEGENERATE_SELECTION"
    UNSUPPORTED_SELECTION = "UNSUPPORTED_SELECTION"
    INPUT_ERROR = "INPUT_ERROR"


@dataclass(eq=False)
class Hypothesis:
    R: np.ndarray                                  # (3,3) selected part frame -> world
    p: np.ndarray                                  # (3,)
    corr: dict[int, list[tuple[str, int]]]         # node index -> [(instance_id, target lid)]
    rotation_fixed: bool                           # False: rotation about one axis was undetermined
    residual: float                                # max |pose constraint residual| (mm)

    @property
    def T(self) -> np.ndarray:
        T = np.eye(4)
        T[:3, :3] = self.R
        T[:3, 3] = self.p
        return T

    @property
    def instance_ids(self) -> list[str]:
        return sorted({iid for targets in self.corr.values() for iid, _ in targets})


@dataclass
class FaceEvidence:
    overlap: float               # fraction of the selected face's area in contact
    gap_mean: float              # signed, + = clearance, - = overlap (mm)
    gap_std: float
    gap_min: float
    gap_max: float
    normal_opposition: float     # mean of -(n_selected . n_target); 1 = perfectly opposed


@dataclass
class Evidence:
    per_node: dict[int, FaceEvidence]
    interference_volume: float | None    # None when not checked (sheet target)
    interference_depth: float | None
    unverified_interference: bool        # True if any target was a sheet body


@dataclass
class TravelInterval:
    direction: np.ndarray        # (3,) unit, world
    t_minus: float               # max travel along -direction from the seated pose (>= 0)
    t_plus: float                # max travel along +direction (>= 0)


@dataclass
class Match:
    instances: list[str]
    products: list[str]
    target_faces: dict[str, list[int]]                 # instance -> contacted face ids (its own numbering)
    correspondence: dict[int, list[tuple[str, int]]]   # selected face id -> [(instance, target face id)]
    transform: np.ndarray                              # (4,4) selected part -> world, seated pose
    verdict: Verdict
    motion: Motion
    flags: dict[str, bool]
    travel: list[TravelInterval]
    per_face: dict[int, FaceEvidence]                  # keyed by selected face id (first member of node)
    interference_volume: float | None
    score: float


@dataclass
class Rejection:
    reason: ReasonCode
    instances: list[str]
    target_faces: dict[str, list[int]]
    measured: dict[str, float] = field(default_factory=dict)
    thresholds: dict[str, float] = field(default_factory=dict)
