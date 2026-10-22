"""Typed configuration. Every threshold lives in config/default.yaml, never in code."""
from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict, dataclass, fields
from pathlib import Path

import yaml

DEFAULT_CONFIG = Path(__file__).resolve().parent.parent / "config" / "default.yaml"


@dataclass(frozen=True)
class Bands:
    """Tolerance bands for one selection, scaled by its feature size L (design 8.3)."""

    L: float
    lin_tol: float
    ang_tol: float  # radians
    eps_exact: float
    g_max: float
    i_max: float
    overlap_min: float
    slide_abs: float
    slide_rel: float
    sigma_tol: float

    def delta(self, extent_along_u: float) -> float:
        """Minimum two-sided travel that counts as sliding along a direction."""
        return max(self.slide_abs, self.slide_rel * extent_along_u)

    def as_dict(self) -> dict[str, float]:
        return asdict(self)


@dataclass(frozen=True)
class Config:
    lin_tol: float
    ang_tol: float
    sigma_tol: float
    tol_canonical: float
    exact_gap_abs: float
    exact_gap_rel: float
    clearance_abs: float
    clearance_rel: float
    interference_abs: float
    interference_rel: float
    common_volume_rel: float
    overlap_min: float
    slide_abs: float
    slide_rel: float
    travel_max_L: float
    n_samples_per_face: int
    mesh_linear_deflection: float
    mesh_angular_deflection: float
    include_self_shape: bool
    max_hypotheses_per_instance: int
    max_rejections_logged: int

    def bands(self, L: float, model_tol: float = 0.0) -> Bands:
        return Bands(
            L=L,
            lin_tol=max(self.lin_tol, 10.0 * model_tol),
            ang_tol=math.radians(self.ang_tol),
            eps_exact=max(self.exact_gap_abs, self.exact_gap_rel * L),
            g_max=max(self.clearance_abs, self.clearance_rel * L),
            i_max=max(self.interference_abs, self.interference_rel * L),
            overlap_min=self.overlap_min,
            slide_abs=self.slide_abs,
            slide_rel=self.slide_rel,
            sigma_tol=self.sigma_tol,
        )

    def digest(self) -> str:
        return hashlib.sha256(json.dumps(asdict(self), sort_keys=True).encode()).hexdigest()[:12]


def load_config(path: str | Path | None = None) -> Config:
    data = yaml.safe_load(Path(path or DEFAULT_CONFIG).read_text()) or {}
    names = {f.name for f in fields(Config)}
    unknown, missing = set(data) - names, names - set(data)
    if unknown or missing:
        raise ValueError(f"config keys: unknown={sorted(unknown)} missing={sorted(missing)}")
    return Config(**data)
