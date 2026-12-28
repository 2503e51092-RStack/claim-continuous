"""Shared data structures, constants, and pre-registration manifest validation."""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from enum import Enum
from typing import Any, Dict


class Disposition(str, Enum):
    """Terminal or continuation decision states for sequential continuous gating."""

    CONFIRMED = "CONFIRMED"
    REDESIGN = "REDESIGN"
    DEAD_END = "DEAD_END"
    PURSUE = "PURSUE"


@dataclass(frozen=True)
class ClaimConfig:
    """Immutable pre-registered configuration for a continuous-KPI campaign."""

    delta_0: float
    p_floor: float
    alpha: float = 0.02
    n_looks: int = 3
    spending_function: str = "obf"
    n_max: int = 5000
    judge_version: str = "v1"

    def __post_init__(self) -> None:
        if not (0.0 < self.alpha < 0.5):
            raise ValueError(f"alpha must be in (0, 0.5), got {self.alpha}")
        if not (0.0 <= self.p_floor <= 1.0):
            raise ValueError(f"p_floor must be in [0, 1], got {self.p_floor}")
        if self.n_looks < 1:
            raise ValueError(f"n_looks must be >= 1, got {self.n_looks}")
        if self.n_max < 1:
            raise ValueError(f"n_max must be >= 1, got {self.n_max}")
        if self.spending_function not in ("obf", "pocock", "fixed"):
            raise ValueError(f"Unsupported spending_function: {self.spending_function!r}")
        if not str(self.judge_version).strip():
            raise ValueError("judge_version must be a non-empty string.")

    def manifest_hash(self) -> str:
        payload = json.dumps(asdict(self), sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(payload).hexdigest()


@dataclass(frozen=True)
class GateResult:
    """Evaluation outcome at a single checkpoint look."""

    margin_lcb: float
    guardrail_lcb: float
    alpha_spent: float
    pass_margin: bool
    pass_guardrail: bool
    disposition: Disposition


def validate_preregistered_manifest(cfg: ClaimConfig, manifest: Dict[str, Any]) -> None:
    """Verify immutable pre-registered constants (`delta_0`, `p_floor`, `judge_version`) against manifest."""
    for key in ("delta_0", "p_floor", "judge_version"):
        if key not in manifest:
            raise KeyError(f"Pre-registration manifest missing required key: {key!r}")
    if float(manifest["delta_0"]) != float(cfg.delta_0):
        raise ValueError(f"delta_0 mismatch: config={cfg.delta_0} != manifest={manifest['delta_0']}")
    if float(manifest["p_floor"]) != float(cfg.p_floor):
        raise ValueError(f"p_floor mismatch: config={cfg.p_floor} != manifest={manifest['p_floor']}")
    if str(manifest["judge_version"]) != str(cfg.judge_version):
        raise ValueError(
            f"judge_version mismatch: config={cfg.judge_version!r} != manifest={manifest['judge_version']!r}"
        )
    if "manifest_hash" in manifest and manifest["manifest_hash"] != cfg.manifest_hash():
        raise ValueError("Pre-registration manifest_hash mismatch (config mutated after freeze).")
