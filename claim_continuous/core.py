"""Shared data structures, constants, and pre-registration manifest validation."""
from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict, dataclass
from enum import Enum
from typing import Any, Dict


def _is_real_number(x: Any) -> bool:
    return not isinstance(x, bool) and isinstance(x, (int, float)) and math.isfinite(float(x))


def _is_strict_int(x: Any) -> bool:
    return not isinstance(x, bool) and isinstance(x, int)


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
        if not _is_real_number(self.delta_0):
            raise ValueError(f"delta_0 must be a finite real number, got {self.delta_0!r}")
        if not _is_real_number(self.p_floor) or not (0.0 <= float(self.p_floor) <= 1.0):
            raise ValueError(f"p_floor must be a finite number in [0, 1], got {self.p_floor!r}")
        if not _is_real_number(self.alpha) or not (0.0 < float(self.alpha) < 0.5):
            raise ValueError(f"alpha must be a finite number in (0, 0.5), got {self.alpha!r}")
        if not _is_strict_int(self.n_looks) or self.n_looks < 1:
            raise ValueError(f"n_looks must be an integer >= 1, got {self.n_looks!r}")
        if not _is_strict_int(self.n_max) or self.n_max < 1:
            raise ValueError(f"n_max must be an integer >= 1, got {self.n_max!r}")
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


def validate_preregistered_manifest(
    cfg: ClaimConfig,
    manifest: Dict[str, Any],
    require_hash: bool = True,
) -> None:
    """Verify immutable pre-registered constants and hash against the locked manifest."""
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
    for key in ("alpha", "n_looks", "spending_function", "n_max"):
        if key in manifest and getattr(cfg, key) != manifest[key]:
            raise ValueError(f"{key} mismatch: config={getattr(cfg, key)!r} != manifest={manifest[key]!r}")
    if require_hash and "manifest_hash" not in manifest:
        raise ValueError("Pre-registration manifest missing required 'manifest_hash'.")
    if "manifest_hash" in manifest and manifest["manifest_hash"] != cfg.manifest_hash():
        raise ValueError("Pre-registration manifest_hash mismatch (config mutated after freeze).")
