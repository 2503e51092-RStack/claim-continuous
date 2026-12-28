"""Thin wrapper around CLAIM's frozen train-fitted TextLengthSanitizer."""
from __future__ import annotations

import hashlib
import inspect
from typing import Optional, Sequence

import pandas as pd
import claim_core as C  # pinned frozen CLAIM core


def _df_fingerprint(df: pd.DataFrame) -> str:
    cols = ",".join(map(str, df.columns))
    payload = f"{len(df)}|{cols}".encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


class ContinuousSanitizer:
    """Wraps `claim_core.TextLengthSanitizer` with train-split fingerprint locking."""

    def __init__(self, confounder_cols: Sequence[str] = ("words_diff",), ridge_alpha: float = 1.0) -> None:
        self.confounder_cols = tuple(confounder_cols)
        self.ridge_alpha = float(ridge_alpha)
        self._inner = C.TextLengthSanitizer(confounder_cols=self.confounder_cols, ridge_alpha=self.ridge_alpha)
        self.train_fingerprint_: Optional[str] = None

    def fit_sanitizer(self, train_df: pd.DataFrame, feature_cols: Optional[Sequence[str]] = None) -> "ContinuousSanitizer":
        """Fit residualiser strictly on the declared training split and lock its fingerprint."""
        self.train_fingerprint_ = _df_fingerprint(train_df)
        self._inner.fit(train_df, feature_cols=feature_cols)
        return self

    def transform(self, df: pd.DataFrame, clip: bool = False) -> pd.DataFrame:
        """Residualise continuous scores without train-split leakage."""
        if self.train_fingerprint_ is None:
            raise RuntimeError("ContinuousSanitizer must be fit via fit_sanitizer() before transform().")
        if "clip" in inspect.signature(self._inner.transform).parameters:
            return self._inner.transform(df, clip=clip)
        return self._inner.transform(df)

    def to_manifest(self) -> dict:
        if self.train_fingerprint_ is None:
            raise RuntimeError("Cannot serialize unfitted ContinuousSanitizer.")
        return {
            "confounder_cols": list(self.confounder_cols),
            "ridge_alpha": self.ridge_alpha,
            "train_fingerprint": self.train_fingerprint_,
            "claim_core_version": getattr(C, "__version__", "frozen"),
        }

    def verify_train_fingerprint(self, train_df: pd.DataFrame) -> None:
        obs = _df_fingerprint(train_df)
        if self.train_fingerprint_ != obs:
            raise ValueError(f"Train fingerprint mismatch: fitted={self.train_fingerprint_} != observed={obs}")
