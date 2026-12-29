"""Train-fitted uncentered slope-only confounder sanitizer with content fingerprinting.

Scope & limits:
- Fits a **degree-1 linear** slope (`score - C @ slope`, `ridge_alpha=0.0`, `clip=False`
  default). Nonlinear (quadratic, logarithmic, threshold) confounding is not removed.
- Does not import `rstack-claim` / `claim_core.py`; standalone implementation that avoids
  `v2.6.2`'s centered-residualization bug (`E[Z_train] @ slope` left in unequal-length
  residuals) and implicit `clip=True` default.
- When both arms (`A`, `B`) are residualized using the same fitted slope, pass `df_ref=df_a`
  to `slope_se_extra(df_b, col, df_ref=df_a)` so shared shift `(mean(C_B) - mean(C_A))`
  cancels properly instead of over-correcting.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd


def _df_fingerprint(df: pd.DataFrame) -> str:
    """Content-addressed SHA-256 over columns, dtypes, index, and row values."""
    row_hashes = pd.util.hash_pandas_object(df, index=True).to_numpy(dtype=np.uint64)
    h = hashlib.sha256()
    schema = "|".join(f"{c}:{dt}" for c, dt in zip(df.columns, df.dtypes))
    h.update(f"{len(df)}|{schema}|".encode("utf-8"))
    h.update(row_hashes.tobytes())
    return h.hexdigest()


def _is_valid_numeric_series(s: pd.Series) -> bool:
    return bool(pd.api.types.is_numeric_dtype(s.dtype) and not pd.api.types.is_bool_dtype(s.dtype))


@dataclass(frozen=True)
class _SanitizerParams:
    intercept: float
    slope_vec: List[float]
    slope_cov: List[List[float]]
    res_low_cap: float
    res_high_cap: float
    constant_confounder_mask: List[bool]


class ContinuousSanitizer:
    """Train-fitted uncentered slope-only linear sanitizer returning `score - C @ slope`.

    Preserves the true intercept even under unequal lengths (`E[words_diff] != 0`),
    hashes full DataFrame contents for train-split locking, and enforces explicit
    `clip` behavior (default `clip=False`).
    """

    def __init__(
        self,
        confounder_cols: Sequence[str] = ("words_diff",),
        ridge_alpha: float = 0.0,
        q_low: float = 0.01,
        q_high: float = 0.99,
    ) -> None:
        if isinstance(confounder_cols, (str, bytes)) or len(confounder_cols) == 0:
            raise ValueError("confounder_cols must be a non-empty sequence of column names.")
        if len(set(confounder_cols)) != len(confounder_cols):
            raise ValueError("confounder_cols contains duplicates.")
        if ridge_alpha < 0.0:
            raise ValueError(f"ridge_alpha must be >= 0, got {ridge_alpha}")
        if not (0.0 <= q_low < q_high <= 1.0):
            raise ValueError("q_low and q_high must satisfy 0.0 <= q_low < q_high <= 1.0.")

        self.confounder_cols = tuple(confounder_cols)
        self.ridge_alpha = float(ridge_alpha)
        self.q_low = float(q_low)
        self.q_high = float(q_high)
        self.train_fingerprint_: Optional[str] = None
        self.feature_cols_: List[str] = []
        self.params_: Dict[str, _SanitizerParams] = {}
        self.train_ids_: Optional[set] = None
        self.id_col_: Optional[str] = None

    def _confounder_matrix(self, df: pd.DataFrame) -> np.ndarray:
        cols = []
        for col in self.confounder_cols:
            if col not in df.columns:
                raise KeyError(f"Confounder column '{col}' missing from DataFrame.")
            if not _is_valid_numeric_series(df[col]):
                raise TypeError(f"Confounder column '{col}' must be non-boolean numeric.")
            vals = np.asarray(df[col].to_numpy(), dtype=float)
            bad = int((~np.isfinite(vals)).sum())
            if bad > 0:
                raise ValueError(f"Confounder column '{col}' contains {bad} missing/non-finite value(s).")
            cols.append(vals)
        return np.column_stack(cols)

    def fit_sanitizer(
        self,
        train_df: pd.DataFrame,
        feature_cols: Optional[Sequence[str]] = None,
        id_col: Optional[str] = None,
    ) -> "ContinuousSanitizer":
        """Fit uncentered slope-only residualizer strictly on `train_df` and lock content hash."""
        if len(train_df) < 2:
            raise ValueError("train_df must contain at least 2 rows.")
        if train_df.columns.duplicated().any():
            raise ValueError("train_df contains duplicate column names.")
        if id_col is not None:
            if id_col not in train_df.columns:
                raise KeyError(f"id_col '{id_col}' missing from train_df.")
            self.id_col_ = id_col
            self.train_ids_ = set(train_df[id_col].tolist())
        else:
            self.id_col_ = None
            self.train_ids_ = None

        C = self._confounder_matrix(train_df)
        n_fit, n_conf = C.shape
        c_stds = np.std(C, axis=0)
        const_mask = [bool(sd <= 1e-12) for sd in c_stds]
        active_idx = [j for j, is_c in enumerate(const_mask) if not is_c]

        if feature_cols is not None:
            target_cols = list(feature_cols)
        else:
            protected = {"id", "pair_id", "win", "winner", "label", "y", "target", "split"}
            conf_lower = {c.lower() for c in self.confounder_cols}
            if id_col is not None:
                conf_lower.add(id_col.lower())
            target_cols = [
                c for c in train_df.columns
                if str(c).lower() not in protected
                and str(c).lower() not in conf_lower
                and _is_valid_numeric_series(train_df[c])
            ]
        if not target_cols:
            raise ValueError("No numeric feature columns selected; pass feature_cols explicitly.")

        self.feature_cols_ = list(target_cols)
        self.params_ = {}

        for col in target_cols:
            if col not in train_df.columns:
                raise KeyError(f"Feature column '{col}' missing from train_df.")
            if not _is_valid_numeric_series(train_df[col]):
                raise TypeError(f"Feature column '{col}' must be non-boolean numeric.")
            y = np.asarray(train_df[col].to_numpy(), dtype=float)
            bad = int((~np.isfinite(y)).sum())
            if bad > 0:
                raise ValueError(f"Feature column '{col}' contains {bad} missing/non-finite value(s).")

            slopes = np.zeros(n_conf, dtype=float)
            slope_cov = np.zeros((n_conf, n_conf), dtype=float)
            if active_idx:
                C_act = C[:, active_idx]
                X = np.column_stack([np.ones(n_fit), C_act])
                if self.ridge_alpha > 0.0:
                    gram = X.T @ X
                    gram_reg = gram + np.diag([0.0] + [self.ridge_alpha] * len(active_idx))
                    coef = np.linalg.solve(gram_reg, X.T @ y)
                    inv_reg = np.linalg.inv(gram_reg)
                    cov_scale = inv_reg @ gram @ inv_reg
                else:
                    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
                    cov_scale = np.linalg.pinv(X.T @ X)
                intercept = float(coef[0])
                for k_act, j in enumerate(active_idx):
                    slopes[j] = float(coef[1 + k_act])
                yhat = X @ coef
                r_fit = y - yhat
                s2 = float(r_fit @ r_fit) / max(n_fit - (1 + len(active_idx)), 1)
                cov_act = cov_scale[1:, 1:] * s2
                for r_i, jr in enumerate(active_idx):
                    for c_i, jc in enumerate(active_idx):
                        slope_cov[jr, jc] = float(cov_act[r_i, c_i])
            else:
                intercept = float(np.mean(y))

            resid = y - (C @ slopes)
            self.params_[col] = _SanitizerParams(
                intercept=intercept,
                slope_vec=[float(b) for b in slopes],
                slope_cov=slope_cov.tolist(),
                res_low_cap=float(np.quantile(resid, self.q_low)),
                res_high_cap=float(np.quantile(resid, self.q_high)),
                constant_confounder_mask=const_mask,
            )

        self.train_fingerprint_ = _df_fingerprint(train_df)
        return self

    def transform(
        self,
        df: pd.DataFrame,
        clip: bool = False,
        check_disjoint: bool = True,
    ) -> pd.DataFrame:
        """Return `score - C @ slope` (honors `clip=False` explicitly; rejects missing inputs)."""
        if self.train_fingerprint_ is None:
            raise RuntimeError("ContinuousSanitizer must be fit via fit_sanitizer() before transform().")
        if df.columns.duplicated().any():
            raise ValueError("Input DataFrame contains duplicate column names.")
        if check_disjoint and self.id_col_ is not None and self.train_ids_ is not None:
            if self.id_col_ not in df.columns:
                raise KeyError(f"id_col '{self.id_col_}' missing from eval DataFrame.")
            overlap = self.train_ids_.intersection(df[self.id_col_].tolist())
            if overlap:
                raise ValueError(f"Train/eval overlap detected on '{self.id_col_}': {len(overlap)} shared ID(s).")

        C = self._confounder_matrix(df)
        out = pd.DataFrame(index=df.index)
        for col, p in self.params_.items():
            if col not in df.columns:
                raise KeyError(f"Feature column '{col}' missing from input DataFrame.")
            if not _is_valid_numeric_series(df[col]):
                raise TypeError(f"Feature column '{col}' must be non-boolean numeric.")
            y = np.asarray(df[col].to_numpy(), dtype=float)
            bad = int((~np.isfinite(y)).sum())
            if bad > 0:
                raise ValueError(f"Feature column '{col}' contains {bad} missing/non-finite value(s).")
            res = y - (C @ np.asarray(p.slope_vec, dtype=float))
            if clip:
                res = np.clip(res, p.res_low_cap, p.res_high_cap)
            out[col] = res
        return out

    def slope_se_extra(
        self,
        df: pd.DataFrame,
        col: str,
        df_ref: Optional[pd.DataFrame] = None,
    ) -> float:
        """Delta-method SE due to train-fitted slope uncertainty.

        When comparing two arms residualized on the same fitted slope, pass the control
        DataFrame as `df_ref` so the contrast uses `mean(C_eval) - mean(C_ref)` and shared
        confounder shifts cancel.
        """
        if self.train_fingerprint_ is None:
            raise RuntimeError("ContinuousSanitizer must be fit via fit_sanitizer() first.")
        if col not in self.params_:
            raise KeyError(f"Feature column '{col}' was not fitted.")
        C = self._confounder_matrix(df)
        if len(C) == 0:
            return 0.0
        mean_c = np.mean(C, axis=0)
        if df_ref is not None:
            C_ref = self._confounder_matrix(df_ref)
            if len(C_ref) > 0:
                mean_c = mean_c - np.mean(C_ref, axis=0)
        cov = np.asarray(self.params_[col].slope_cov, dtype=float)
        var_extra = float(mean_c @ cov @ mean_c)
        return float(np.sqrt(max(var_extra, 0.0)))

    def to_manifest(self) -> dict:
        if self.train_fingerprint_ is None:
            raise RuntimeError("Cannot serialize unfitted ContinuousSanitizer.")
        return {
            "confounder_cols": list(self.confounder_cols),
            "ridge_alpha": self.ridge_alpha,
            "q_low": self.q_low,
            "q_high": self.q_high,
            "train_fingerprint": self.train_fingerprint_,
            "residualization": "uncentered_slope_only",
        }

    def verify_train_fingerprint(self, train_df: pd.DataFrame) -> None:
        obs = _df_fingerprint(train_df)
        if self.train_fingerprint_ != obs:
            raise ValueError(f"Train fingerprint mismatch: fitted={self.train_fingerprint_} != observed={obs}")
