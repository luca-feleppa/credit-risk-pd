"""PD calibration on the validation set (isotonic or Platt).

Both the scorecard and LightGBM are calibrated on the 2014 validation
vintage. The method is chosen per model by the mean Brier score of a
stratified ``CALIBRATION_CV_FOLDS``-fold cross-validation on the validation
set (seed ``config.SEED``), then refitted on the whole validation set
(PREREGISTRATION.md, section 7.1). Calibration is monotone, so it never
changes the ranking (Gini) of a model.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold

from pd_model import config

EPS = 1e-6


def logit(p: np.ndarray) -> np.ndarray:
    """Log-odds of ``p``, clipped away from 0 and 1."""
    p = np.clip(np.asarray(p, dtype=float), EPS, 1 - EPS)
    return np.log(p / (1 - p))


@dataclass
class Calibrator:
    """Maps raw model PDs to calibrated PDs (isotonic or Platt/sigmoid)."""

    method: str = "isotonic"
    estimator_: Any = None

    def fit(self, p_raw: np.ndarray, y: np.ndarray) -> Calibrator:
        """Fit the mapping on (raw PD, outcome) pairs."""
        p_raw, y = np.asarray(p_raw, dtype=float), np.asarray(y, dtype=int)
        if self.method == "isotonic":
            self.estimator_ = IsotonicRegression(
                y_min=0.0, y_max=1.0, out_of_bounds="clip", increasing=True
            ).fit(p_raw, y)
        elif self.method == "sigmoid":
            self.estimator_ = LogisticRegression(C=1e6).fit(logit(p_raw).reshape(-1, 1), y)
        else:
            raise ValueError(f"Unknown calibration method: {self.method}")
        return self

    def transform(self, p_raw: np.ndarray) -> np.ndarray:
        """Calibrated PD."""
        p_raw = np.asarray(p_raw, dtype=float)
        if self.method == "isotonic":
            return np.asarray(self.estimator_.predict(p_raw), dtype=float)
        return self.estimator_.predict_proba(logit(p_raw).reshape(-1, 1))[:, 1]


def cv_brier(
    p_raw: np.ndarray,
    y: np.ndarray,
    methods: tuple[str, ...] = config.CALIBRATION_METHODS,
    n_folds: int = config.CALIBRATION_CV_FOLDS,
    seed: int = config.SEED,
) -> pd.DataFrame:
    """Out-of-fold Brier score of each calibration method (plus the raw PD).

    Returns one row per method with the mean and standard deviation of the
    fold Brier scores.
    """
    p_raw, y = np.asarray(p_raw, dtype=float), np.asarray(y, dtype=int)
    folds = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    scores: dict[str, list[float]] = {"raw": [], **{m: [] for m in methods}}
    for fit_idx, eval_idx in folds.split(p_raw.reshape(-1, 1), y):
        y_eval = y[eval_idx]
        scores["raw"].append(float(np.mean((p_raw[eval_idx] - y_eval) ** 2)))
        for m in methods:
            cal = Calibrator(m).fit(p_raw[fit_idx], y[fit_idx])
            scores[m].append(float(np.mean((cal.transform(p_raw[eval_idx]) - y_eval) ** 2)))
    return pd.DataFrame(
        [{"method": m, "brier_mean": np.mean(v), "brier_std": np.std(v)} for m, v in scores.items()]
    )


def choose_method(cv: pd.DataFrame) -> str:
    """Calibration method with the lowest cross-validated Brier (``raw`` excluded)."""
    candidates = cv[cv["method"] != "raw"]
    return str(candidates.loc[candidates["brier_mean"].idxmin(), "method"])


def fit_best_calibrator(p_raw: np.ndarray, y: np.ndarray) -> tuple[Calibrator, pd.DataFrame]:
    """Choose the method by CV Brier, then fit it on all of ``(p_raw, y)``."""
    cv = cv_brier(p_raw, y)
    return Calibrator(choose_method(cv)).fit(p_raw, y), cv
