"""LightGBM PD model with early stopping, monotone constraints and calibration.

Early stopping and calibration both use the validation set (issued 2014);
the test set is never seen here.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
from typing import Any

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression

from pd_model import config
from pd_model.config import MODELS_DIR
from pd_model.evaluate import brier, gini, load_splits, model_feature_columns

DEFAULT_PARAMS: dict[str, Any] = {
    "objective": "binary",
    "learning_rate": 0.03,
    "n_estimators": 5000,
    "num_leaves": 31,
    "min_child_samples": 500,
    "subsample": 0.8,
    "subsample_freq": 1,
    "colsample_bytree": 0.8,
    "reg_lambda": 1.0,
    "random_state": config.SEED,
    "n_jobs": -1,
    "verbose": -1,
}
EPS = 1e-6


def _logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, EPS, 1 - EPS)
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
            self.estimator_ = LogisticRegression(C=1e6).fit(_logit(p_raw).reshape(-1, 1), y)
        else:
            raise ValueError(f"Unknown calibration method: {self.method}")
        return self

    def transform(self, p_raw: np.ndarray) -> np.ndarray:
        """Calibrated PD."""
        p_raw = np.asarray(p_raw, dtype=float)
        if self.method == "isotonic":
            return np.asarray(self.estimator_.predict(p_raw), dtype=float)
        return self.estimator_.predict_proba(_logit(p_raw).reshape(-1, 1))[:, 1]


@dataclass
class GBMModel:
    """Fitted LightGBM classifier plus the preprocessing needed to score new data."""

    model: lgb.LGBMClassifier
    features: list[str]
    categories: dict[str, list] = field(default_factory=dict)
    calibrator: Calibrator | None = None

    def prepare(self, X: pd.DataFrame) -> pd.DataFrame:
        """Select features and encode categoricals with the training categories."""
        return prepare_features(X, self.features, self.categories)

    def predict_raw(self, X: pd.DataFrame) -> np.ndarray:
        """Uncalibrated PD."""
        return self.model.predict_proba(self.prepare(X))[:, 1]

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """PD (calibrated if a calibrator is attached), 1-D array."""
        p = self.predict_raw(X)
        return self.calibrator.transform(p) if self.calibrator is not None else p


def _is_categorical(x: pd.Series) -> bool:
    return not pd.api.types.is_numeric_dtype(x)


def learn_categories(X: pd.DataFrame) -> dict[str, list]:
    """Categories of each non-numeric column, as observed in the training data."""
    return {
        c: sorted(X[c].dropna().astype(str).unique().tolist())
        for c in X.columns
        if _is_categorical(X[c])
    }


def prepare_features(
    X: pd.DataFrame, features: list[str], categories: dict[str, list]
) -> pd.DataFrame:
    """Feature matrix for LightGBM: fixed categories, booleans as integers."""
    out = X[features].copy()
    for c in features:
        if c in categories:
            out[c] = pd.Categorical(out[c].astype("object").astype(str).where(out[c].notna()),
                                    categories=categories[c])
        elif pd.api.types.is_bool_dtype(out[c]):
            out[c] = out[c].astype(float)
        else:
            out[c] = pd.to_numeric(out[c], errors="coerce").astype(float)
    return out


def monotone_vector(features: list[str], categories: dict[str, list]) -> list[int]:
    """Monotone constraint per feature from ``config.MONOTONE_CONSTRAINTS`` (0 = none)."""
    return [
        0 if c in categories else config.MONOTONE_CONSTRAINTS.get(c, 0) for c in features
    ]


def fit_gbm(
    X_train: pd.DataFrame,
    y_train: np.ndarray | pd.Series,
    X_val: pd.DataFrame,
    y_val: np.ndarray | pd.Series,
    params: dict[str, Any] | None = None,
    early_stopping_rounds: int = 100,
) -> GBMModel:
    """Fit LightGBM on train with early stopping on validation AUC."""
    features = [c for c in X_train.columns if c not in config.LENDER_COLUMNS]
    categories = learn_categories(X_train[features])
    xt = prepare_features(X_train, features, categories)
    xv = prepare_features(X_val, features, categories)
    model = lgb.LGBMClassifier(
        **{**DEFAULT_PARAMS, **(params or {})},
        monotone_constraints=monotone_vector(features, categories),
        monotone_constraints_method="advanced",
    )
    model.fit(
        xt,
        np.asarray(y_train, dtype=int),
        eval_set=[(xv, np.asarray(y_val, dtype=int))],
        eval_metric="auc",
        callbacks=[lgb.early_stopping(early_stopping_rounds, verbose=False)],
    )
    return GBMModel(model=model, features=features, categories=categories)


def calibrate(
    model: GBMModel, X_val: pd.DataFrame, y_val: np.ndarray | pd.Series, method: str = "isotonic"
) -> Calibrator:
    """Fit a calibrator on the validation set and attach it to ``model``."""
    calibrator = Calibrator(method=method).fit(model.predict_raw(X_val), np.asarray(y_val))
    model.calibrator = calibrator
    return calibrator


def predict_pd(model: GBMModel, X: pd.DataFrame, calibrated: bool = True) -> np.ndarray:
    """PD from a fitted :class:`GBMModel`, calibrated or raw."""
    return model.predict_proba(X) if calibrated else model.predict_raw(X)


def main(argv: list[str] | None = None) -> None:
    """Fit LightGBM (train), early-stop and calibrate (validation), save it."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--calibration", choices=["isotonic", "sigmoid"], default="isotonic")
    args = parser.parse_args(argv)
    splits = load_splits()
    train, val = splits["train"], splits["validation"]
    features = model_feature_columns(train)
    model = fit_gbm(train[features], train[config.TARGET], val[features], val[config.TARGET])
    print(f"best iteration: {model.model.best_iteration_}")
    calibrate(model, val, val[config.TARGET], method=args.calibration)
    for name, df in (("train", train), ("validation", val)):
        y = df[config.TARGET]
        raw, cal = model.predict_raw(df), model.predict_proba(df)
        print(
            f"gbm {name}: Gini {gini(y, cal):.4f} | Brier raw {brier(y, raw):.5f} "
            f"-> calibrated {brier(y, cal):.5f}"
        )
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, MODELS_DIR / "gbm.joblib")


if __name__ == "__main__":
    main()
