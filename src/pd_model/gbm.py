"""LightGBM PD model with early stopping, monotone constraints and calibration.

Tuning (grid ``config.GBM_GRID``), early stopping and calibration all use the
validation set (issued 2014); the test set is never seen here.
``python -m pd_model.gbm`` writes the fitted model to ``config.MODELS_DIR``
and the tuning / calibration tables to ``reports/tables``.
"""

from __future__ import annotations

import argparse
import itertools
from dataclasses import dataclass, field
from typing import Any

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd

from pd_model import config
from pd_model.calibration import Calibrator, fit_best_calibrator
from pd_model.config import MODELS_DIR
from pd_model.evaluate import auc, brier, gini, load_splits, model_feature_columns
from pd_model.report import TABLES_DIR, write_markdown_table

DEFAULT_PARAMS: dict[str, Any] = {
    "objective": "binary",
    "learning_rate": config.GBM_LEARNING_RATE,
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


@dataclass
class GBMModel:
    """Fitted LightGBM classifier plus the preprocessing needed to score new data."""

    model: lgb.LGBMClassifier
    features: list[str]
    categories: dict[str, list] = field(default_factory=dict)
    calibrator: Calibrator | None = None
    params: dict[str, Any] = field(default_factory=dict)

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
    """Monotone constraint per feature (0 = none).

    Signs come from ``config.MONOTONE_CONSTRAINTS`` (Part 1) and, for the state macro
    variables of Part 2, ``config.MACRO_MONOTONE_CONSTRAINTS``; the Part 1 features do
    not appear in the second dictionary, so the Part 1 model is unchanged.
    """
    signs = {**config.MONOTONE_CONSTRAINTS, **config.MACRO_MONOTONE_CONSTRAINTS}
    return [0 if c in categories else signs.get(c, 0) for c in features]


def fit_gbm(
    X_train: pd.DataFrame,
    y_train: np.ndarray | pd.Series,
    X_val: pd.DataFrame,
    y_val: np.ndarray | pd.Series,
    params: dict[str, Any] | None = None,
    early_stopping_rounds: int = config.GBM_EARLY_STOPPING,
) -> GBMModel:
    """Fit LightGBM on train with early stopping on validation AUC."""
    features = [c for c in X_train.columns if c not in config.LENDER_COLUMNS]
    categories = learn_categories(X_train[features])
    xt = prepare_features(X_train, features, categories)
    xv = prepare_features(X_val, features, categories)
    merged = {**DEFAULT_PARAMS, **(params or {})}
    model = lgb.LGBMClassifier(
        **merged,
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
    return GBMModel(model=model, features=features, categories=categories, params=merged)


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


def param_grid(grid: dict[str, tuple] = config.GBM_GRID) -> list[dict[str, Any]]:
    """All combinations of the tuning grid, in a fixed order."""
    keys = list(grid)
    return [dict(zip(keys, values, strict=True)) for values in itertools.product(*grid.values())]


def tune_gbm(
    X_train: pd.DataFrame,
    y_train: np.ndarray | pd.Series,
    X_val: pd.DataFrame,
    y_val: np.ndarray | pd.Series,
    grid: dict[str, tuple] = config.GBM_GRID,
    base_params: dict[str, Any] | None = None,
    early_stopping_rounds: int = config.GBM_EARLY_STOPPING,
) -> tuple[GBMModel, pd.DataFrame]:
    """Fit one model per grid point; keep the one with the highest validation AUC.

    Returns the best model and a table with one row per grid point.
    """
    rows, best, best_auc = [], None, -np.inf
    for point in param_grid(grid):
        model = fit_gbm(X_train, y_train, X_val, y_val, {**(base_params or {}), **point},
                        early_stopping_rounds)
        val_auc = auc(y_val, model.predict_raw(X_val))
        rows.append({**point, "best_iteration": int(model.model.best_iteration_),
                     "validation_auc": val_auc, "validation_gini": 2 * val_auc - 1})
        if val_auc > best_auc:
            best, best_auc = model, val_auc
    table = pd.DataFrame(rows)
    table["selected"] = table["validation_auc"] == best_auc
    return best, table  # type: ignore[return-value]


def feature_importance(model: GBMModel) -> pd.DataFrame:
    """Gain importance of each feature (share of total gain)."""
    gain = model.model.booster_.feature_importance(importance_type="gain")
    table = pd.DataFrame({"feature": model.features, "gain": gain})
    table["share"] = table["gain"] / table["gain"].sum()
    return table.sort_values("gain", ascending=False, ignore_index=True)


def main(argv: list[str] | None = None) -> None:
    """Tune LightGBM (train, early stopping on validation), calibrate on validation, save."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args(argv)
    splits = load_splits()
    train, val = splits["train"], splits["validation"]
    features = model_feature_columns(train)
    y_train, y_val = train[config.TARGET], val[config.TARGET]
    model, tuning = tune_gbm(train[features], y_train, val[features], y_val)
    print(tuning.to_string(index=False))

    calibrator, cv = fit_best_calibrator(model.predict_raw(val), y_val.to_numpy())
    model.calibrator = calibrator
    print(cv.to_string(index=False))
    print(f"calibration method: {calibrator.method}")
    for name, df in (("train", train), ("validation", val)):
        y = df[config.TARGET]
        raw, cal = model.predict_raw(df), model.predict_proba(df)
        print(f"gbm {name}: Gini {gini(y, raw):.4f} | Brier raw {brier(y, raw):.5f} "
              f"-> calibrated {brier(y, cal):.5f}")

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, MODELS_DIR / "gbm.joblib")
    write_markdown_table(tuning, TABLES_DIR / "m4_gbm_tuning.md",
                         "LightGBM tuning: train 2007-2013, early stopping on validation 2014")
    write_markdown_table(cv, TABLES_DIR / "m4_gbm_calibration_cv.md",
                         f"LightGBM calibration, 5-fold CV Brier on validation "
                         f"(chosen: {calibrator.method})")
    write_markdown_table(feature_importance(model).head(40), TABLES_DIR / "m4_gbm_importance.md",
                         "LightGBM feature importance (gain), top 40")


if __name__ == "__main__":
    # Import from the package so that pickled classes live in pd_model.gbm, not __main__.
    from pd_model.gbm import main as _main

    _main()
