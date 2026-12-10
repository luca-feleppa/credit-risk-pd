"""B2 sensitivity analysis (PREREGISTRATION.md, deviation D2).

The main models (B1) are estimated on the whole train 2007-2013, with the
bureau variables introduced in 2012 coded as "not collected" before their
collection start. B2 re-estimates the scorecard and LightGBM on the train
loans issued from ``config.B2_TRAIN_START`` only, when every such variable is
collected, reusing the hyperparameters chosen for B1 (no new tuning; early
stopping on validation as for B1).

B2 is evaluated on the validation set only, with uncalibrated PDs, and is
reported in the validation report. It can never replace B1, whatever the
result, and it is never scored on the test set.
"""

from __future__ import annotations

import argparse
from typing import Any

import joblib
import numpy as np
import pandas as pd

from pd_model import config
from pd_model.config import B2_TRAIN_START, DATE_COL, MODELS_DIR, SPLIT_COL, TARGET
from pd_model.evaluate import load_splits, model_feature_columns, summary_metrics
from pd_model.gbm import fit_gbm
from pd_model.report import TABLES_DIR, write_markdown_table
from pd_model.scorecard import Scorecard


def restrict_train(train: pd.DataFrame, start: str = B2_TRAIN_START) -> pd.DataFrame:
    """Train loans issued from ``start`` on (B2 development sample).

    Raises:
        ValueError: if ``train`` contains rows outside the train vintages.
    """
    years = pd.to_datetime(train[DATE_COL]).dt.year
    lo, hi = config.SPLIT_YEARS["train"]
    outside = ~years.between(lo, hi)
    if SPLIT_COL in train.columns:
        outside |= train[SPLIT_COL] != "train"
    if outside.any():
        raise ValueError(f"B2 restricts the train set only: {int(outside.sum())} other rows")
    return train.loc[pd.to_datetime(train[DATE_COL]) >= pd.Timestamp(start)]


def _row(model: str, variant: str, train: pd.DataFrame, val: pd.DataFrame,
         p_train: np.ndarray, p_val: np.ndarray, n_features: int) -> dict[str, Any]:
    tr = summary_metrics(train[TARGET], p_train)
    va = summary_metrics(val[TARGET], p_val)
    return {
        "model": model,
        "variant": variant,
        "train_rows": len(train),
        "train_default_rate": tr["default_rate"],
        "n_features": n_features,
        "train_gini": tr["gini"],
        "val_auc": va["auc"],
        "val_gini": va["gini"],
        "val_ks": va["ks"],
        "val_brier_raw": va["brier"],
        "val_mean_pd_raw": va["mean_pd"],
        "val_default_rate": va["default_rate"],
    }


def run_b2(
    train: pd.DataFrame,
    val: pd.DataFrame,
    b1_scorecard: Scorecard,
    b1_gbm: Any,
    start: str = B2_TRAIN_START,
) -> pd.DataFrame:
    """Compare B1 and B2 on validation (uncalibrated PDs).

    B1 models are passed in already fitted; B2 models are fitted here on the
    restricted train with the B1 hyperparameters.
    """
    b2_train = restrict_train(train, start)
    features = model_feature_columns(b2_train)
    y_b2 = b2_train[TARGET]

    sc_b2 = Scorecard().fit(b2_train[features], y_b2)
    params = {k: v for k, v in b1_gbm.params.items() if k != "monotone_constraints"}
    gbm_b2 = fit_gbm(b2_train[features], y_b2, val[features], val[TARGET], params=params)

    rows = [
        _row("scorecard", "B1 (train 2007-2013)", train, val, b1_scorecard.predict_raw(train),
             b1_scorecard.predict_raw(val), len(b1_scorecard.features_)),
        _row("scorecard", f"B2 (train from {start[:7]})", b2_train, val,
             sc_b2.predict_raw(b2_train), sc_b2.predict_raw(val), len(sc_b2.features_)),
        _row("gbm", "B1 (train 2007-2013)", train, val, b1_gbm.predict_raw(train),
             b1_gbm.predict_raw(val), len(b1_gbm.features)),
        _row("gbm", f"B2 (train from {start[:7]})", b2_train, val, gbm_b2.predict_raw(b2_train),
             gbm_b2.predict_raw(val), len(gbm_b2.features)),
    ]
    out = pd.DataFrame(rows)
    out["gbm_best_iteration"] = [
        np.nan, np.nan, b1_gbm.model.best_iteration_, gbm_b2.model.best_iteration_
    ]
    out.attrs["b2_scorecard_features"] = sc_b2.features_
    return out


def main(argv: list[str] | None = None) -> None:
    """Fit B2 and compare it with the saved B1 models on validation."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args(argv)
    splits = load_splits()
    train, val = splits["train"], splits["validation"]
    b1_scorecard = joblib.load(MODELS_DIR / "scorecard.joblib")
    b1_gbm = joblib.load(MODELS_DIR / "gbm.joblib")
    table = run_b2(train, val, b1_scorecard, b1_gbm)
    print(table.to_string(index=False))
    print("B2 scorecard variables:", ", ".join(table.attrs["b2_scorecard_features"]))
    write_markdown_table(
        table, TABLES_DIR / "m4_b2_sensitivity.md",
        "B2 sensitivity (validation only, uncalibrated PD; B2 cannot replace B1)",
    )
    features = pd.DataFrame({"b2_scorecard_variables": table.attrs["b2_scorecard_features"]})
    write_markdown_table(features, TABLES_DIR / "m4_b2_scorecard_variables.md",
                         "B2 scorecard: selected variables")


if __name__ == "__main__":
    main()
