"""Benchmark model: observed default rate per Lending Club ``sub_grade``.

``sub_grade`` is the output of the lender's own model. The PD assigned to a
loan is the default rate of its sub_grade on the training set; the main model
must beat this benchmark in Gini on the test set.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import joblib
import numpy as np
import pandas as pd

from pd_model import config
from pd_model.config import MODELS_DIR
from pd_model.evaluate import gini, load_splits


def _grade_series(x: pd.DataFrame | pd.Series) -> pd.Series:
    """Extract the sub_grade column from a frame, or pass a series through."""
    if isinstance(x, pd.DataFrame):
        x = x[config.BENCHMARK_COL]
    return x.astype("object")


@dataclass
class SubGradeBenchmark:
    """PD = (smoothed) training default rate of the loan's sub_grade.

    ``smoothing`` is the weight ``m`` of the global mean in
    ``(bads + m * mean) / (n + m)``; 0 means the raw observed rate.
    Unseen or missing sub_grades get the training mean.
    """

    smoothing: float = 0.0
    pd_table_: pd.Series = field(default_factory=lambda: pd.Series(dtype=float))
    global_rate_: float = float("nan")

    def fit(self, x: pd.DataFrame | pd.Series, y: np.ndarray | pd.Series) -> SubGradeBenchmark:
        """Estimate the default rate of each sub_grade."""
        grades = _grade_series(x)
        y_arr = np.asarray(y, dtype=float)
        self.global_rate_ = float(y_arr.mean())
        stats = pd.DataFrame({"g": grades.to_numpy(), "y": y_arr}).groupby("g")["y"].agg(
            ["sum", "count"]
        )
        m = self.smoothing
        self.pd_table_ = (stats["sum"] + m * self.global_rate_) / (stats["count"] + m)
        return self

    def predict_proba(self, x: pd.DataFrame | pd.Series) -> np.ndarray:
        """PD for each loan (1-D array)."""
        grades = _grade_series(x)
        return grades.map(self.pd_table_).fillna(self.global_rate_).to_numpy(dtype=float)


def main() -> None:
    """Fit the benchmark on train, report validation Gini, save it."""
    splits = load_splits()
    train, val = splits["train"], splits["validation"]
    model = SubGradeBenchmark().fit(train, train[config.TARGET])
    for name, df in (("train", train), ("validation", val)):
        print(f"benchmark {name} Gini: {gini(df[config.TARGET], model.predict_proba(df)):.4f}")
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, MODELS_DIR / "benchmark.joblib")


if __name__ == "__main__":
    # Import from the package so that pickled classes live in pd_model.benchmark, not __main__.
    from pd_model.benchmark import main as _main

    _main()
