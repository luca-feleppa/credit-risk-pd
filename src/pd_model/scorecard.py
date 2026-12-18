"""Scorecard: optimal binning + WoE, logistic regression, points scale.

Pipeline (all estimated on the training set):

1. optimal monotone binning of each candidate variable with ``optbinning``;
   missing values get their own bin (meaningful missing, never imputed) and
   values "not collected" yet (B1: bureau variables introduced in 2012, loans
   issued before ``config.COLLECTION_START``) get a special bin of their own;
2. selection: Information Value > ``IV_MIN``; variables whose observed trend
   contradicts ``config.EXPECTED_DIRECTION`` are dropped; then removal of
   variables whose WoE correlation with an already selected, higher-IV
   variable is ``>= CORR_MAX`` in absolute value;
3. logistic regression of default on the WoE values;
4. sign check: with optbinning's convention ``WoE = ln(%good / %bad)`` every
   coefficient must be negative; violators are dropped one at a time
   (largest violation first) and the model is refitted;
5. points scale: 600 points at odds 50:1 (good:bad), PDO = 20;
6. calibration on the validation set (``python -m pd_model.scorecard``).

Flags (``not_collected_*``, ``*_missing``) are never candidates: the special
and missing bins were meant to carry that information.

Known defect (found after the freeze, documented in the validation report,
not corrected because the model is frozen): ``woe_transform`` keeps the
optbinning defaults ``metric_missing=0`` and ``metric_special=0``, so at
prediction time the Special and Missing bins get WoE 0 (population average)
instead of their empirical WoE. Their bins exist in the binning (and count in
the IV used for selection), but the model does not use their own WoE.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import statsmodels.api as sm
from optbinning import OptimalBinning

from pd_model import config
from pd_model.calibration import Calibrator, fit_best_calibrator
from pd_model.config import (
    COLLECTION_START,
    EXPECTED_DIRECTION,
    MISSING_FLAG_SUFFIX,
    MODELS_DIR,
    NOT_COLLECTED_CODE,
    NOT_COLLECTED_PREFIX,
)
from pd_model.evaluate import brier, gini, load_splits, model_feature_columns
from pd_model.features import not_collected_flag
from pd_model.report import TABLES_DIR, write_markdown_table

# optbinning: WoE = ln(%non-event / %event) -> higher WoE = lower risk.
EXPECTED_COEF_SIGN: int = -1

# --------------------------------------------------------------------------
# Points scale
# --------------------------------------------------------------------------


def scaling_factors(
    base_points: float = config.SCORE_BASE_POINTS,
    base_odds: float = config.SCORE_BASE_ODDS,
    pdo: float = config.SCORE_PDO,
) -> tuple[float, float]:
    """Return ``(factor, offset)`` such that ``score = offset + factor * ln(odds)``."""
    factor = pdo / math.log(2.0)
    offset = base_points - factor * math.log(base_odds)
    return factor, offset


def scale_points(pd_values: np.ndarray | float) -> np.ndarray | float:
    """Convert PD to points: 600 at odds 50:1 (good:bad), +20 points per doubling of odds."""
    factor, offset = scaling_factors()
    p = np.clip(np.asarray(pd_values, dtype=float), 1e-12, 1 - 1e-12)
    score = offset + factor * np.log((1.0 - p) / p)
    return float(score) if np.ndim(score) == 0 else score


# --------------------------------------------------------------------------
# Binning and selection
# --------------------------------------------------------------------------


def _is_categorical(x: pd.Series) -> bool:
    return not pd.api.types.is_numeric_dtype(x) or pd.api.types.is_bool_dtype(x)


def _to_binning_input(x: pd.Series) -> np.ndarray:
    """Numpy input for optbinning: floats, or objects with ``np.nan`` for missing."""
    if _is_categorical(x):
        values = x.astype("object").to_numpy()
        out = np.empty(len(values), dtype=object)
        missing = pd.isna(values)
        out[missing] = np.nan
        out[~missing] = values[~missing].astype(str)
        return out
    return x.to_numpy(dtype=float, na_value=np.nan)


def is_flag(column: str) -> bool:
    """True for the B1 ``not_collected_*`` flags and the ``*_missing`` flags."""
    return column.startswith(NOT_COLLECTED_PREFIX) or column.endswith(MISSING_FLAG_SUFFIX)


def column_input(X: pd.DataFrame, col: str) -> np.ndarray:
    """Binning input of ``X[col]``, with "not collected" values set to the special code.

    A value is "not collected" when it is missing and the B1 flag of its
    collection start month is 1; without the flag column nothing is recoded.
    """
    values = _to_binning_input(X[col])
    start = COLLECTION_START.get(col)
    flag = not_collected_flag(start) if start else None
    if flag is not None and flag in X.columns and not _is_categorical(X[col]):
        mask = X[col].isna().to_numpy() & (X[flag].to_numpy() == 1)
        values = values.copy()
        values[mask] = NOT_COLLECTED_CODE
    return values


def fit_binning(
    X: pd.DataFrame | pd.Series, y: np.ndarray, min_bin_size: float = 0.05,
    col: str | None = None,
) -> OptimalBinning:
    """Optimal binning of one variable (monotone trend for numeric variables).

    Variables introduced in 2012 get ``NOT_COLLECTED_CODE`` as special code
    (its own bin).
    """
    if isinstance(X, pd.Series):
        X, col = X.to_frame(), str(X.name)
    assert col is not None
    categorical = _is_categorical(X[col])
    special = [NOT_COLLECTED_CODE] if col in COLLECTION_START and not categorical else None
    optb = OptimalBinning(
        name=col,
        dtype="categorical" if categorical else "numerical",
        monotonic_trend=None if categorical else "auto_asc_desc",
        min_bin_size=min_bin_size,
        cat_cutoff=0.01 if categorical else None,
        special_codes=special,
    )
    optb.fit(column_input(X, col), np.asarray(y, dtype=int))
    optb.binning_table.build()
    return optb


def woe_transform(binnings: dict[str, OptimalBinning], X: pd.DataFrame) -> pd.DataFrame:
    """WoE-encode the columns of ``X`` that have a fitted binning.

    Uses the optbinning defaults ``metric_missing=0`` and ``metric_special=0``:
    Special and Missing values are encoded as WoE 0, not their empirical WoE
    (known defect of the frozen scorecard, kept as is; see the module docstring).
    """
    return pd.DataFrame(
        {col: optb.transform(column_input(X, col), metric="woe") for col, optb in binnings.items()},
        index=X.index,
    )


def regular_bins(optb: OptimalBinning) -> pd.DataFrame:
    """Binning table without the Special, Missing and Totals rows."""
    bt = optb.binning_table.build()
    bt = bt.loc[bt.index != "Totals"]
    return bt[~bt["Bin"].astype(str).isin(["Special", "Missing"])]


def observed_direction(optb: OptimalBinning) -> int:
    """Observed trend of the default rate across the ordered numeric bins.

    +1 if the default rate increases with the variable, -1 if it decreases,
    0 for categorical variables or a single bin.
    """
    if optb.dtype != "numerical":
        return 0
    rates = regular_bins(optb)["Event rate"].astype(float).to_numpy()
    if len(rates) < 2 or np.allclose(rates, rates[0]):
        return 0
    rho = pd.Series(rates).corr(pd.Series(np.arange(len(rates))), method="spearman")
    return int(np.sign(rho))


def select_by_iv(iv: pd.Series, iv_min: float = config.IV_MIN) -> list[str]:
    """Variables with IV above the threshold, sorted by decreasing IV."""
    return iv[iv > iv_min].sort_values(ascending=False).index.tolist()


def drop_correlated(
    woe: pd.DataFrame, ordered: list[str], corr_max: float = config.CORR_MAX
) -> list[str]:
    """Greedy filter: keep a variable only if ``|rho| < corr_max`` with all kept ones.

    ``ordered`` must be sorted by priority (decreasing IV).
    """
    corr = woe[ordered].corr().abs()
    kept: list[str] = []
    for col in ordered:
        if all(corr.loc[col, k] < corr_max for k in kept):
            kept.append(col)
    return kept


def check_coefficient_signs(
    coefs: pd.Series, expected_sign: int = EXPECTED_COEF_SIGN
) -> pd.Series:
    """Coefficients whose sign differs from ``expected_sign`` (intercept ignored)."""
    coefs = coefs.drop("const", errors="ignore")
    return coefs[np.sign(coefs) != expected_sign]


def fit_logit(woe: pd.DataFrame, y: np.ndarray) -> sm.regression.linear_model.RegressionResults:
    """Unpenalised logistic regression of default on WoE values (statsmodels)."""
    X = sm.add_constant(woe, has_constant="add")
    return sm.Logit(np.asarray(y, dtype=float), X).fit(disp=0, maxiter=200)


# --------------------------------------------------------------------------
# Model
# --------------------------------------------------------------------------


@dataclass
class Scorecard:
    """WoE logistic scorecard with a 600 / 50:1 / PDO 20 points scale."""

    iv_min: float = config.IV_MIN
    corr_max: float = config.CORR_MAX
    drop_wrong_signs: bool = True
    min_bin_size: float = 0.05
    expected_direction: dict[str, int] = field(default_factory=lambda: dict(EXPECTED_DIRECTION))
    binnings_: dict[str, OptimalBinning] = field(default_factory=dict)
    iv_: pd.Series = field(default_factory=lambda: pd.Series(dtype=float))
    features_: list[str] = field(default_factory=list)
    dropped_: dict[str, str] = field(default_factory=dict)
    result_: object | None = None
    calibrator: Calibrator | None = None

    def fit(self, X: pd.DataFrame, y: np.ndarray | pd.Series) -> Scorecard:
        """Bin, select and fit on the training data."""
        y_arr = np.asarray(y, dtype=int)
        candidates = [
            c for c in X.columns if c not in config.LENDER_COLUMNS and not is_flag(c)
        ]
        self.binnings_ = {c: fit_binning(X, y_arr, self.min_bin_size, col=c) for c in candidates}
        self.iv_ = pd.Series({c: float(b.binning_table.iv) for c, b in self.binnings_.items()})

        by_iv = select_by_iv(self.iv_, self.iv_min)
        self.dropped_ = {c: "low IV" for c in candidates if c not in by_iv}
        contrary = [
            c for c in by_iv
            if self.expected_direction.get(c, 0) * observed_direction(self.binnings_[c]) < 0
        ]
        self.dropped_.update({c: "trend contrary to economic meaning" for c in contrary})
        by_iv = [c for c in by_iv if c not in contrary]
        woe = woe_transform({c: self.binnings_[c] for c in by_iv}, X)
        selected = drop_correlated(woe, by_iv, self.corr_max)
        self.dropped_.update({c: "correlation" for c in by_iv if c not in selected})
        self._fit_with_sign_check(woe[selected], y_arr)
        return self

    def _fit_with_sign_check(self, woe: pd.DataFrame, y: np.ndarray) -> None:
        features = list(woe.columns)
        while True:
            result = fit_logit(woe[features], y)
            wrong = check_coefficient_signs(result.params)
            if wrong.empty or not self.drop_wrong_signs:
                break
            worst = wrong.abs().idxmax()
            features.remove(worst)
            self.dropped_[worst] = f"coefficient sign ({wrong[worst]:+.3f})"
        self.features_, self.result_ = features, result

    def _logit(self, X: pd.DataFrame) -> np.ndarray:
        woe = woe_transform({c: self.binnings_[c] for c in self.features_}, X)
        exog = sm.add_constant(woe[self.features_], has_constant="add")
        return np.asarray(exog @ self.result_.params, dtype=float)  # type: ignore[union-attr]

    def predict_raw(self, X: pd.DataFrame) -> np.ndarray:
        """Uncalibrated PD from the logistic regression (1-D array)."""
        return 1.0 / (1.0 + np.exp(-self._logit(X)))

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """PD for each loan (calibrated if a calibrator is attached), 1-D array."""
        p = self.predict_raw(X)
        return self.calibrator.transform(p) if self.calibrator is not None else p

    def score(self, X: pd.DataFrame) -> np.ndarray:
        """Score in points from the uncalibrated PD (higher = safer)."""
        return np.asarray(scale_points(self.predict_raw(X)))

    def sign_table(self) -> pd.DataFrame:
        """Expected vs obtained sign of every selected variable.

        Two checks per variable: the coefficient on WoE must be negative
        (``EXPECTED_COEF_SIGN``), and the observed trend of the default rate
        across the bins must match the expected economic direction (+1 risk
        rises with the value, -1 it falls; 0 = not defined or categorical).
        """
        params, pvalues = self.result_.params, self.result_.pvalues  # type: ignore[union-attr]
        rows = []
        for col in self.features_:
            optb = self.binnings_[col]
            expected, observed = self.expected_direction.get(col, 0), observed_direction(optb)
            rows.append({
                "variable": col,
                "iv": float(self.iv_[col]),
                "coef": float(params[col]),
                "p_value": float(pvalues[col]),
                "coef_sign_expected": "-",
                "coef_sign_obtained": "-" if params[col] < 0 else "+",
                "direction_expected": {1: "risk up", -1: "risk down"}.get(expected, "n/a"),
                "direction_observed": {1: "risk up", -1: "risk down"}.get(observed, "n/a"),
                "consistent": bool(params[col] < 0 and expected * observed >= 0),
            })
        return pd.DataFrame(rows).sort_values("iv", ascending=False, ignore_index=True)

    def summary(self) -> pd.DataFrame:
        """IV, selection outcome, coefficient and p-value for every candidate variable."""
        params = self.result_.params if self.result_ is not None else pd.Series(dtype=float)
        pvalues = self.result_.pvalues if self.result_ is not None else pd.Series(dtype=float)
        table = pd.DataFrame({"iv": self.iv_})
        table["selected"] = table.index.isin(self.features_)
        table["drop_reason"] = pd.Series(self.dropped_)
        table["coef"] = params
        table["p_value"] = pvalues
        return table.sort_values("iv", ascending=False)

    def points_table(self) -> pd.DataFrame:
        """Points per bin: ``-factor * coef * WoE_applied + (offset - factor * intercept) / k``.

        ``WoE`` is the empirical WoE of the bin in the binning table; ``WoE_applied``
        is the value the model actually uses. ``woe_transform`` keeps the optbinning
        defaults (``metric_missing=0``, ``metric_special=0``), so the Special and
        Missing bins are scored at WoE 0 (population average), not at their
        empirical WoE. The points follow ``WoE_applied``, so that summing the points
        of a loan reproduces ``score``.
        """
        factor, offset = scaling_factors()
        params = self.result_.params  # type: ignore[union-attr]
        shared = (offset - factor * params["const"]) / len(self.features_)
        rows = []
        for col in self.features_:
            bt = self.binnings_[col].binning_table.build()
            bt = bt.loc[bt.index != "Totals", ["Bin", "Count", "Event rate", "WoE"]]
            label = bt["Bin"].map(_bin_label)
            applied = bt["WoE"].astype(float).where(~label.isin(["Special", "Missing"]), 0.0)
            bt = bt.assign(
                Bin=label, WoE_applied=applied, variable=col,
                points=-factor * params[col] * applied + shared,
            )
            rows.append(bt)
        return pd.concat(rows, ignore_index=True)


def _bin_label(value: object) -> str:
    """Readable bin label: categorical bins (arrays of categories) joined by commas."""
    if isinstance(value, str):
        return value
    if hasattr(value, "__len__"):
        return ", ".join(map(str, list(value)))  # type: ignore[arg-type]
    return str(value)


def write_points_table(model: Scorecard, path: Path) -> Path:
    """Write the points table of a fitted scorecard as markdown."""
    return write_markdown_table(
        model.points_table(), path,
        "Scorecard: points per bin (600 points at odds 50:1, PDO 20); Special and Missing "
        "bins are scored at WoE 0 (column WoE_applied), not at their empirical WoE",
    )


def main() -> None:
    """Fit the scorecard on train, calibrate on validation, save model and tables."""
    splits = load_splits()
    train, val = splits["train"], splits["validation"]
    features = model_feature_columns(train)
    model = Scorecard().fit(train[features], train[config.TARGET])
    calibrator, cv = fit_best_calibrator(model.predict_raw(val), val[config.TARGET].to_numpy())
    model.calibrator = calibrator
    for name, df in (("train", train), ("validation", val)):
        y = df[config.TARGET]
        raw, cal = model.predict_raw(df), model.predict_proba(df)
        print(f"scorecard {name}: Gini {gini(y, raw):.4f} | Brier raw {brier(y, raw):.5f} "
              f"-> calibrated {brier(y, cal):.5f}")
    print(model.sign_table().to_string(index=False))
    print(f"calibration method: {calibrator.method}")
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, MODELS_DIR / "scorecard.joblib")
    summary = model.summary().reset_index(names="variable")
    write_markdown_table(summary, TABLES_DIR / "m4_scorecard_selection.md",
                         "Scorecard: IV and selection outcome of every candidate (train)")
    write_markdown_table(model.sign_table(), TABLES_DIR / "m4_scorecard_coefficients.md",
                         "Scorecard: coefficients, expected and obtained signs (train)")
    write_points_table(model, TABLES_DIR / "m4_scorecard_points.md")
    write_markdown_table(cv, TABLES_DIR / "m4_scorecard_calibration_cv.md",
                         f"Scorecard calibration, 5-fold CV Brier on validation "
                         f"(chosen: {calibrator.method})")


if __name__ == "__main__":
    # Import from the package so that pickled classes live in pd_model.scorecard, not __main__.
    from pd_model.scorecard import main as _main

    _main()
