"""Scorecard: optimal binning + WoE, logistic regression, points scale.

Pipeline (all estimated on the training set):

1. optimal monotone binning of each candidate variable with ``optbinning``;
   missing values get their own bin (meaningful missing, never imputed);
2. selection: Information Value > ``IV_MIN``, then removal of variables whose
   WoE correlation with an already selected, higher-IV variable is
   ``>= CORR_MAX`` in absolute value;
3. logistic regression of default on the WoE values;
4. sign check: with optbinning's convention ``WoE = ln(%good / %bad)`` every
   coefficient must be negative; violators are dropped one at a time
   (largest violation first) and the model is refitted;
5. points scale: 600 points at odds 50:1 (good:bad), PDO = 20.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import joblib
import numpy as np
import pandas as pd
import statsmodels.api as sm
from optbinning import OptimalBinning

from pd_model import config
from pd_model.config import MODELS_DIR
from pd_model.evaluate import gini, load_splits, model_feature_columns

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


def fit_binning(x: pd.Series, y: np.ndarray, min_bin_size: float = 0.05) -> OptimalBinning:
    """Optimal binning of one variable (monotone trend for numeric variables)."""
    categorical = _is_categorical(x)
    optb = OptimalBinning(
        name=str(x.name),
        dtype="categorical" if categorical else "numerical",
        monotonic_trend=None if categorical else "auto_asc_desc",
        min_bin_size=min_bin_size,
        cat_cutoff=0.01 if categorical else None,
    )
    optb.fit(_to_binning_input(x), np.asarray(y, dtype=int))
    optb.binning_table.build()
    return optb


def woe_transform(binnings: dict[str, OptimalBinning], X: pd.DataFrame) -> pd.DataFrame:
    """WoE-encode the columns of ``X`` that have a fitted binning."""
    return pd.DataFrame(
        {
            col: optb.transform(_to_binning_input(X[col]), metric="woe")
            for col, optb in binnings.items()
        },
        index=X.index,
    )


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
    binnings_: dict[str, OptimalBinning] = field(default_factory=dict)
    iv_: pd.Series = field(default_factory=lambda: pd.Series(dtype=float))
    features_: list[str] = field(default_factory=list)
    dropped_: dict[str, str] = field(default_factory=dict)
    result_: object | None = None

    def fit(self, X: pd.DataFrame, y: np.ndarray | pd.Series) -> Scorecard:
        """Bin, select and fit on the training data."""
        y_arr = np.asarray(y, dtype=int)
        candidates = [c for c in X.columns if c not in config.LENDER_COLUMNS]
        self.binnings_ = {c: fit_binning(X[c], y_arr, self.min_bin_size) for c in candidates}
        self.iv_ = pd.Series({c: float(b.binning_table.iv) for c, b in self.binnings_.items()})

        by_iv = select_by_iv(self.iv_, self.iv_min)
        self.dropped_ = {c: "low IV" for c in candidates if c not in by_iv}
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
            self.dropped_[worst] = "coefficient sign"
        self.features_, self.result_ = features, result

    def _logit(self, X: pd.DataFrame) -> np.ndarray:
        woe = woe_transform({c: self.binnings_[c] for c in self.features_}, X)
        exog = sm.add_constant(woe[self.features_], has_constant="add")
        return np.asarray(exog @ self.result_.params, dtype=float)  # type: ignore[union-attr]

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """PD for each loan (1-D array)."""
        return 1.0 / (1.0 + np.exp(-self._logit(X)))

    def score(self, X: pd.DataFrame) -> np.ndarray:
        """Score in points (higher = safer)."""
        return np.asarray(scale_points(self.predict_proba(X)))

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
        """Points per bin: ``-factor * coef * WoE + (offset - factor * intercept) / k``."""
        factor, offset = scaling_factors()
        params = self.result_.params  # type: ignore[union-attr]
        shared = (offset - factor * params["const"]) / len(self.features_)
        rows = []
        for col in self.features_:
            bt = self.binnings_[col].binning_table.build()
            bt = bt.loc[bt.index != "Totals", ["Bin", "Count", "Event rate", "WoE"]]
            bt = bt.assign(
                variable=col, points=-factor * params[col] * bt["WoE"].astype(float) + shared
            )
            rows.append(bt)
        return pd.concat(rows, ignore_index=True)


def main() -> None:
    """Fit the scorecard on train, report train/validation Gini, save it."""
    splits = load_splits()
    train, val = splits["train"], splits["validation"]
    features = model_feature_columns(train)
    model = Scorecard().fit(train[features], train[config.TARGET])
    for name, df in (("train", train), ("validation", val)):
        print(f"scorecard {name} Gini: {gini(df[config.TARGET], model.predict_proba(df)):.4f}")
    print(model.summary().to_string())
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, MODELS_DIR / "scorecard.joblib")
    model.summary().to_csv(MODELS_DIR / "scorecard_summary.csv")
    model.points_table().to_csv(MODELS_DIR / "scorecard_points.csv", index=False)


if __name__ == "__main__":
    main()
