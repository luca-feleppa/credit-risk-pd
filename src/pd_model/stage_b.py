"""Stage B (Part 2): level of the PD with national macro variables.

PREREGISTRATION_v2.md, sections 3.4 and 5, and addendum F:

- base PD out of sample: for each issue year s = 2010..2014 a LightGBM with the
  frozen Part 1 hyperparameters (801 fixed trees, no early stopping) is fitted on
  the vintages before s; its raw (uncalibrated) PD on year s is the base PD;
- level model: ``logit(PD_adj) = logit(PD_base) + a + b' macro_t``, a binomial GLM
  with offset on the loans, standard errors clustered by issue month;
- B0 = base PD, B1 = constant only, B2 = constant + the 3 national macro variables;
- expanding-window backtest: for t = 2011..2014, fit on 2010..t-1, predict year t;
- success: B2 has the lowest loan-weighted mean absolute error between predicted
  and observed default rate per year, and the Brier difference B2 - B1 has a 95%
  month-block bootstrap interval entirely below zero.

Only train (2007-2013) and validation (2014) are loaded: the test year 2015 is
not used here (its secondary application belongs to milestone P2-4).

Command::

    python -m pd_model.stage_b      # base PDs, backtest, tables in reports/tables
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
import statsmodels.api as sm

from pd_model import config
from pd_model.evaluate import brier, calibration_table, load_splits, model_feature_columns
from pd_model.gbm import (
    DEFAULT_PARAMS,
    GBMModel,
    learn_categories,
    monotone_vector,
    prepare_features,
)
from pd_model.macro import ISSUE_MONTH, NATIONAL_VARIABLES

OUT_DIR: Path = config.MODELS_DIR / "p2" / "stage_b"
BASE_YEARS: tuple[int, ...] = (2010, 2011, 2012, 2013, 2014)
BACKTEST_YEARS: tuple[int, ...] = (2011, 2012, 2013, 2014)
FIRST_WINDOW_YEAR: int = 2010
MACRO: tuple[str, ...] = tuple(NATIONAL_VARIABLES)
EXPECTED_SIGN: dict[str, int] = {"spf_unemp_chg": 1, "baa_spread": 1, "payems_yoy": -1}
FROZEN_POINT: dict[str, int] = {"num_leaves": 15, "min_child_samples": 1000}
BASE_TREES: int = 801
PD_CLIP: float = 1e-6
VERIFY_TOLERANCE: float = 1e-6
BOOTSTRAP_RESAMPLES: int = 1000
MODELS: tuple[str, ...] = ("B0", "B1", "B2")
YEAR, MONTH = "issue_year", "issue_month"


# --------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------
def load_loans() -> tuple[pd.DataFrame, list[str]]:
    """Train and validation loans (2007-2014) with year, month and national macro."""
    splits = load_splits()  # train and validation only: the test is never loaded here
    df = pd.concat([splits["train"], splits["validation"]], ignore_index=True)
    features = model_feature_columns(splits["train"])
    issue = pd.to_datetime(df[config.DATE_COL])
    df[YEAR] = issue.dt.year
    df[MONTH] = issue.dt.to_period("M").dt.to_timestamp()
    if df[YEAR].max() > max(BASE_YEARS):
        raise ValueError("Stage B must not see loans issued after 2014")
    national = pd.read_parquet(config.MACRO_NATIONAL_PARQUET)[[ISSUE_MONTH, *MACRO]]
    df = df.merge(national.rename(columns={ISSUE_MONTH: MONTH}), on=MONTH, how="left",
                  validate="many_to_one")
    return df, features


# --------------------------------------------------------------------------
# Base PD (section 5.2)
# --------------------------------------------------------------------------
def fit_base_model(X: pd.DataFrame, y: pd.Series) -> GBMModel:
    """LightGBM with the frozen Part 1 hyperparameters and 801 fixed trees."""
    features = [c for c in X.columns if c not in config.LENDER_COLUMNS]
    categories = learn_categories(X[features])
    params = {**DEFAULT_PARAMS, **FROZEN_POINT, "n_estimators": BASE_TREES}
    model = lgb.LGBMClassifier(**params, monotone_constraints=monotone_vector(features, categories),
                               monotone_constraints_method="advanced")
    model.fit(prepare_features(X, features, categories), np.asarray(y, dtype=int))
    return GBMModel(model=model, features=features, categories=categories, params=params)


def rolling_base_pd(df: pd.DataFrame, features: list[str],
                    years: tuple[int, ...] = BASE_YEARS) -> tuple[pd.Series, dict[int, GBMModel]]:
    """Raw PD of each loan of ``years`` from a model fitted on the earlier vintages only."""
    base = pd.Series(np.nan, index=df.index, name="pd_base")
    models = {}
    for s in years:
        fit_rows, score_rows = df[YEAR] < s, df[YEAR] == s
        models[s] = fit_base_model(df.loc[fit_rows, features], df.loc[fit_rows, config.TARGET])
        base[score_rows] = models[s].predict_raw(df.loc[score_rows, features])
    return base, models


def verify_against_part1(df: pd.DataFrame, features: list[str], model: GBMModel) -> dict:
    """Section 5.2: the model for s = 2014 should reproduce the Part 1 raw PD on 2014."""
    frozen = joblib.load(config.MODELS_DIR / "gbm.joblib")
    rows = df[YEAR] == 2014
    diff = np.abs(model.predict_raw(df.loc[rows, features])
                  - frozen.predict_raw(df.loc[rows, features]))
    return {"loans": int(rows.sum()), "max_abs_diff": float(diff.max()),
            "coincide": bool(diff.max() < VERIFY_TOLERANCE), "tolerance": VERIFY_TOLERANCE,
            "frozen_best_iteration": int(frozen.model.best_iteration_)}


# --------------------------------------------------------------------------
# Level model (section 5.1)
# --------------------------------------------------------------------------
def offset_logit(p: np.ndarray | pd.Series) -> np.ndarray:
    p = np.clip(np.asarray(p, dtype=float), PD_CLIP, 1 - PD_CLIP)
    return np.log(p / (1 - p))


def _design(df: pd.DataFrame, macro: tuple[str, ...]) -> pd.DataFrame:
    X = pd.DataFrame({"const": 1.0}, index=df.index)
    for c in macro:
        X[c] = df[c].astype(float)
    return X


def fit_level_model(df: pd.DataFrame, macro: tuple[str, ...]):
    """Binomial GLM with offset logit(PD_base), clustered by issue month."""
    if df[list(macro)].isna().any().any():
        raise ValueError("Missing macro values in the estimation window")
    groups = pd.factorize(df[MONTH])[0]
    glm = sm.GLM(df[config.TARGET].astype(float), _design(df, macro),
                 family=sm.families.Binomial(), offset=offset_logit(df["pd_base"]))
    return glm.fit(cov_type="cluster", cov_kwds={"groups": groups})


def predict_level_model(result, df: pd.DataFrame, macro: tuple[str, ...]) -> np.ndarray:
    eta = _design(df, macro).to_numpy() @ result.params.to_numpy() + offset_logit(df["pd_base"])
    return 1 / (1 + np.exp(-eta))


# --------------------------------------------------------------------------
# Backtest (section 5.3)
# --------------------------------------------------------------------------
def backtest(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Predictions of B0, B1, B2 for 2011-2014 and the coefficients of every window."""
    preds, coefs = [], []
    for t in BACKTEST_YEARS:
        window = df[(df[YEAR] >= FIRST_WINDOW_YEAR) & (df[YEAR] < t)]
        target = df[df[YEAR] == t]
        fits = {"B1": fit_level_model(window, ()), "B2": fit_level_model(window, MACRO)}
        out = target[[YEAR, MONTH, config.TARGET, "pd_base"]].copy()
        out["B0"] = out["pd_base"]
        out["B1"] = predict_level_model(fits["B1"], target, ())
        out["B2"] = predict_level_model(fits["B2"], target, MACRO)
        preds.append(out)
        for name, res in fits.items():
            for term in res.params.index:
                coefs.append({
                    "forecast_year": t, "window": f"{FIRST_WINDOW_YEAR}-{t - 1}",
                    "loans": int(res.nobs), "months": int(window[MONTH].nunique()),
                    "model": name, "term": term, "coef": float(res.params[term]),
                    "se_cluster": float(res.bse[term]), "p_value": float(res.pvalues[term]),
                    "expected_sign": EXPECTED_SIGN.get(term, 0),
                    "obtained_sign": int(np.sign(res.params[term])),
                })
    return pd.concat(preds, ignore_index=True), pd.DataFrame(coefs)


# --------------------------------------------------------------------------
# Metrics (section 5.4)
# --------------------------------------------------------------------------
def by_period(pred: pd.DataFrame, period: str) -> pd.DataFrame:
    """Loans, observed rate and mean predicted PD of each model per period."""
    g = pred.groupby(period)
    out = g.agg(loans=(config.TARGET, "size"), observed=(config.TARGET, "mean"))
    for m in MODELS:
        out[m] = g[m].mean()
        out[f"error_{m}"] = out[m] - out["observed"]
    return out.reset_index()


def weighted_abs_error(table: pd.DataFrame, model: str) -> float:
    """Sum of loans x |predicted - observed| over sum of loans."""
    return float((table["loans"] * table[f"error_{model}"].abs()).sum() / table["loans"].sum())


def log_loss(y: np.ndarray, p: np.ndarray) -> float:
    p = np.clip(p, PD_CLIP, 1 - PD_CLIP)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def bootstrap_brier_difference(pred: pd.DataFrame, a: str = "B2", b: str = "B1",
                               n: int = BOOTSTRAP_RESAMPLES, seed: int = config.SEED,
                               level: float = 0.95) -> dict:
    """Brier(a) - Brier(b) with a percentile interval from resampling issue months."""
    y = pred[config.TARGET].to_numpy(float)
    d = (pred[a].to_numpy() - y) ** 2 - (pred[b].to_numpy() - y) ** 2
    months = (pd.DataFrame({"m": pred[MONTH].to_numpy(), "d": d})
              .groupby("m")["d"].agg(["sum", "size"]))
    sums, sizes = months["sum"].to_numpy(), months["size"].to_numpy()
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(months), size=(n, len(months)))
    stats = sums[draws].sum(axis=1) / sizes[draws].sum(axis=1)
    alpha = (1 - level) / 2
    return {"difference": float(d.mean()), "ci_low": float(np.quantile(stats, alpha)),
            "ci_high": float(np.quantile(stats, 1 - alpha)), "months": int(len(months)),
            "resamples": n, "seed": seed}


def evaluate(pred: pd.DataFrame) -> dict:
    years, months = by_period(pred, YEAR), by_period(pred, MONTH)
    y = pred[config.TARGET].to_numpy(float)
    summary = {m: {"weighted_abs_error_year": weighted_abs_error(years, m),
                   "simple_mean_abs_error_year": float(years[f"error_{m}"].abs().mean()),
                   "weighted_abs_error_month": weighted_abs_error(months, m),
                   "brier": brier(y, pred[m].to_numpy()),
                   "log_loss": log_loss(y, pred[m].to_numpy())} for m in MODELS}
    boot = bootstrap_brier_difference(pred)
    err = {m: summary[m]["weighted_abs_error_year"] for m in MODELS}
    cond1 = err["B2"] < err["B0"] and err["B2"] < err["B1"]
    cond2 = boot["ci_high"] < 0
    return {"by_year": years, "by_month": months, "summary": summary, "bootstrap": boot,
            "condition_1_lowest_error": cond1, "condition_2_brier_ci_below_zero": cond2,
            "success": bool(cond1 and cond2)}


# --------------------------------------------------------------------------
# Run
# --------------------------------------------------------------------------
def run() -> dict:
    from pd_model.report import write_markdown_table

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df, features = load_loans()
    df["pd_base"], models = rolling_base_pd(df, features)
    check = verify_against_part1(df, features, models[2014])
    window = df[df[YEAR] >= FIRST_WINDOW_YEAR]
    if window[list(MACRO)].isna().any().any():
        raise ValueError("Missing national macro values for 2010-2014")
    pred, coefs = backtest(df)
    res = evaluate(pred)
    calib = pd.concat([calibration_table(pred[config.TARGET], pred[m]).assign(model=m)
                       for m in MODELS], ignore_index=True)
    pred.to_parquet(OUT_DIR / "backtest_predictions.parquet", index=False)
    df.loc[df[YEAR] >= FIRST_WINDOW_YEAR, [YEAR, MONTH, config.TARGET, "pd_base", *MACRO]] \
        .to_parquet(OUT_DIR / "base_pd_2010_2014.parquet", index=False)
    summary = {"verification_2014": check, "summary": res["summary"],
               "bootstrap_brier_B2_minus_B1": res["bootstrap"],
               "condition_1_lowest_error": res["condition_1_lowest_error"],
               "condition_2_brier_ci_below_zero": res["condition_2_brier_ci_below_zero"],
               "success": res["success"], "years_loaded": sorted(df[YEAR].unique().tolist())}
    (OUT_DIR / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    t = config.TABLES_DIR
    write_markdown_table(res["by_year"], t / "p2_stage_b_by_year.md",
                         "Stage B backtest 2011-2014: observed default rate and mean predicted PD "
                         "per issue year (B0 base PD, B1 constant, B2 macro)")
    write_markdown_table(coefs, t / "p2_stage_b_coefficients.md",
                         "Stage B coefficients by estimation window (standard errors clustered "
                         "by issue month)")
    write_markdown_table(pd.DataFrame(res["summary"]).T.reset_index(names="model"),
                         t / "p2_stage_b_metrics.md",
                         "Stage B backtest 2011-2014: errors, Brier and log-loss")
    write_markdown_table(res["by_month"], t / "p2_stage_b_by_month.md",
                         "Stage B backtest 2011-2014: observed and predicted rate per issue month")
    write_markdown_table(calib, t / "p2_stage_b_calibration.md",
                         "Stage B backtest 2011-2014: calibration by decile of predicted PD")
    return {**summary, "by_year": res["by_year"], "coefficients": coefs}


def main() -> None:
    out = run()
    print(out["by_year"].to_string(index=False))
    print(out["coefficients"].to_string(index=False))
    print(json.dumps({k: v for k, v in out.items() if k not in ("by_year", "coefficients")},
                     indent=2))
    sys.stdout.flush()


if __name__ == "__main__":
    main()
