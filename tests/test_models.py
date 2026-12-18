"""Smoke tests of benchmark, scorecard, LightGBM and SHAP on synthetic loans."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from pd_model import config
from pd_model.benchmark import SubGradeBenchmark
from pd_model.evaluate import gini
from pd_model.gbm import calibrate, fit_gbm, predict_pd
from pd_model.scorecard import (
    EXPECTED_COEF_SIGN,
    Scorecard,
    check_coefficient_signs,
    scale_points,
    scaling_factors,
    woe_transform,
)


def _synthetic_loans(n: int, seed: int) -> pd.DataFrame:
    """Loans whose default probability depends on FICO, DTI and home ownership."""
    rng = np.random.default_rng(seed)
    fico = rng.normal(700, 30, n).round()
    dti = rng.uniform(0, 35, n)
    home = rng.choice(["RENT", "MORTGAGE", "OWN"], n, p=[0.45, 0.45, 0.10])
    noise = rng.normal(size=n)
    logit = -2.0 - 0.04 * (fico - 700) + 0.06 * (dti - 17) + 0.4 * (home == "RENT")
    y = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int)
    risk_rank = pd.Series(logit + rng.normal(0, 0.5, n)).rank(pct=True)
    sub_grade = np.array([f"{g}{k}" for g in "ABCDE" for k in range(1, 6)])
    df = pd.DataFrame(
        {
            "fico_mid": fico,
            "dti": np.where(rng.random(n) < 0.03, np.nan, dti),
            "home_ownership": home,
            "noise": noise,
            "sub_grade": sub_grade[np.minimum((risk_rank * 25).astype(int), 24)],
            config.TARGET: y,
        }
    )
    return df


@pytest.fixture(scope="module")
def loans() -> dict[str, pd.DataFrame]:
    return {
        "train": _synthetic_loans(4_000, config.SEED),
        "validation": _synthetic_loans(2_000, config.SEED + 1),
    }


FEATURES = ["fico_mid", "dti", "home_ownership", "noise"]


def test_benchmark_beats_random(loans: dict[str, pd.DataFrame]) -> None:
    train, val = loans["train"], loans["validation"]
    model = SubGradeBenchmark().fit(train, train[config.TARGET])
    p = model.predict_proba(val)
    assert p.shape == (len(val),)
    assert gini(val[config.TARGET], p) > 0.2


def test_benchmark_unseen_grade_gets_mean() -> None:
    model = SubGradeBenchmark().fit(pd.Series(["A1", "A1", "B1"]), np.array([0, 1, 1]))
    assert model.predict_proba(pd.Series(["Z9"]))[0] == pytest.approx(2 / 3)
    assert model.predict_proba(pd.Series(["A1"]))[0] == pytest.approx(0.5)


def test_points_scale() -> None:
    pd_at_50 = 1 / 51  # odds good:bad = 50:1
    pd_at_100 = 1 / 101
    assert scale_points(pd_at_50) == pytest.approx(600.0)
    assert scale_points(pd_at_100) - scale_points(pd_at_50) == pytest.approx(20.0)


def test_scorecard_fits_with_expected_signs(loans: dict[str, pd.DataFrame]) -> None:
    train, val = loans["train"], loans["validation"]
    sc = Scorecard().fit(train[FEATURES + ["sub_grade"]], train[config.TARGET])
    assert "sub_grade" not in sc.binnings_  # lender variables never used
    assert {"fico_mid", "dti"} <= set(sc.features_)
    assert check_coefficient_signs(sc.result_.params).empty
    assert (sc.result_.params.drop("const") * EXPECTED_COEF_SIGN > 0).all()
    p = sc.predict_proba(val)
    assert ((p > 0) & (p < 1)).all()
    assert gini(val[config.TARGET], p) > 0.3
    # Higher score = lower PD.
    assert np.corrcoef(sc.score(val), p)[0, 1] < 0
    summary = sc.summary()
    assert summary.loc["noise", "selected"] in (False, np.False_)
    points = sc.points_table()
    assert set(points["variable"]) == set(sc.features_)


def test_scorecard_points_reproduce_score(loans: dict[str, pd.DataFrame]) -> None:
    train = loans["train"]
    sc = Scorecard().fit(train[FEATURES], train[config.TARGET])
    row = train.iloc[[0]]
    factor, offset = scaling_factors()
    woe = woe_transform({c: sc.binnings_[c] for c in sc.features_}, row)
    params = sc.result_.params
    shared = (offset - factor * params["const"]) / len(sc.features_)
    points = sum(-factor * params[c] * woe[c].iloc[0] + shared for c in sc.features_)
    assert points == pytest.approx(sc.score(row)[0])


def test_points_table_missing_bins_match_score(loans: dict[str, pd.DataFrame]) -> None:
    """The published points of the Missing bins are the points the model awards."""
    train = loans["train"]
    sc = Scorecard().fit(train[FEATURES], train[config.TARGET])
    table = sc.points_table()
    missing = table[table["Bin"] == "Missing"].set_index("variable")
    assert set(missing.index) == set(sc.features_)
    row = train.iloc[[0]].copy()
    row[sc.features_] = np.nan
    assert missing["points"].sum() == pytest.approx(sc.score(row)[0])
    assert not table["Bin"].str.contains("ArrowStringArray|dtype", regex=True).any()


def test_gbm_early_stopping_and_calibration(loans: dict[str, pd.DataFrame]) -> None:
    train, val = loans["train"], loans["validation"]
    model = fit_gbm(
        train[FEATURES + ["sub_grade"]], train[config.TARGET],
        val[FEATURES + ["sub_grade"]], val[config.TARGET],
        params={"n_estimators": 300, "learning_rate": 0.1, "min_child_samples": 50},
        early_stopping_rounds=20,
    )
    assert "sub_grade" not in model.features
    assert 0 < model.model.best_iteration_ < 300
    raw = predict_pd(model, val, calibrated=False)
    assert gini(val[config.TARGET], raw) > 0.3

    for method in ("isotonic", "sigmoid"):
        calibrate(model, val, val[config.TARGET], method=method)
        cal = predict_pd(model, val)
        assert ((cal >= 0) & (cal <= 1)).all()
        order = np.argsort(raw)
        assert np.all(np.diff(cal[order]) >= -1e-12)  # calibration preserves the ranking


def test_gbm_monotone_in_fico(loans: dict[str, pd.DataFrame]) -> None:
    train, val = loans["train"], loans["validation"]
    model = fit_gbm(
        train[FEATURES], train[config.TARGET], val[FEATURES], val[config.TARGET],
        params={"n_estimators": 200, "learning_rate": 0.1, "min_child_samples": 50},
        early_stopping_rounds=20,
    )
    grid = pd.concat([val.iloc[[0]]] * 50, ignore_index=True)
    grid["fico_mid"] = np.linspace(600, 820, 50)
    p = model.predict_raw(grid)
    assert np.all(np.diff(p) <= 1e-12)  # PD never increases with FICO


def test_shap_explanations(loans: dict[str, pd.DataFrame], tmp_path) -> None:
    from pd_model.explain import (
        explain_examples,
        global_importance,
        pick_examples,
        plot_example,
        plot_global_importance,
        shap_values,
    )

    train, val = loans["train"], loans["validation"]
    model = fit_gbm(
        train[FEATURES], train[config.TARGET], val[FEATURES], val[config.TARGET],
        params={"n_estimators": 100, "learning_rate": 0.1, "min_child_samples": 50},
        early_stopping_rounds=20,
    )
    sample = val.head(300)
    values, base, prepared = shap_values(model, sample)
    assert values.shape == (300, len(FEATURES))
    # SHAP values add up to the raw log-odds.
    logit = np.log(model.predict_raw(sample) / (1 - model.predict_raw(sample)))
    assert np.allclose(base + values.sum(axis=1), logit, atol=1e-4)
    importance = global_importance(values, list(prepared.columns))
    assert importance.index[0] in {"fico_mid", "dti"}

    idx = pick_examples(model.predict_proba(sample))
    examples = explain_examples(model, sample, idx)
    assert len(examples) == 3
    assert plot_global_importance(importance, tmp_path / "imp.png").exists()
    assert plot_example(examples[0], tmp_path / "ex.png").exists()


def test_report_helpers(tmp_path) -> None:
    from pd_model.report import (
        metrics_table,
        plot_calibration,
        plot_default_rate,
        plot_roc,
        to_markdown,
        write_table,
    )

    rng = np.random.default_rng(config.SEED)
    p = rng.uniform(0.02, 0.5, 1_000)
    y = (rng.random(1_000) < p).astype(int)
    assert plot_roc({"gbm": (y, p), "benchmark": (y, p * 0.5 + 0.1)},
                    tmp_path / "roc.png", "validation").exists()
    assert plot_calibration(y, p * 0.8, p, tmp_path / "cal.png", "validation").exists()
    df = pd.DataFrame({"year": rng.choice([2012, 2013], 1_000), config.TARGET: y})
    assert plot_default_rate(df, "year", tmp_path / "dr.png").exists()
    table = metrics_table({"train": {"gbm": {"gini": 0.4}}, "validation": {"gbm": {"gini": 0.38}}})
    assert len(table) == 2
    assert "| model | split | gini |" in to_markdown(table)
    csv_path, md_path = write_table(table, tmp_path / "metrics")
    assert csv_path.exists() and md_path.exists()
