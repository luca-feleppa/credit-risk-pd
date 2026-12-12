"""Stage B (Part 2): level model with offset, metrics and month bootstrap, synthetic data."""

import numpy as np
import pandas as pd
import pytest

from pd_model import config, stage_b


def _loans(n_months: int = 36, per_month: int = 400, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    months = pd.date_range("2010-01-01", periods=n_months, freq="MS")
    macro = pd.DataFrame({stage_b.MONTH: months,
                          "spf_unemp_chg": rng.normal(0, 0.5, n_months),
                          "baa_spread": rng.normal(3, 0.5, n_months),
                          "payems_yoy": rng.normal(1, 1, n_months)})
    df = macro.loc[np.repeat(np.arange(n_months), per_month)].reset_index(drop=True)
    df[stage_b.YEAR] = df[stage_b.MONTH].dt.year
    df["pd_base"] = rng.uniform(0.03, 0.3, len(df))
    eta = (stage_b.offset_logit(df["pd_base"]) + 0.2 + 0.5 * df["spf_unemp_chg"]
           + 0.3 * (df["baa_spread"] - 3) - 0.2 * df["payems_yoy"])
    df[config.TARGET] = (rng.uniform(size=len(df)) < 1 / (1 + np.exp(-eta))).astype(int)
    return df


def test_offset_glm_recovers_the_level_and_macro_effects():
    df = _loans(n_months=60, per_month=2000)
    res = stage_b.fit_level_model(df, stage_b.MACRO)
    assert res.params["spf_unemp_chg"] == pytest.approx(0.5, abs=0.1)
    assert res.params["payems_yoy"] == pytest.approx(-0.2, abs=0.06)
    # clustered by month: as many clusters as issue months
    assert res.cov_kwds["groups"].max() + 1 == 60


def test_constant_only_model_matches_the_window_default_rate():
    df = _loans()
    res = stage_b.fit_level_model(df, ())
    p = stage_b.predict_level_model(res, df, ())
    # with only a constant the GLM score equation sets mean predicted = observed
    assert p.mean() == pytest.approx(df[config.TARGET].mean(), abs=1e-8)


def test_level_model_refuses_missing_macro():
    df = _loans()
    df.loc[0, "baa_spread"] = np.nan
    with pytest.raises(ValueError):
        stage_b.fit_level_model(df, stage_b.MACRO)


def test_weighted_abs_error_and_bootstrap():
    table = pd.DataFrame({"loans": [100, 300], "error_B0": [0.04, -0.02]})
    assert stage_b.weighted_abs_error(table, "B0") == pytest.approx((4 + 6) / 400)
    df = _loans()
    pred = df[[stage_b.MONTH, config.TARGET]].copy()
    pred["B1"] = df["pd_base"]
    pred["B2"] = df["pd_base"]
    boot = stage_b.bootstrap_brier_difference(pred, n=50)
    assert boot["difference"] == 0 and boot["ci_low"] == 0 and boot["ci_high"] == 0
    pred["B2"] = df[config.TARGET] * 0.9 + 0.05  # closer to the outcome than B1
    boot = stage_b.bootstrap_brier_difference(pred, n=200)
    assert boot["ci_high"] < 0 and boot["months"] == 36
    again = stage_b.bootstrap_brier_difference(pred, n=200)
    assert again == boot  # seeded


def test_backtest_uses_only_earlier_years_for_each_forecast():
    df = _loans(n_months=60, per_month=300)  # 2010-2014
    pred, coefs = stage_b.backtest(df)
    assert sorted(pred[stage_b.YEAR].unique()) == list(stage_b.BACKTEST_YEARS)
    windows = coefs.drop_duplicates("forecast_year").set_index("forecast_year")
    for t, row in windows.iterrows():
        assert row["window"] == f"2010-{t - 1}"
        assert row["loans"] == (df[stage_b.YEAR].between(2010, t - 1)).sum()
    assert set(coefs["term"]) == {"const", *stage_b.MACRO}


def test_stage_b_never_loads_the_test_year(monkeypatch):
    calls = []

    def fake_load_splits(*args, **kwargs):
        calls.append(kwargs.get("include_test", False))
        raise RuntimeError("stop")

    monkeypatch.setattr(stage_b, "load_splits", fake_load_splits)
    with pytest.raises(RuntimeError):
        stage_b.load_loans()
    assert calls == [False]
