"""EDA helpers on synthetic data: train-only guard, banding, WoE/IV, availability, PSI."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from pd_model import eda
from pd_model.config import DATE_COL, SPLIT_COL, TARGET
from pd_model.split import assign_split

STATES = ["CA", "NY", "TX", "FL", "NV"]
PURPOSES = ["debt_consolidation", "credit_card", "small_business", "car"]


@pytest.fixture
def eda_frame(synthetic_loans: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    """Prepared EDA-like frame: synthetic loans plus the columns the EDA expects."""
    df = synthetic_loans.drop(columns=["loan_status"]).copy()
    n = len(df)
    df["grade"] = df["sub_grade"].str[0]
    df["int_rate"] = 6.0 + df["sub_grade"].rank(method="dense") * 0.6
    r = df["int_rate"] / 1200.0
    df["installment"] = df["loan_amnt"] * r / (1 - (1 + r) ** -36)
    df["revol_util"] = rng.uniform(0, 100, n)
    df.loc[df.sample(frac=0.01, random_state=0).index, "revol_util"] = np.nan
    df["credit_history_months"] = rng.integers(36, 400, n).astype(float)
    emp = rng.integers(0, 11, n).astype(float)
    emp[rng.random(n) < 0.05] = np.nan
    df["emp_length_years"] = emp
    df["home_ownership"] = rng.choice(["MORTGAGE", "RENT", "OWN", "NONE"], n,
                                      p=[0.5, 0.4, 0.098, 0.002])
    df["purpose"] = rng.choice(PURPOSES, n)
    df["addr_state"] = rng.choice(STATES, n)
    delinq = rng.integers(0, 80, n).astype(float)
    delinq[rng.random(n) < 0.5] = np.nan
    df["mths_since_last_delinq"] = delinq
    df["pub_rec"] = rng.choice([0.0, 1.0, 2.0, 3.0, 5.0, 8.0, 13.0], n,
                               p=[0.8, 0.12, 0.03, 0.02, 0.01, 0.01, 0.01])
    for k in range(12):  # enough distinct values to be banded by quantiles
        df.loc[df.index[k], "pub_rec"] = 20.0 + k
    tot = rng.lognormal(11, 1, n)
    df["tot_hi_cred_lim"] = np.where(df[DATE_COL] >= "2012-08-01", tot, np.nan)
    df["sec_app_fico_range_low"] = np.nan
    df["policy_code"] = 1.0
    df[SPLIT_COL] = assign_split(df[DATE_COL])
    return df


def test_require_train_accepts_train(eda_frame: pd.DataFrame) -> None:
    eda.require_train(eda_frame[eda_frame[SPLIT_COL] == "train"])


@pytest.mark.parametrize("other", ["validation", "test"])
def test_target_analyses_refuse_other_sets(eda_frame: pd.DataFrame, other: str) -> None:
    mixed = eda_frame[eda_frame[SPLIT_COL].isin(["train", other])]
    with pytest.raises(ValueError, match="train only"):
        eda.default_rate_by(mixed, "grade")
    with pytest.raises(ValueError, match="train only"):
        eda.woe_table(mixed, "fico_mid")
    with pytest.raises(ValueError, match="train only"):
        eda.iv_table(mixed, ["fico_mid"])


def test_require_train_checks_dates_even_without_split(eda_frame: pd.DataFrame) -> None:
    with pytest.raises(ValueError, match="train only"):
        eda.require_train(eda_frame.drop(columns=SPLIT_COL))


def test_make_bands_quantiles_missing_and_rare(eda_frame: pd.DataFrame) -> None:
    bands = eda.make_bands(eda_frame["revol_util"])
    assert bands.cat.categories[-1] == "Missing"
    assert (bands == "Missing").sum() == eda_frame["revol_util"].isna().sum()
    assert len(bands.cat.categories) == 11
    home = eda.make_bands(eda_frame["home_ownership"], min_share=0.005)
    assert "Other" in home.cat.categories
    assert "NONE" not in home.cat.categories


def test_make_bands_keeps_mass_points_of_zero_inflated_counts(eda_frame: pd.DataFrame) -> None:
    bands = eda.make_bands(eda_frame["pub_rec"])
    zero = bands[eda_frame["pub_rec"] == 0].unique()
    one = bands[eda_frame["pub_rec"] == 1].unique()
    assert len(zero) == 1 and len(one) == 1 and zero[0] != one[0]
    assert (bands[eda_frame["pub_rec"] > 1] != zero[0]).all()


def test_woe_sign_and_iv_ranking(eda_frame: pd.DataFrame, rng: np.random.Generator) -> None:
    train = eda_frame[eda_frame[SPLIT_COL] == "train"].assign(
        noise=lambda d: rng.normal(size=len(d))
    )
    t = eda.woe_table(train, "fico_mid")
    # WoE = ln(%good / %bad): bands riskier than average have negative WoE.
    overall = train[TARGET].mean()
    assert (np.sign(t["woe"]) == -np.sign(t["default_rate"] - overall)).mean() > 0.8
    assert (t["iv"] >= 0).all()
    iv = eda.iv_table(train, ["fico_mid", "noise"]).set_index("variable")["iv"]
    assert iv["fico_mid"] > 5 * iv["noise"]


def test_column_availability_kinds_and_introduction(eda_frame: pd.DataFrame) -> None:
    av = eda.column_availability(eda_frame.drop(columns=TARGET)).set_index("variable")
    assert av.loc["tot_hi_cred_lim", "introduced_later"]
    assert av.loc["tot_hi_cred_lim", "available_month"] >= "2012-08"
    assert av.loc["tot_hi_cred_lim", "missing_after_available"] == pytest.approx(0.0)
    assert av.loc["mths_since_last_delinq", "kind"] == "structural"
    assert not av.loc["mths_since_last_delinq", "introduced_later"]
    assert av.loc["sec_app_fico_range_low", "kind"] == "joint-only"
    assert av.loc["sec_app_fico_range_low", "first_month"] == "never"
    assert av.loc["revol_util", "kind"] == "true"
    later = eda.introduced_later(av.reset_index())
    assert "tot_hi_cred_lim" in " ".join(later["variables"])


def test_constant_columns(eda_frame: pd.DataFrame) -> None:
    constants = eda.constant_columns(eda_frame.drop(columns=TARGET))
    assert {"policy_code", "sec_app_fico_range_low"} <= set(constants)
    assert "fico_mid" not in constants


def test_psi_since_introduction_removes_missing_block(eda_frame: pd.DataFrame) -> None:
    blind = eda_frame.drop(columns=TARGET)
    av = eda.column_availability(blind)
    t = eda.psi_table(blind, ["tot_hi_cred_lim", "fico_mid"], av).set_index("variable")
    assert t.loc["tot_hi_cred_lim", "psi_test"] > 0.25
    assert t.loc["tot_hi_cred_lim", "psi_test_since_intro"] < 0.10
    assert np.isnan(t.loc["fico_mid", "psi_test_since_intro"])


def test_psi_table_never_needs_the_target(eda_frame: pd.DataFrame) -> None:
    with_target = eda.psi_table(eda_frame, ["fico_mid", "purpose"])
    blind = eda.psi_table(eda_frame.drop(columns=TARGET), ["fico_mid", "purpose"])
    pd.testing.assert_frame_equal(with_target, blind)


def test_lender_proxies_flag_installment_ratio(eda_frame: pd.DataFrame) -> None:
    t = eda.lender_proxies(eda_frame, ["fico_mid", "loan_amnt"]).set_index("variable")
    assert t.loc["installment / loan_amnt", "proxy"]
    assert not t.loc["loan_amnt", "proxy"]


def test_run_eda_writes_figures_and_tables(eda_frame: pd.DataFrame, tmp_path: Path) -> None:
    res = eda.run_eda(eda_frame, figures_dir=tmp_path / "figures")
    assert len(res.figures) == 8
    assert all(p.exists() and p.stat().st_size > 0 for p in res.figures)
    assert set(res.default_by_year["issue_year"]) <= set(range(2007, 2014))
    assert not res.iv["variable"].isin([TARGET, SPLIT_COL, DATE_COL]).any()
    tables = eda.write_tables(res, tmp_path / "tables")
    assert all(p.read_text(encoding="utf-8").startswith("# ") for p in tables)
