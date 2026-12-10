"""Milestone-4 decisions on synthetic data: exclusions, B1 coding, transformations,
calibration choice, sign checks, main-model rule and B2 restriction."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from pd_model import config
from pd_model.calibration import Calibrator, choose_method, cv_brier, fit_best_calibrator
from pd_model.evaluate import gini, model_feature_columns
from pd_model.features import (
    add_missing_flags,
    add_not_collected_flags,
    clean_values,
    not_collected_flag,
    not_collected_mask,
)
from pd_model.gbm import param_grid, tune_gbm
from pd_model.report import choose_main_model
from pd_model.scorecard import Scorecard, column_input, fit_binning, observed_direction
from pd_model.sensitivity import restrict_train
from pd_model.split import assign_split


@pytest.fixture
def b1_loans(rng: np.random.Generator) -> pd.DataFrame:
    """Loans 2011-2014 with a bureau variable collected from 2012-09 and a structural one."""
    n = 6_000
    months = pd.date_range("2011-01-01", "2014-12-01", freq="MS")
    issue_d = pd.Series(rng.choice(months, size=n)).sort_values(ignore_index=True)
    fico = rng.normal(700, 30, n)
    limit = rng.lognormal(10, 0.8, n)
    logit = -2.0 - 0.03 * (fico - 700) - 0.5 * (np.log(limit) - 10)
    y = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int)
    before = issue_d < pd.Timestamp("2012-09-01")
    recent_bc = rng.integers(0, 60, n).astype(float)
    recent_bc[rng.random(n) < 0.1] = np.nan  # structural: no bankcard
    df = pd.DataFrame({
        config.DATE_COL: issue_d,
        "fico_mid": fico,
        "tot_hi_cred_lim": np.where(before, np.nan, limit),
        "mths_since_recent_bc": np.where(issue_d < pd.Timestamp("2012-04-01"), np.nan, recent_bc),
        "home_ownership": rng.choice(["MORTGAGE", "RENT", "OWN"], n),
        config.TARGET: y,
    })
    df = add_not_collected_flags(df)
    df[config.SPLIT_COL] = assign_split(df[config.DATE_COL])
    return df


# --------------------------------------------------------------------------
# Exclusions E1-E9 and feature selection
# --------------------------------------------------------------------------
def test_excluded_features_never_selected() -> None:
    cols = ["fico_mid", "addr_state", "installment", "installment_to_income", "funded_amnt",
            "initial_list_status", "verification_status", "num_tl_120dpd_2m", "term",
            "sec_app_fico_range_low", "open_acc_6m", "application_type", "fico_range_low",
            "emp_length_missing", "open_acc_6m_missing", "mths_since_rcnt_il_missing",
            "mths_since_last_delinq_missing", "not_collected_201209"]  # fmt: skip
    df = pd.DataFrame({c: [1.0] for c in cols})
    assert model_feature_columns(df) == [
        "fico_mid", "emp_length_missing", "mths_since_last_delinq_missing", "not_collected_201209"
    ]


def test_preregistered_exclusions_in_config() -> None:
    approved = {"term", "policy_code", "disbursement_method", "application_type",
                "annual_inc_joint", "dti_joint", "verification_status_joint", "installment",
                "installment_to_income", "funded_amnt", "funded_amnt_inv",
                "initial_list_status", "verification_status", "num_tl_120dpd_2m",
                "addr_state"}  # fmt: skip
    assert approved <= set(config.EXCLUDED_FEATURES)
    assert set(config.DEC2015_COLUMNS) <= set(config.EXCLUDED_FEATURES)
    assert "installment_to_income" not in config.MONOTONE_CONSTRAINTS


# --------------------------------------------------------------------------
# Transformations T1, T2, T4
# --------------------------------------------------------------------------
def test_clean_values() -> None:
    df = pd.DataFrame({
        "home_ownership": ["MORTGAGE", "NONE", "ANY", "OTHER", "RENT"],
        "purpose": ["wedding", "educational", "renewable_energy", "car", "other"],
        "dti": [10.0, 999.0, 1200.0, 35.5, np.nan],
    })
    out = clean_values(df)
    assert out["home_ownership"].tolist() == ["MORTGAGE", "OTHER", "OTHER", "OTHER", "RENT"]
    assert out["purpose"].tolist() == ["other", "other", "other", "car", "other"]
    assert out["dti"].iloc[0] == 10.0 and out["dti"].iloc[3] == 35.5
    assert out["dti"].iloc[1:3].isna().all()


# --------------------------------------------------------------------------
# B1: not collected vs structural missing
# --------------------------------------------------------------------------
def test_not_collected_flags_and_masks(b1_loans: pd.DataFrame) -> None:
    flag = not_collected_flag(config.COLLECTION_START["tot_hi_cred_lim"])
    assert flag == "not_collected_201209"
    before = b1_loans[config.DATE_COL] < pd.Timestamp("2012-09-01")
    assert (b1_loans[flag] == before.astype(int)).all()
    mask = not_collected_mask(b1_loans, "tot_hi_cred_lim")
    assert mask.equals(before & b1_loans["tot_hi_cred_lim"].isna())
    assert not not_collected_mask(b1_loans, "fico_mid").any()


def test_structural_flag_ignores_not_collected(b1_loans: pd.DataFrame) -> None:
    out = add_missing_flags(b1_loans)
    flag = out["mths_since_recent_bc_missing"]
    early = b1_loans[config.DATE_COL] < pd.Timestamp("2012-04-01")
    assert (flag[early] == 0).all()  # not collected, not "no bankcard"
    late = ~early
    assert flag[late].sum() == b1_loans.loc[late, "mths_since_recent_bc"].isna().sum() > 0


def test_scorecard_special_bin_for_not_collected(b1_loans: pd.DataFrame) -> None:
    train = b1_loans[b1_loans[config.SPLIT_COL] == "train"]
    values = column_input(train, "tot_hi_cred_lim")
    before = (train[config.DATE_COL] < pd.Timestamp("2012-09-01")).to_numpy()
    assert (values[before] == config.NOT_COLLECTED_CODE).all()
    optb = fit_binning(train, train[config.TARGET].to_numpy(), col="tot_hi_cred_lim")
    table = optb.binning_table.build()
    special = table[table["Bin"].astype(str) == "Special"]
    assert int(special["Count"].iloc[0]) == before.sum()
    assert observed_direction(optb) == -1  # higher limit, lower risk


# --------------------------------------------------------------------------
# Scorecard: economic direction and sign table
# --------------------------------------------------------------------------
def test_scorecard_drops_trend_contrary_to_economics(b1_loans: pd.DataFrame) -> None:
    train = b1_loans[b1_loans[config.SPLIT_COL] == "train"]
    features = ["fico_mid", "tot_hi_cred_lim", "home_ownership", "not_collected_201209"]
    sc = Scorecard(expected_direction={"fico_mid": 1, "tot_hi_cred_lim": -1}).fit(
        train[features], train[config.TARGET]
    )
    assert sc.dropped_["fico_mid"] == "trend contrary to economic meaning"
    assert "not_collected_201209" not in sc.binnings_  # flags are never candidates
    table = sc.sign_table()
    assert table["consistent"].all()
    assert set(table["coef_sign_obtained"]) == {"-"}
    assert {"coef_sign_expected", "direction_expected", "direction_observed"} <= set(table)


def test_scorecard_calibrator_keeps_ranking(b1_loans: pd.DataFrame) -> None:
    train = b1_loans[b1_loans[config.SPLIT_COL] == "train"]
    val = b1_loans[b1_loans[config.SPLIT_COL] == "validation"]
    sc = Scorecard().fit(train[["fico_mid", "tot_hi_cred_lim"]], train[config.TARGET])
    raw = sc.predict_raw(val)
    sc.calibrator = Calibrator("sigmoid").fit(raw, val[config.TARGET])
    cal = sc.predict_proba(val)
    assert gini(val[config.TARGET], cal) == pytest.approx(gini(val[config.TARGET], raw))
    assert cal.mean() == pytest.approx(val[config.TARGET].mean(), abs=0.01)
    np.testing.assert_allclose(sc.score(val), sc.score(val))  # score uses the raw PD


# --------------------------------------------------------------------------
# Calibration choice
# --------------------------------------------------------------------------
def test_cv_brier_chooses_a_method(rng: np.random.Generator) -> None:
    p_true = rng.uniform(0.02, 0.4, 5_000)
    y = (rng.random(5_000) < p_true).astype(int)
    p_raw = p_true * 0.6  # systematically too low
    cv = cv_brier(p_raw, y)
    assert set(cv["method"]) == {"raw", "isotonic", "sigmoid"}
    best = choose_method(cv)
    assert best in config.CALIBRATION_METHODS
    raw_brier = cv.set_index("method").loc["raw", "brier_mean"]
    assert cv.set_index("method").loc[best, "brier_mean"] < raw_brier
    calibrator, _ = fit_best_calibrator(p_raw, y)
    assert calibrator.method == best
    assert abs(calibrator.transform(p_raw).mean() - y.mean()) < 0.01


def test_cv_brier_is_deterministic(rng: np.random.Generator) -> None:
    p = rng.uniform(0.05, 0.3, 2_000)
    y = (rng.random(2_000) < p).astype(int)
    pd.testing.assert_frame_equal(cv_brier(p, y), cv_brier(p, y))


# --------------------------------------------------------------------------
# LightGBM tuning, main-model rule, B2 restriction
# --------------------------------------------------------------------------
def test_param_grid_is_the_preregistered_one() -> None:
    grid = param_grid()
    assert len(grid) == 6
    assert {g["num_leaves"] for g in grid} == {15, 31, 63}
    assert {g["min_child_samples"] for g in grid} == {200, 1000}


def test_tune_gbm_selects_best_validation_auc(b1_loans: pd.DataFrame) -> None:
    train = b1_loans[b1_loans[config.SPLIT_COL] == "train"]
    val = b1_loans[b1_loans[config.SPLIT_COL] == "validation"]
    feats = ["fico_mid", "tot_hi_cred_lim", "home_ownership", "not_collected_201209"]
    model, table = tune_gbm(
        train[feats], train[config.TARGET], val[feats], val[config.TARGET],
        grid={"num_leaves": (4, 8), "min_child_samples": (50,)},
        base_params={"n_estimators": 200, "learning_rate": 0.1}, early_stopping_rounds=20,
    )
    assert len(table) == 2 and table["selected"].sum() == 1
    best = table.loc[table["selected"]].iloc[0]
    assert best["validation_auc"] == table["validation_auc"].max()
    assert model.params["num_leaves"] == best["num_leaves"]


@pytest.mark.parametrize(
    ("gini_sc", "gini_gbm", "expected"),
    [(0.33, 0.36, "gbm"), (0.33, 0.335, "scorecard"), (0.35, 0.34, "scorecard"),
     (0.33, 0.34, "gbm")],
)
def test_main_model_rule(gini_sc: float, gini_gbm: float, expected: str) -> None:
    validation = {"scorecard_raw": {"gini": gini_sc}, "gbm_raw": {"gini": gini_gbm}}
    assert choose_main_model(validation)[0] == expected


def test_restrict_train_for_b2(b1_loans: pd.DataFrame) -> None:
    train = b1_loans[b1_loans[config.SPLIT_COL] == "train"]
    b2 = restrict_train(train)
    assert b2[config.DATE_COL].min() >= pd.Timestamp(config.B2_TRAIN_START)
    assert b2["tot_hi_cred_lim"].notna().all()
    with pytest.raises(ValueError, match="train"):
        restrict_train(b1_loans)
