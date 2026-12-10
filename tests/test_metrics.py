"""Metrics checked against cases with a known answer."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from pd_model import config
from pd_model.evaluate import (
    auc,
    bootstrap_gini_difference,
    bootstrap_metric,
    brier,
    calibration_table,
    gini,
    ks_statistic,
    model_feature_columns,
    pd_by_group,
    psi,
    psi_label,
    summary_metrics,
)

Y = np.array([0, 0, 0, 1, 1, 1])
P_PERFECT = np.array([0.1, 0.2, 0.3, 0.7, 0.8, 0.9])


def test_perfect_separation() -> None:
    assert auc(Y, P_PERFECT) == pytest.approx(1.0)
    assert gini(Y, P_PERFECT) == pytest.approx(1.0)
    assert ks_statistic(Y, P_PERFECT) == pytest.approx(1.0)


def test_inverted_scores_give_gini_minus_one() -> None:
    assert gini(Y, 1 - P_PERFECT) == pytest.approx(-1.0)


def test_constant_scores_give_auc_half() -> None:
    assert auc(Y, np.full(len(Y), 0.3)) == pytest.approx(0.5)
    assert gini(Y, np.full(len(Y), 0.3)) == pytest.approx(0.0)


def test_random_scores_auc_close_to_half() -> None:
    rng = np.random.default_rng(config.SEED)
    y = rng.integers(0, 2, 20_000)
    assert auc(y, rng.random(20_000)) == pytest.approx(0.5, abs=0.02)


def test_brier_hand_computed() -> None:
    y = np.array([0, 1, 1, 0])
    p = np.array([0.1, 0.9, 0.6, 0.5])
    expected = (0.01 + 0.01 + 0.16 + 0.25) / 4
    assert brier(y, p) == pytest.approx(expected)


def test_psi_identical_distributions_is_zero() -> None:
    x = np.random.default_rng(config.SEED).normal(size=10_000)
    assert psi(x, x) == pytest.approx(0.0, abs=1e-9)
    assert psi_label(psi(x, x)) == "stable"


def test_psi_shifted_distribution_is_unstable() -> None:
    rng = np.random.default_rng(config.SEED)
    value = psi(rng.normal(size=10_000), rng.normal(loc=1.0, size=10_000))
    assert value > config.PSI_UNSTABLE
    assert psi_label(value) == "unstable"


def test_psi_expected_all_missing_is_finite_and_unstable() -> None:
    expected = np.full(500, np.nan)
    actual = np.r_[np.full(250, np.nan), np.arange(250, dtype=float)]
    value = psi(expected, actual)
    assert np.isfinite(value)
    assert psi_label(value) == "unstable"
    assert psi(expected, expected) == pytest.approx(0.0)


def test_psi_handles_missing_and_categories() -> None:
    a = pd.Series(["A", "B", None, "A"] * 100)
    assert psi(a, a) == pytest.approx(0.0, abs=1e-9)
    x = np.r_[np.random.default_rng(1).normal(size=1000), [np.nan] * 50]
    assert psi(x, x) == pytest.approx(0.0, abs=1e-9)


@pytest.mark.parametrize(
    ("value", "label"),
    [(0.0, "stable"), (0.099, "stable"), (0.1, "monitor"), (0.25, "monitor"), (0.26, "unstable")],
)
def test_psi_label_thresholds(value: float, label: str) -> None:
    assert psi_label(value) == label


def _noisy_sample(n: int = 2_000) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(config.SEED)
    p = rng.uniform(0.02, 0.5, n)
    y = (rng.random(n) < p).astype(int)
    return y, p


def test_bootstrap_ci_contains_point_and_is_reproducible() -> None:
    y, p = _noisy_sample()
    r1 = bootstrap_metric(y, p, gini, n_boot=200)
    r2 = bootstrap_metric(y, p, gini, n_boot=200)
    assert r1.low <= r1.point <= r1.high
    assert r1 == r2
    assert r1.n_boot == 200


def test_bootstrap_difference_of_identical_models_is_zero() -> None:
    y, p = _noisy_sample()
    res = bootstrap_gini_difference(y, p, p, n_boot=100)
    assert res.point == pytest.approx(0.0)
    assert res.low == pytest.approx(0.0) and res.high == pytest.approx(0.0)


def test_calibration_table_on_calibrated_data() -> None:
    rng = np.random.default_rng(config.SEED)
    p = rng.uniform(0.01, 0.6, 200_000)
    y = (rng.random(p.size) < p).astype(int)
    table = calibration_table(y, p, n_bins=10)
    assert len(table) == 10
    assert table["n"].sum() == p.size
    assert np.allclose(table["mean_pd"], table["observed_rate"], atol=0.01)


def test_pd_by_group() -> None:
    table = pd_by_group([0, 1, 0, 0], [0.1, 0.3, 0.2, 0.2], ["A", "A", "B", "B"])
    assert table["observed_rate"].tolist() == [0.5, 0.0]
    assert table["mean_pd"].tolist() == pytest.approx([0.2, 0.2])


def test_summary_metrics_keys() -> None:
    out = summary_metrics(Y, P_PERFECT)
    assert {"auc", "gini", "ks", "brier", "default_rate", "mean_pd", "n"} <= out.keys()


def test_model_feature_columns_excludes_forbidden() -> None:
    cols = [
        "fico_mid", "dti", config.TARGET, config.DATE_COL, "issue_year", "split",
        "grade", "sub_grade", "int_rate", "total_pymnt", "hardship_flag", "id",
    ]
    df = pd.DataFrame({c: [1] for c in cols})
    assert model_feature_columns(df) == ["fico_mid", "dti"]
