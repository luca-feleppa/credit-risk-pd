"""Milestone 6 helpers on synthetic data: SHAP cases, within-grade Gini, rejection, figures."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from pd_model import config
from pd_model.evaluate import _final_tests
from pd_model.explain import pick_cases
from pd_model.report import (
    _level,
    final_tables,
    gini_by_group,
    plot_gini_intervals,
    plot_vintage_pd,
    rejection_table,
    vintage_table,
)


def test_pick_cases_follow_the_rule(rng: np.random.Generator) -> None:
    p = rng.uniform(0.01, 0.6, 2_000)
    y = (rng.random(2_000) < p).astype(int)
    cases = pick_cases(y, p, quantile=0.9)
    hi, lo = np.quantile(p, 0.9), np.quantile(p, 0.1)
    assert y[cases["hit"]] == 1 and p[cases["hit"]] >= hi
    assert y[cases["missed"]] == 1 and p[cases["missed"]] <= lo
    assert y[cases["false_alarm"]] == 0 and p[cases["false_alarm"]] >= hi
    # The median loan of the group, not its extreme.
    group = np.sort(p[(y == 1) & (p >= hi)])
    assert p[cases["hit"]] == group[(len(group) - 1) // 2]
    assert pick_cases(y, p) == cases  # deterministic


def test_pick_cases_requires_each_group() -> None:
    with pytest.raises(ValueError, match="No loan"):
        pick_cases(np.zeros(100, dtype=int), np.linspace(0, 1, 100))


def _frame(rng: np.random.Generator, n: int = 6_000) -> pd.DataFrame:
    grade = rng.choice(list("ABC"), n)
    base = pd.Series(grade).map({"A": -3.0, "B": -2.0, "C": -1.2}).to_numpy()
    latent = rng.normal(size=n)
    y = (rng.random(n) < 1 / (1 + np.exp(-(base + latent)))).astype(int)
    grade_pd = 1 / (1 + np.exp(-base))
    return pd.DataFrame({
        config.TARGET: y, "grade": grade,
        "pd_benchmark": grade_pd,
        "pd_scorecard": 1 / (1 + np.exp(-(base + latent + rng.normal(0, 1.5, n)))),
        "pd_gbm": 1 / (1 + np.exp(-(base + latent))),
    })


def test_gini_within_grade(rng: np.random.Generator) -> None:
    table = gini_by_group(_frame(rng), ["benchmark", "scorecard", "gbm"])
    assert list(table["grade"]) == ["A", "B", "C"]
    # A grade-only score cannot rank inside a grade; the informed score can.
    assert np.allclose(table["benchmark"], 0.0)
    assert (table["gbm"] > table["scorecard"]).all() and (table["gbm"] > 0.3).all()


def test_rejection_table(rng: np.random.Generator) -> None:
    df = _frame(rng)
    table = rejection_table(df, ["benchmark", "gbm"], shares=(0.1,))
    assert set(table["declined"]) == {600}
    total, n = df[config.TARGET].sum(), len(df)
    for r in table.itertuples():
        assert r.default_rate_accepted == pytest.approx((total - r.defaults_declined) / (n - 600))
        assert r.share_of_all_defaults == pytest.approx(r.defaults_declined / total)
    by = table.set_index("model")["defaults_declined"]
    assert by["LightGBM (calibrated)"] > by["Benchmark (sub_grade)"]


def test_vintage_table_and_figures(rng: np.random.Generator, tmp_path: Path) -> None:
    n = 3_000
    years = rng.choice([2012, 2013, 2014, 2015], n)
    split = pd.Series(years).map({2012: "train", 2013: "train", 2014: "validation",
                                  2015: "test"})
    df = _frame(rng, n).assign(
        **{config.DATE_COL: pd.to_datetime([f"{y}-06-01" for y in years]),
           config.SPLIT_COL: split.to_numpy()})
    table = vintage_table(df)
    assert list(table["issue_year"]) == [2012, 2013, 2014, 2015]
    assert table["n"].sum() == n
    assert plot_vintage_pd(table, tmp_path / "vintage.png").exists()

    test = df[df[config.SPLIT_COL] == "test"]
    y = test[config.TARGET].to_numpy()
    preds = {m: test[f"pd_{m}"].to_numpy() for m in ("benchmark", "scorecard", "gbm")}
    metrics = {"metrics": {"test": {m: {"mean_pd": p.mean(), "default_rate": y.mean()}
                                    for m, p in preds.items()}},
               "psi_score": {}, "final": _final_tests(y, preds, n_boot=50)}
    tables = final_tables(metrics, test, tmp_path)
    path = plot_gini_intervals(tables["m5_bootstrap_gini_test"], tables["m5_success_criterion"],
                               tmp_path / "gini.png")
    assert path.exists()


@pytest.mark.parametrize(("value", "expected"), [(2010.0, "2010"), (7, "7"), ("A", "A"),
                                                 (0.5, "0.5")])
def test_level_labels(value: object, expected: str) -> None:
    assert _level(value) == expected
