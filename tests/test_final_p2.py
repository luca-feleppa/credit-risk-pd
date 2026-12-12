"""P2-4 guards and decision rules, on synthetic data (the real test is never read here)."""

import numpy as np
import pandas as pd
import pytest

from pd_model import config, final_p2, stage_b


def test_freeze_detects_changed_artifacts(tmp_path):
    art = tmp_path / "model.bin"
    art.write_bytes(b"abc")
    freeze = tmp_path / "freeze.json"
    final_p2.write_freeze(freeze, {"m": art})
    final_p2.verify_freeze(freeze, {"m": art})
    with pytest.raises(RuntimeError):
        final_p2.write_freeze(freeze, {"m": art})  # written once
    art.write_bytes(b"abd")
    with pytest.raises(RuntimeError, match="differ"):
        final_p2.verify_freeze(freeze, {"m": art})


def test_single_run_guard(tmp_path):
    marker = tmp_path / "done.json"
    final_p2.guard(marker)
    with pytest.raises(RuntimeError):
        final_p2.guard(marker, resume=True)  # nothing to resume
    marker.write_text("{}")
    with pytest.raises(RuntimeError, match="only once"):
        final_p2.guard(marker)
    final_p2.guard(marker, resume=True)


def test_primary_comparisons_use_bonferroni_level():
    levels = {c.label: c.level for c in final_p2.COMPARISONS}
    primary = [c for c in final_p2.COMPARISONS if c.kind == "primary"]
    assert len(primary) == 4
    assert all(c.level == pytest.approx(0.9875) for c in primary)
    assert all(v == 0.95 for k, v in levels.items()
               if k not in {c.label for c in primary})


def _preds(rng, y, rows, signal):
    p = 1 / (1 + np.exp(-(signal * (y - 0.5) * 2 + rng.normal(0, 1, len(y)))))
    return pd.DataFrame({"row": rows, config.TARGET: y, "pd_raw": p, "pd": p})


def test_comparison_rules_success_relevance_and_robustness():
    rng = np.random.default_rng(0)
    n = 6000
    y = (rng.uniform(size=n) < 0.15).astype(int)
    rows = np.arange(n)
    preds = {"a1": _preds(rng, y, rows, 0.3), "a3": _preds(rng, y, rows, 1.0),
             "a6": _preds(rng, y, rows, 0.3)}
    val = {"a1": _preds(rng, y, rows, 1.0), "a3": _preds(rng, y, rows, 0.2),
           "a6": _preds(rng, y, rows, 0.3)}
    comps = (final_p2.COMPARISONS[0], final_p2.COMPARISONS[1])
    out = final_p2.comparison_rows(preds, val, comps, n_boot=100).set_index("comparison")
    a3 = out.loc[comps[0].label]
    assert a3["success"] and a3["ci_low"] > 0 and a3["practical_relevance"] == "yes"
    assert not bool(a3["robust"])  # worse on validation: not robust
    assert not out.loc[comps[1].label]["success"]


def test_paired_rows_follow_the_a5_sample():
    rng = np.random.default_rng(1)
    y = (rng.uniform(size=100) < 0.2).astype(int)
    preds = {"a1": _preds(rng, y, np.arange(100), 0.5),
             "a5": _preds(rng, y[[3, 10, 50]], np.array([3, 10, 50]), 0.5)}
    both = final_p2._paired(preds, "a5", "a1")
    assert both["row"].tolist() == [3, 10, 50]
    assert final_p2.a1_on_a5_rows(preds)["row"].tolist() == [3, 10, 50]


def test_stage_b_2015_fits_on_the_window_and_predicts_the_test_year():
    rng = np.random.default_rng(2)
    months = pd.date_range("2010-01-01", "2015-12-01", freq="MS")
    df = pd.DataFrame({stage_b.MONTH: np.repeat(months, 200)})
    for c in stage_b.MACRO:
        df[c] = np.repeat(rng.normal(size=len(months)), 200)
    df["pd_base"] = rng.uniform(0.05, 0.3, len(df))
    df[config.TARGET] = (rng.uniform(size=len(df)) < df["pd_base"]).astype(int)
    window = df[df[stage_b.MONTH].dt.year <= 2014]
    test = df[df[stage_b.MONTH].dt.year == 2015]
    out = final_p2.stage_b_2015(window, test)
    s = out["summary"].set_index("model")
    assert s.loc["B0", "mean_pd"] == pytest.approx(test["pd_base"].mean())
    assert (out["coefficients"]["loans"] == len(window)).all()
    assert out["coefficients"]["months"].iloc[0] == 60


def test_comparison_figure_is_written(tmp_path):
    comps = pd.DataFrame([
        {"comparison": c.label, "kind": c.kind, "n": 20_000 if c.model == "a5" else 283_026,
         "difference": d, "ci_low": d - 0.003, "ci_high": d + 0.003}
        for c, d in zip(final_p2.COMPARISONS, [0.007, 0.001, -0.02, 0.0, 0.001, -0.009,
                                               0.002, 0.002], strict=True)])
    path = final_p2.plot_comparisons(comps, tmp_path / "fig.png")
    assert path.exists() and path.stat().st_size > 0
