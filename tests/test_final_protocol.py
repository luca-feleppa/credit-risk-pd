"""Test-set protocol on synthetic data: freeze hashes, single run, bootstrap criterion, tables."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from pd_model import config
from pd_model.evaluate import (
    BootstrapResult,
    _bootstrap_indices,
    _final_tests,
    guard_single_final_run,
    sha256,
    success_criterion,
    summary_metrics,
    verify_frozen_artifacts,
)
from pd_model.freeze import freeze
from pd_model.report import final_tables


@pytest.fixture
def artifacts(tmp_path: Path) -> tuple[Path, ...]:
    files = []
    for name in ("benchmark.joblib", "gbm.joblib"):
        path = tmp_path / name
        path.write_bytes(name.encode() * 100)
        files.append(path)
    return tuple(files)


def test_freeze_then_verify(artifacts: tuple[Path, ...], tmp_path: Path) -> None:
    freeze_file = tmp_path / "freeze.json"
    hashes = freeze(freeze_file, artifacts)
    assert hashes["gbm.joblib"] == sha256(artifacts[1])
    assert json.loads(freeze_file.read_text())["main_model"] == config.MAIN_MODEL
    assert verify_frozen_artifacts(freeze_file, artifacts) == hashes
    with pytest.raises(RuntimeError, match="written once"):
        freeze(freeze_file, artifacts)


def test_verify_detects_a_changed_model(artifacts: tuple[Path, ...], tmp_path: Path) -> None:
    freeze_file = tmp_path / "freeze.json"
    freeze(freeze_file, artifacts)
    artifacts[1].write_bytes(b"retrained after the freeze")
    with pytest.raises(RuntimeError, match="gbm.joblib"):
        verify_frozen_artifacts(freeze_file, artifacts)


def test_verify_requires_a_freeze(artifacts: tuple[Path, ...], tmp_path: Path) -> None:
    with pytest.raises(RuntimeError, match="freeze"):
        verify_frozen_artifacts(tmp_path / "missing.json", artifacts)


def test_final_run_happens_once(tmp_path: Path) -> None:
    marker = tmp_path / "done.json"
    guard_single_final_run(marker)
    marker.write_text("{}")
    with pytest.raises(RuntimeError, match="only once"):
        guard_single_final_run(marker)


@pytest.mark.parametrize(
    ("point", "low", "expected"),
    [(0.05, 0.02, True), (0.05, -0.01, False), (-0.02, -0.05, False), (0.0, 0.0, False)],
)
def test_success_criterion(point: float, low: float, expected: bool) -> None:
    assert success_criterion(BootstrapResult(point, low, point + 0.03, 1000)) is expected


def test_bootstrap_indices_stream_is_reproducible() -> None:
    a = list(_bootstrap_indices(50, 3, seed=7))
    b = list(_bootstrap_indices(50, 3, seed=7))
    assert all(np.array_equal(x, y) for x, y in zip(a, b, strict=True))
    assert all(x.shape == (50,) and x.max() < 50 for x in a)


def _synthetic_scores(rng: np.random.Generator, n: int = 3_000) -> tuple[np.ndarray, dict]:
    latent = rng.normal(size=n)
    y = (rng.random(n) < 1 / (1 + np.exp(-(-2 + 1.2 * latent)))).astype(int)
    strong = 1 / (1 + np.exp(-(-2 + 1.2 * latent + rng.normal(0, 0.3, n))))
    weak = 1 / (1 + np.exp(-(-2 + 0.4 * latent + rng.normal(0, 1.0, n))))
    return y, {"benchmark": weak, "scorecard": weak * 0.9 + 0.01, "gbm": strong}


def test_final_tests_criterion_and_cis(rng: np.random.Generator) -> None:
    y, preds = _synthetic_scores(rng)
    out = _final_tests(y, preds, n_boot=200)
    assert out["main_model"] == config.MAIN_MODEL == "gbm"
    gbm = out["gini_vs_benchmark"]["gbm"]
    assert gbm["is_main_model"] and gbm["success"] and gbm["low"] > 0
    for res in out["bootstrap_gini"].values():
        assert res["low"] <= res["point"] <= res["high"]
        assert res["auc_low"] == pytest.approx((res["low"] + 1) / 2)
    # Identical ranking -> no significant gap: the criterion is not met.
    assert not out["gini_vs_benchmark"]["scorecard"]["success"]


def test_final_tables(rng: np.random.Generator, tmp_path: Path) -> None:
    y, preds = _synthetic_scores(rng)
    frame = pd.DataFrame({f"pd_{m}": p for m, p in preds.items()})
    frame[config.TARGET] = y
    frame[config.SPLIT_COL] = "test"
    metrics = {
        "metrics": {"test": {m: summary_metrics(y, p) for m, p in preds.items()}},
        "psi_score": {"validation": {m: 0.02 for m in preds}, "test": {m: 0.3 for m in preds}},
        "final": _final_tests(y, preds, n_boot=100),
    }
    tables = final_tables(metrics, frame, tmp_path)
    assert len(tables["m5_calibration_deciles_test"]) == 10 * len(preds)
    assert set(tables["m5_psi_score"]["label_test"]) == {"unstable"}
    assert tables["m5_success_criterion"]["main_model"].sum() == 1
    assert (tmp_path / "m5_success_criterion.md").exists()
