"""Performance metrics: discrimination, calibration, stability, bootstrap.

Also hosts the shared helpers used by the model modules to load the
feature dataset split by issue year (the split logic lives only in
``pd_model.split``) and to select model features. The test
split is only loaded when explicitly requested (``--final``), which is the
milestone-5 guard: no development choice may depend on it.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import warnings
from collections.abc import Callable, Iterator
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, roc_auc_score, roc_curve

from pd_model import config
from pd_model.config import MODELS_DIR, SPLIT_COL
from pd_model.split import assign_split, split_out_of_time

ArrayLike = np.ndarray | pd.Series | list

# --------------------------------------------------------------------------
# Discrimination
# --------------------------------------------------------------------------


def _as_arrays(y: ArrayLike, p: ArrayLike) -> tuple[np.ndarray, np.ndarray]:
    """Return ``y`` and ``p`` as float numpy arrays of equal length."""
    y_arr = np.asarray(y, dtype=float)
    p_arr = np.asarray(p, dtype=float)
    if y_arr.shape != p_arr.shape:
        raise ValueError(f"Shape mismatch: y {y_arr.shape} vs p {p_arr.shape}")
    return y_arr, p_arr


def auc(y: ArrayLike, p: ArrayLike) -> float:
    """Area under the ROC curve (higher ``p`` = more likely default)."""
    y_arr, p_arr = _as_arrays(y, p)
    return float(roc_auc_score(y_arr, p_arr))


def gini(y: ArrayLike, p: ArrayLike) -> float:
    """Gini coefficient (accuracy ratio): ``2 * AUC - 1``."""
    return 2.0 * auc(y, p) - 1.0


def ks_statistic(y: ArrayLike, p: ArrayLike) -> float:
    """Kolmogorov-Smirnov statistic: max distance between the score CDFs of goods and bads."""
    y_arr, p_arr = _as_arrays(y, p)
    fpr, tpr, _ = roc_curve(y_arr, p_arr)
    return float(np.max(tpr - fpr))


# --------------------------------------------------------------------------
# Calibration
# --------------------------------------------------------------------------


def brier(y: ArrayLike, p: ArrayLike) -> float:
    """Brier score: mean squared error between PD and the 0/1 outcome."""
    y_arr, p_arr = _as_arrays(y, p)
    return float(brier_score_loss(y_arr, p_arr))


def calibration_table(y: ArrayLike, p: ArrayLike, n_bins: int = 10) -> pd.DataFrame:
    """Mean predicted PD vs observed default rate by quantile bin of ``p``.

    Bins are built on the rank of ``p`` so that ties never collapse bins.
    """
    y_arr, p_arr = _as_arrays(y, p)
    ranks = pd.Series(p_arr).rank(method="first")
    bins = pd.qcut(ranks, q=min(n_bins, len(p_arr)), labels=False)
    df = pd.DataFrame({"bin": bins, "y": y_arr, "p": p_arr})
    table = df.groupby("bin").agg(
        n=("y", "size"), mean_pd=("p", "mean"), observed_rate=("y", "mean")
    )
    table["difference"] = table["mean_pd"] - table["observed_rate"]
    return table.reset_index()


def pd_by_group(y: ArrayLike, p: ArrayLike, groups: ArrayLike) -> pd.DataFrame:
    """Mean predicted PD vs observed default rate for each group (e.g. grade)."""
    y_arr, p_arr = _as_arrays(y, p)
    df = pd.DataFrame({"group": np.asarray(groups), "y": y_arr, "p": p_arr})
    table = df.groupby("group", observed=True).agg(
        n=("y", "size"), mean_pd=("p", "mean"), observed_rate=("y", "mean")
    )
    table["difference"] = table["mean_pd"] - table["observed_rate"]
    return table.reset_index()


# --------------------------------------------------------------------------
# Stability
# --------------------------------------------------------------------------


def _is_categorical(values: pd.Series) -> bool:
    return not pd.api.types.is_numeric_dtype(values) or pd.api.types.is_bool_dtype(values)


def _bin_shares(
    expected: pd.Series, actual: pd.Series, n_bins: int
) -> tuple[np.ndarray, np.ndarray]:
    """Shares of ``expected`` and ``actual`` per bin (missing values get their own bin)."""
    if _is_categorical(expected):
        e_counts = expected.astype("object").fillna("__missing__").value_counts()
        a_counts = actual.astype("object").fillna("__missing__").value_counts()
        index = e_counts.index.union(a_counts.index)
        e = e_counts.reindex(index, fill_value=0).to_numpy(dtype=float)
        a = a_counts.reindex(index, fill_value=0).to_numpy(dtype=float)
    else:
        e_num = expected.to_numpy(dtype=float)
        a_num = actual.to_numpy(dtype=float)
        finite = e_num[~np.isnan(e_num)]
        if finite.size == 0:  # expected entirely missing: one value bin + the missing bin
            edges = np.array([-np.inf, np.inf])
        else:
            edges = np.unique(np.quantile(finite, np.linspace(0, 1, n_bins + 1)))
            edges[0], edges[-1] = -np.inf, np.inf
        if len(edges) < 2:
            edges = np.array([-np.inf, np.inf])

        def counts(x: np.ndarray) -> np.ndarray:
            binned = np.histogram(x[~np.isnan(x)], bins=edges)[0].astype(float)
            return np.append(binned, np.isnan(x).sum())

        e, a = counts(e_num), counts(a_num)
    return e / e.sum(), a / a.sum()


def psi(expected: ArrayLike, actual: ArrayLike, n_bins: int = 10, eps: float = 1e-6) -> float:
    """Population Stability Index of ``actual`` relative to ``expected``.

    Numeric inputs are binned on the quantiles of ``expected``; non-numeric
    inputs use their categories. Empty bins are floored at ``eps``.
    """
    e_share, a_share = _bin_shares(pd.Series(expected), pd.Series(actual), n_bins)
    e_share = np.clip(e_share, eps, None)
    a_share = np.clip(a_share, eps, None)
    return float(np.sum((a_share - e_share) * np.log(a_share / e_share)))


def psi_label(value: float) -> str:
    """Traffic-light reading of a PSI value: stable / monitor / unstable."""
    if value < config.PSI_STABLE:
        return "stable"
    if value <= config.PSI_UNSTABLE:
        return "monitor"
    return "unstable"


# --------------------------------------------------------------------------
# Bootstrap
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class BootstrapResult:
    """Point estimate and percentile confidence interval."""

    point: float
    low: float
    high: float
    n_boot: int
    level: float = 0.95


def _bootstrap_indices(n: int, n_boot: int, seed: int) -> Iterator[np.ndarray]:
    """Resampled row indices, one resample at a time (same seed = same resamples)."""
    rng = np.random.default_rng(seed)
    for _ in range(n_boot):
        yield rng.integers(0, n, size=n)


def _percentile_ci(stats: np.ndarray, level: float) -> tuple[float, float]:
    alpha = (1.0 - level) / 2.0
    return float(np.quantile(stats, alpha)), float(np.quantile(stats, 1.0 - alpha))


def bootstrap_metric(
    y: ArrayLike,
    p: ArrayLike,
    metric: Callable[[np.ndarray, np.ndarray], float] = gini,
    n_boot: int = config.N_BOOTSTRAP,
    seed: int = config.SEED,
    level: float = 0.95,
) -> BootstrapResult:
    """Percentile bootstrap confidence interval of ``metric(y, p)``.

    Resamples containing a single class are skipped.
    """
    y_arr, p_arr = _as_arrays(y, p)
    stats = []
    for idx in _bootstrap_indices(len(y_arr), n_boot, seed):
        y_b = y_arr[idx]
        if y_b.min() == y_b.max():
            continue
        stats.append(metric(y_b, p_arr[idx]))
    low, high = _percentile_ci(np.asarray(stats), level)
    return BootstrapResult(metric(y_arr, p_arr), low, high, len(stats), level)


def bootstrap_gini_difference(
    y: ArrayLike,
    p_model: ArrayLike,
    p_bench: ArrayLike,
    n_boot: int = config.N_BOOTSTRAP,
    seed: int = config.SEED,
    level: float = 0.95,
) -> BootstrapResult:
    """Paired bootstrap of ``Gini(model) - Gini(benchmark)`` on the same resamples."""
    y_arr, pm = _as_arrays(y, p_model)
    _, pb = _as_arrays(y, p_bench)
    diffs = []
    for idx in _bootstrap_indices(len(y_arr), n_boot, seed):
        y_b = y_arr[idx]
        if y_b.min() == y_b.max():
            continue
        diffs.append(gini(y_b, pm[idx]) - gini(y_b, pb[idx]))
    low, high = _percentile_ci(np.asarray(diffs), level)
    point = gini(y_arr, pm) - gini(y_arr, pb)
    return BootstrapResult(point, low, high, len(diffs), level)


def summary_metrics(y: ArrayLike, p: ArrayLike) -> dict[str, float]:
    """All point metrics for one model on one sample."""
    y_arr, p_arr = _as_arrays(y, p)
    return {
        "n": float(len(y_arr)),
        "default_rate": float(y_arr.mean()),
        "mean_pd": float(p_arr.mean()),
        "auc": auc(y_arr, p_arr),
        "gini": gini(y_arr, p_arr),
        "ks": ks_statistic(y_arr, p_arr),
        "brier": brier(y_arr, p_arr),
    }


# --------------------------------------------------------------------------
# Shared data helpers for the model modules
# --------------------------------------------------------------------------


def load_splits(
    path: Path = config.FEATURES_PARQUET, include_test: bool = False
) -> dict[str, pd.DataFrame]:
    """Load the feature dataset split by issue year with ``pd_model.split``.

    The split is always recomputed from the issue date by
    ``split.split_out_of_time`` (which also checks that the sets are disjoint
    and ordered in time); a stored ``split`` column, if present, must agree
    with it. The test split is returned only when ``include_test`` is True.

    Raises:
        ValueError: if a stored split column disagrees with ``pd_model.split``.
    """
    df = pd.read_parquet(path)
    if SPLIT_COL in df.columns:
        expected = assign_split(df[config.DATE_COL])
        mismatch = int((df[SPLIT_COL].astype("object") != expected).sum())
        if mismatch:
            raise ValueError(f"{mismatch} rows have a stored split that disagrees with split.py")
    splits = split_out_of_time(df)
    names = ["train", "validation"] + (["test"] if include_test else [])
    return {name: splits[name].reset_index(drop=True) for name in names}


def _is_excluded(col: str) -> bool:
    excluded = (
        {config.TARGET, config.DATE_COL, SPLIT_COL}
        | set(config.LEAKAGE_COLUMNS)
        | set(config.ID_TEXT_COLUMNS)
        | set(config.LENDER_COLUMNS)
        | set(config.EXCLUDED_FEATURES)
    )
    prefixes = config.LEAKAGE_PREFIXES + config.EXCLUDED_FEATURE_PREFIXES + ("issue_",)
    if col.endswith(config.MISSING_FLAG_SUFFIX):  # the flag of an excluded variable
        base = col.removesuffix(config.MISSING_FLAG_SUFFIX)
        if base not in config.REPLACED_RAW_COLUMNS and _is_excluded(base):
            return True
    return col in excluded or col.startswith(prefixes)


def model_feature_columns(df: pd.DataFrame) -> list[str]:
    """Candidate features for the main models.

    Drops target, split and date columns (anything starting with ``issue_``),
    leakage columns, identifiers/free text, the lender's own risk outputs
    (grade, sub_grade, int_rate), the exclusions approved after the EDA
    (``config.EXCLUDED_FEATURES``, E1-E9: the columns stay in the data), plus
    datetime columns.
    """
    return [
        c
        for c in df.columns
        if not _is_excluded(c) and not pd.api.types.is_datetime64_any_dtype(df[c])
    ]


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------


def _predict_all(models: dict[str, object], df: pd.DataFrame) -> dict[str, np.ndarray]:
    preds: dict[str, np.ndarray] = {}
    for name, model in models.items():
        preds[name] = np.asarray(model.predict_proba(df), dtype=float)  # type: ignore[attr-defined]
        if getattr(model, "calibrator", None) is not None:
            preds[f"{name}_raw"] = np.asarray(model.predict_raw(df), dtype=float)  # type: ignore[attr-defined]
    return preds


def _load_models() -> dict[str, object]:
    import joblib

    models: dict[str, object] = {}
    for name in ("benchmark", "scorecard", "gbm"):
        path = MODELS_DIR / f"{name}.joblib"
        if path.exists():
            models[name] = joblib.load(path)
    if not models:
        raise FileNotFoundError(f"No fitted models in {MODELS_DIR}; run the training step first.")
    return models


def success_criterion(diff: BootstrapResult) -> bool:
    """Pre-registered criterion: Gini(model) > Gini(benchmark) and 95% CI of the gap above 0."""
    return bool(diff.point > 0 and diff.low > 0)


def _final_tests(
    y: np.ndarray, preds: dict[str, np.ndarray], n_boot: int = config.N_BOOTSTRAP
) -> dict[str, dict]:
    """Bootstrap CIs on the test set and the pre-registered success criterion.

    Every model gets a percentile CI of its Gini (and of its AUC, which is
    ``(Gini + 1) / 2``). The paired difference against the benchmark uses the
    same resamples for both models. The success criterion applies to the main
    model (``config.MAIN_MODEL``); the scorecard comparison is secondary.
    """
    out: dict[str, dict] = {"bootstrap_gini": {}, "gini_vs_benchmark": {},
                            "main_model": config.MAIN_MODEL}
    for name, p in preds.items():
        res = asdict(bootstrap_metric(y, p, gini, n_boot=n_boot))
        res["auc_low"], res["auc_high"] = (res["low"] + 1) / 2, (res["high"] + 1) / 2
        out["bootstrap_gini"][name] = res
    if "benchmark" in preds:
        for name in ("gbm", "scorecard"):
            if name in preds:
                res = bootstrap_gini_difference(y, preds[name], preds["benchmark"], n_boot=n_boot)
                out["gini_vs_benchmark"][name] = {
                    **asdict(res),
                    "success": success_criterion(res),
                    "is_main_model": name == config.MAIN_MODEL,
                }
    return out


def sha256(path: Path) -> str:
    """SHA-256 of a file, read in 1 MiB blocks."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def verify_frozen_artifacts(
    freeze_file: Path = config.FREEZE_FILE,
    artifacts: tuple[Path, ...] = config.FROZEN_ARTIFACTS,
) -> dict[str, str]:
    """Check that models and features are byte-identical to those frozen before the test.

    Raises:
        RuntimeError: if the freeze file is missing or any hash differs.
    """
    if not Path(freeze_file).exists():
        raise RuntimeError(f"No freeze file {freeze_file}: freeze the pre-registration first")
    frozen = json.loads(Path(freeze_file).read_text(encoding="utf-8"))["sha256"]
    current = {Path(a).name: sha256(a) for a in artifacts}
    changed = [name for name, h in current.items() if frozen.get(name) != h]
    if changed:
        raise RuntimeError(f"Artifacts changed after the freeze: {changed}")
    return current


def guard_single_final_run(marker: Path = config.FINAL_MARKER) -> None:
    """Refuse a second evaluation on the test set."""
    if Path(marker).exists():
        raise RuntimeError(
            f"The test set has already been evaluated ({marker}); it is used only once."
        )


def main(argv: list[str] | None = None) -> None:
    """Evaluate the saved models on train/validation (and test with ``--final``)."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--final", action="store_true", help="Also evaluate on the test set (milestone 5 only)."
    )
    args = parser.parse_args(argv)
    if args.final:
        guard_single_final_run()
        verified = verify_frozen_artifacts()
        warnings.warn(
            "FINAL EVALUATION: the test set is used now. It must be used once; "
            "no model change is allowed after reading these results.",
            stacklevel=1,
        )
    splits = load_splits(include_test=args.final)
    models = _load_models()

    results: dict[str, dict] = {"metrics": {}, "psi_score": {}}
    frames = []
    train_preds: dict[str, np.ndarray] = {}
    for split_name, df in splits.items():
        y = df[config.TARGET].to_numpy(dtype=float)
        preds = _predict_all(models, df)
        if split_name == "train":
            train_preds = preds
        results["metrics"][split_name] = {m: summary_metrics(y, p) for m, p in preds.items()}
        if split_name != "train":
            results["psi_score"][split_name] = {
                m: psi(train_preds[m], p) for m, p in preds.items() if m in train_preds
            }
        if split_name == "test":
            results["final"] = _final_tests(y, preds)
        frame = pd.DataFrame({f"pd_{m}": p for m, p in preds.items()})
        frame[SPLIT_COL] = split_name
        frame[config.TARGET] = y
        for col in (config.DATE_COL, "grade", config.BENCHMARK_COL):
            if col in df.columns:
                frame[col] = df[col].to_numpy()
        frames.append(frame)

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    pd.concat(frames, ignore_index=True).to_parquet(MODELS_DIR / "predictions.parquet")
    (MODELS_DIR / "metrics.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    if args.final:
        config.FINAL_MARKER.write_text(
            json.dumps({"verified_sha256": verified}, indent=2), encoding="utf-8"
        )
    print(json.dumps(results["metrics"], indent=2))


if __name__ == "__main__":
    main()
