"""SHAP explanations for the LightGBM model.

SHAP values are computed with ``TreeExplainer`` on the raw (uncalibrated)
model, in log-odds units. Outputs: global importance (mean |SHAP|) and the
decomposition of three individual loans (low, median and high PD).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import joblib  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import shap  # noqa: E402

from pd_model import config  # noqa: E402
from pd_model.config import MODELS_DIR  # noqa: E402
from pd_model.evaluate import load_splits  # noqa: E402
from pd_model.gbm import GBMModel  # noqa: E402


def shap_values(model: GBMModel, X: pd.DataFrame) -> tuple[np.ndarray, float, pd.DataFrame]:
    """SHAP values (n x features, log-odds), base value and the prepared matrix."""
    prepared = model.prepare(X)
    explainer = shap.TreeExplainer(model.model)
    values = explainer.shap_values(prepared)
    base = explainer.expected_value
    if isinstance(values, list):  # older shap: one array per class
        values = values[1]
    if np.ndim(values) == 3:
        values = values[:, :, 1]
    if np.ndim(base) > 0:
        base = np.ravel(base)[-1]
    return np.asarray(values, dtype=float), float(base), prepared


def global_importance(values: np.ndarray, feature_names: list[str]) -> pd.Series:
    """Mean absolute SHAP value per feature, sorted in decreasing order."""
    return pd.Series(np.abs(values).mean(axis=0), index=feature_names).sort_values(
        ascending=False
    )


def pick_examples(pd_values: np.ndarray, n: int = 3) -> list[int]:
    """Positions of loans at evenly spaced PD quantiles (low, median, high for ``n=3``)."""
    order = np.argsort(pd_values)
    positions = np.linspace(0.05, 0.95, n) * (len(order) - 1)
    return [int(order[int(round(q))]) for q in positions]


def explain_examples(
    model: GBMModel, X: pd.DataFrame, idx: list[int]
) -> list[pd.DataFrame]:
    """Per-loan SHAP decomposition for the rows at positions ``idx``.

    Each frame has columns ``feature``, ``value``, ``shap`` sorted by |shap|,
    and attributes ``base_value`` and ``pd``.
    """
    subset = X.iloc[idx]
    values, base, prepared = shap_values(model, subset)
    pds = model.predict_proba(subset)
    out = []
    for row in range(len(idx)):
        frame = pd.DataFrame(
            {
                "feature": prepared.columns,
                "value": prepared.iloc[row].astype("object").to_numpy(),
                "shap": values[row],
            }
        )
        frame = frame.reindex(frame["shap"].abs().sort_values(ascending=False).index)
        frame.attrs.update(base_value=base, pd=float(pds[row]))
        out.append(frame.reset_index(drop=True))
    return out


def _style_axes(ax: plt.Axes) -> None:
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="x", alpha=0.3)


def plot_global_importance(importance: pd.Series, path: Path, top: int = 20) -> Path:
    """Horizontal bar chart of the top features by mean |SHAP|."""
    data = importance.head(top)[::-1]
    fig, ax = plt.subplots(figsize=(7, 0.3 * len(data) + 1.5))
    ax.barh(data.index, data.to_numpy(), color="#3b6ea5")
    ax.set_xlabel("mean |SHAP| (log-odds)")
    ax.set_title(f"{importance.index[0]} is the main driver of predicted PD")
    _style_axes(ax)
    return _save(fig, path)


def plot_example(example: pd.DataFrame, path: Path, top: int = 10) -> Path:
    """Bar chart of the largest SHAP contributions for one loan."""
    data = example.head(top)[::-1]
    colors = np.where(data["shap"] > 0, "#c0392b", "#2e8b57")
    labels = [f"{f} = {v}" for f, v in zip(data["feature"], data["value"], strict=True)]
    fig, ax = plt.subplots(figsize=(7, 0.35 * len(data) + 1.5))
    ax.barh(labels, data["shap"], color=colors)
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_xlabel("SHAP contribution (log-odds; red = more risk)")
    ax.set_title(f"Loan with PD {example.attrs.get('pd', float('nan')):.1%}")
    _style_axes(ax)
    return _save(fig, path)


def _save(fig: plt.Figure, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=config.FIGURE_DPI)
    plt.close(fig)
    return path


def main(argv: list[str] | None = None) -> None:
    """SHAP figures on a sample of validation loans (test only with ``--final``)."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--final", action="store_true", help="Explain test-set loans.")
    parser.add_argument("--sample", type=int, default=5000)
    args = parser.parse_args(argv)
    split = "test" if args.final else "validation"
    df = load_splits(include_test=args.final)[split]
    df = df.sample(min(args.sample, len(df)), random_state=config.SEED).reset_index(drop=True)
    model: GBMModel = joblib.load(MODELS_DIR / "gbm.joblib")

    values, _, prepared = shap_values(model, df)
    importance = global_importance(values, list(prepared.columns))
    plot_global_importance(importance, config.FIGURES_DIR / "shap_global_importance.png")
    importance.to_csv(MODELS_DIR / "shap_importance.csv")
    idx = pick_examples(model.predict_proba(df))
    for name, example in zip(("low", "median", "high"), explain_examples(model, df, idx),
                             strict=True):
        plot_example(example, config.FIGURES_DIR / f"shap_example_{name}_pd.png")
    print(importance.head(20).to_string())


if __name__ == "__main__":
    main()
