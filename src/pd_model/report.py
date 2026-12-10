"""Figures and tables for README and validation report.

Every function works on in-memory data so that it can be tested; ``main()``
reads the predictions and metrics written by ``evaluate`` and saves PNGs
(150 dpi) in ``reports/figures`` and tables in ``reports``.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import roc_curve  # noqa: E402

from pd_model import config  # noqa: E402
from pd_model.config import MODELS_DIR, SPLIT_COL  # noqa: E402
from pd_model.evaluate import (  # noqa: E402
    brier,
    calibration_table,
    gini,
)

MODEL_LABELS: dict[str, str] = {
    "benchmark": "Benchmark (sub_grade)",
    "scorecard": "Scorecard (WoE + logit)",
    "gbm_raw": "LightGBM (raw)",
    "gbm": "LightGBM (calibrated)",
}


def _style(ax: plt.Axes) -> None:
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(alpha=0.3)


def save_figure(fig: plt.Figure, path: Path) -> Path:
    """Save ``fig`` as PNG at ``config.FIGURE_DPI`` and close it."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=config.FIGURE_DPI)
    plt.close(fig)
    return path


def plot_roc(curves: dict[str, tuple[np.ndarray, np.ndarray]], path: Path, sample: str) -> Path:
    """ROC curves of several models; the title names the model with the highest Gini."""
    fig, ax = plt.subplots(figsize=(6, 6))
    ginis = {}
    for name, (y, p) in curves.items():
        fpr, tpr, _ = roc_curve(y, p)
        ginis[name] = gini(y, p)
        ax.plot(fpr, tpr, label=f"{MODEL_LABELS.get(name, name)}  Gini {ginis[name]:.3f}")
    ax.plot([0, 1], [0, 1], color="grey", linestyle="--", linewidth=0.8)
    best = max(ginis, key=ginis.get)
    ax.set_title(f"{MODEL_LABELS.get(best, best)} ranks best on {sample}")
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.legend(loc="lower right", fontsize=8)
    _style(ax)
    return save_figure(fig, path)


def plot_calibration(
    y: np.ndarray, p_before: np.ndarray, p_after: np.ndarray, path: Path, sample: str,
    n_bins: int = 10,
) -> Path:
    """Decile calibration curve before and after calibration."""
    fig, ax = plt.subplots(figsize=(6, 6))
    b_before, b_after = brier(y, p_before), brier(y, p_after)
    for label, p, b in (("before", p_before, b_before), ("after", p_after, b_after)):
        table = calibration_table(y, p, n_bins)
        ax.plot(table["mean_pd"], table["observed_rate"], marker="o",
                label=f"{label} calibration (Brier {b:.4f})")
    lim = float(max(np.max(p_before), np.max(p_after), np.mean(y) * 2))
    ax.plot([0, lim], [0, lim], color="grey", linestyle="--", linewidth=0.8)
    verdict = "improves" if b_after < b_before else "does not improve"
    ax.set_title(f"Calibration {verdict} the Brier score on {sample}")
    ax.set_xlabel("Mean predicted PD (decile)")
    ax.set_ylabel("Observed default rate")
    ax.legend(loc="upper left", fontsize=8)
    _style(ax)
    return save_figure(fig, path)


def default_rate_by(df: pd.DataFrame, by: str, target: str = config.TARGET) -> pd.DataFrame:
    """Number of loans and observed default rate per value of ``by``."""
    table = df.groupby(by, observed=True)[target].agg(n="size", default_rate="mean")
    return table.reset_index()


def plot_default_rate(df: pd.DataFrame, by: str, path: Path, target: str = config.TARGET) -> Path:
    """Bar chart of the observed default rate per value of ``by`` (e.g. issue year, grade)."""
    table = default_rate_by(df, by, target)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(table[by].astype(str), table["default_rate"], color="#3b6ea5")
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    lo = table.loc[table["default_rate"].idxmin()]
    hi = table.loc[table["default_rate"].idxmax()]
    ax.set_title(
        f"Default rate ranges from {lo['default_rate']:.1%} ({lo[by]}) "
        f"to {hi['default_rate']:.1%} ({hi[by]})"
    )
    ax.set_xlabel(by)
    ax.set_ylabel("Observed default rate")
    _style(ax)
    return save_figure(fig, path)


def metrics_table(metrics: dict[str, dict[str, dict[str, float]]]) -> pd.DataFrame:
    """Flatten ``{split: {model: {metric: value}}}`` into one row per (model, split)."""
    rows = [
        {"model": MODEL_LABELS.get(model, model), "split": split, **values}
        for split, by_model in metrics.items()
        for model, values in by_model.items()
    ]
    return pd.DataFrame(rows).sort_values(["model", "split"]).reset_index(drop=True)


def to_markdown(df: pd.DataFrame, floatfmt: str = ".4f") -> str:
    """Render a DataFrame as a GitHub markdown table (no extra dependency)."""

    def fmt(v: object) -> str:
        return format(v, floatfmt) if isinstance(v, float) else str(v)

    header = "| " + " | ".join(map(str, df.columns)) + " |"
    sep = "| " + " | ".join("---" for _ in df.columns) + " |"
    body = ["| " + " | ".join(fmt(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join([header, sep, *body]) + "\n"


def write_table(df: pd.DataFrame, stem: Path) -> tuple[Path, Path]:
    """Write ``df`` as ``<stem>.csv`` and ``<stem>.md``."""
    stem.parent.mkdir(parents=True, exist_ok=True)
    csv_path, md_path = stem.with_suffix(".csv"), stem.with_suffix(".md")
    df.to_csv(csv_path, index=False)
    md_path.write_text(to_markdown(df), encoding="utf-8")
    return csv_path, md_path


def main() -> None:
    """Build figures and tables from ``evaluate`` outputs."""
    preds = pd.read_parquet(MODELS_DIR / "predictions.parquet")
    metrics = json.loads((MODELS_DIR / "metrics.json").read_text(encoding="utf-8"))
    write_table(metrics_table(metrics["metrics"]), config.REPORTS_DIR / "metrics")

    sample = "test" if "test" in set(preds[SPLIT_COL]) else "validation"
    df = preds[preds[SPLIT_COL] == sample]
    y = df[config.TARGET].to_numpy()
    curves = {
        c.removeprefix("pd_"): (y, df[c].to_numpy())
        for c in df.columns
        if c.startswith("pd_") and c != "pd_gbm_raw"
    }
    plot_roc(curves, config.FIGURES_DIR / f"roc_{sample}.png", sample)
    if {"pd_gbm_raw", "pd_gbm"} <= set(df.columns):
        plot_calibration(y, df["pd_gbm_raw"].to_numpy(), df["pd_gbm"].to_numpy(),
                         config.FIGURES_DIR / f"calibration_{sample}.png", sample)

    preds["issue_year"] = pd.to_datetime(preds[config.DATE_COL]).dt.year
    plot_default_rate(preds, "issue_year", config.FIGURES_DIR / "default_rate_by_vintage.png")
    if "grade" in preds.columns:
        plot_default_rate(preds, "grade", config.FIGURES_DIR / "default_rate_by_grade.png")


if __name__ == "__main__":
    main()
