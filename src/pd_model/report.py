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
    pd_by_group,
    psi_label,
)

TABLES_DIR: Path = config.REPORTS_DIR / "tables"

MODEL_LABELS: dict[str, str] = {
    "benchmark": "Benchmark (sub_grade)",
    "scorecard_raw": "Scorecard (raw)",
    "scorecard": "Scorecard (calibrated)",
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
    n_bins: int = 10, model: str = "",
) -> Path:
    """Decile calibration curve before and after calibration."""
    fig, ax = plt.subplots(figsize=(6, 6))
    b_before, b_after = brier(y, p_before), brier(y, p_after)
    top = float(np.mean(y))
    for label, p, b in (("before", p_before, b_before), ("after", p_after, b_after)):
        table = calibration_table(y, p, n_bins)
        ax.plot(table["mean_pd"], table["observed_rate"], marker="o",
                label=f"{label} calibration (Brier {b:.4f}, mean PD {np.mean(p):.1%})")
        top = max(top, float(table["mean_pd"].max()), float(table["observed_rate"].max()))
    lim = top * 1.1
    ax.plot([0, lim], [0, lim], color="grey", linestyle="--", linewidth=0.8)
    ax.set_xlim(0, lim)
    ax.set_ylim(0, lim)
    verdict = "improves" if b_after < b_before else "does not improve"
    prefix = f"{model}: c" if model else "C"
    in_sample = "\n(in-sample: the calibrator is fitted on this sample)"
    note = in_sample if sample == "validation" else ""
    ax.set_title(f"{prefix}alibration {verdict} the Brier score on {sample}; "
                 f"observed rate {np.mean(y):.1%}{note}", fontsize=9)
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


def write_markdown_table(df: pd.DataFrame, path: Path, title: str) -> Path:
    """Write ``df`` as a markdown table under a ``# title`` heading."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f"# {title}" + "\n\n" + to_markdown(df), encoding="utf-8")
    return path


def write_table(df: pd.DataFrame, stem: Path) -> tuple[Path, Path]:
    """Write ``df`` as ``<stem>.csv`` and ``<stem>.md``."""
    stem.parent.mkdir(parents=True, exist_ok=True)
    csv_path, md_path = stem.with_suffix(".csv"), stem.with_suffix(".md")
    df.to_csv(csv_path, index=False)
    md_path.write_text(to_markdown(df), encoding="utf-8")
    return csv_path, md_path


def choose_main_model(validation: dict[str, dict[str, float]],
                      tie: float = config.MAIN_MODEL_TIE) -> tuple[str, pd.DataFrame]:
    """Main model by the pre-registered rule (PREREGISTRATION.md, section 7.1).

    Highest validation Gini of the uncalibrated PD between scorecard and
    LightGBM; the scorecard wins when the gap is below ``tie``.
    """
    gini_sc = validation["scorecard_raw"]["gini"]
    gini_gbm = validation["gbm_raw"]["gini"]
    main_model = "gbm" if gini_gbm - gini_sc >= tie else "scorecard"
    table = pd.DataFrame({
        "model": ["scorecard", "gbm"],
        "validation_gini_raw": [gini_sc, gini_gbm],
        "main_model": [main_model == "scorecard", main_model == "gbm"],
    })
    return main_model, table


def final_tables(
    metrics: dict, preds: pd.DataFrame, tables_dir: Path = TABLES_DIR, n_bins: int = 10
) -> dict[str, pd.DataFrame]:
    """Milestone-5 tables from the ``--final`` outputs; written as markdown in ``tables_dir``.

    - ``m5_metrics_all_splits``: AUC, Gini, KS, Brier, mean PD and default rate;
    - ``m5_calibration_deciles_test``: mean predicted PD vs observed rate per decile of PD;
    - ``m5_mean_pd_vs_observed_test``: portfolio mean PD vs observed default rate;
    - ``m5_psi_score``: PSI of each model's PD from train to validation and test;
    - ``m5_bootstrap_gini_test``: 95% bootstrap CI of Gini (and AUC) of every model;
    - ``m5_success_criterion``: paired bootstrap of the Gini gap vs the benchmark.
    """
    test = preds[preds[SPLIT_COL] == "test"]
    y = test[config.TARGET].to_numpy()
    pd_cols = [c for c in test.columns if c.startswith("pd_")]
    label = {c: MODEL_LABELS.get(c[3:], c[3:]) for c in pd_cols}

    deciles = pd.concat(
        [calibration_table(y, test[c].to_numpy(), n_bins).assign(model=label[c]) for c in pd_cols],
        ignore_index=True,
    )
    m_test = metrics["metrics"]["test"]
    mean_pd = pd.DataFrame([
        {"model": MODEL_LABELS.get(m, m), "mean_pd": v["mean_pd"],
         "observed_rate": v["default_rate"], "difference": v["mean_pd"] - v["default_rate"]}
        for m, v in m_test.items()
    ])
    psi_rows = []
    for m in m_test:
        row = {"model": MODEL_LABELS.get(m, m)}
        for split in ("validation", "test"):
            value = metrics["psi_score"].get(split, {}).get(m, float("nan"))
            row[f"psi_train_{split}"] = value
            row[f"label_{split}"] = psi_label(value)
        psi_rows.append(row)
    final = metrics["final"]
    boot = pd.DataFrame([
        {"model": MODEL_LABELS.get(m, m), "gini": r["point"], "gini_low": r["low"],
         "gini_high": r["high"], "auc": (r["point"] + 1) / 2, "auc_low": r["auc_low"],
         "auc_high": r["auc_high"], "n_boot": r["n_boot"]}
        for m, r in final["bootstrap_gini"].items()
    ])
    criterion = pd.DataFrame([
        {"comparison": f"{MODEL_LABELS.get(m, m)} - Benchmark (sub_grade)",
         "main_model": r["is_main_model"], "gini_difference": r["point"], "ci_low": r["low"],
         "ci_high": r["high"], "n_boot": r["n_boot"], "criterion_met": r["success"]}
        for m, r in final["gini_vs_benchmark"].items()
    ])
    tables = {
        "m5_metrics_all_splits": metrics_table(metrics["metrics"]),
        "m5_calibration_deciles_test": deciles,
        "m5_mean_pd_vs_observed_test": mean_pd,
        "m5_psi_score": pd.DataFrame(psi_rows),
        "m5_bootstrap_gini_test": boot,
        "m5_success_criterion": criterion,
    }
    titles = {
        "m5_metrics_all_splits": "Metrics on train, validation and test (test used once)",
        "m5_calibration_deciles_test": "Calibration by decile of predicted PD (test)",
        "m5_mean_pd_vs_observed_test": "Mean predicted PD vs observed default rate (test)",
        "m5_psi_score": "PSI of each model's PD from train (thresholds 0.10 / 0.25)",
        "m5_bootstrap_gini_test": "Bootstrap 95% CI of Gini and AUC (test, percentile)",
        "m5_success_criterion": "Pre-registered success criterion: paired bootstrap of the "
                                "Gini gap vs sub_grade (test)",
    }
    for name, table in tables.items():
        write_markdown_table(table, tables_dir / f"{name}.md", titles[name])
    return tables


def main() -> None:
    """Build figures and tables from ``evaluate`` outputs."""
    preds = pd.read_parquet(MODELS_DIR / "predictions.parquet")
    metrics = json.loads((MODELS_DIR / "metrics.json").read_text(encoding="utf-8"))
    table = metrics_table(metrics["metrics"])
    write_table(table, config.REPORTS_DIR / "metrics")

    sample = "test" if "test" in set(preds[SPLIT_COL]) else "validation"
    if sample == "validation":
        write_markdown_table(table, TABLES_DIR / "m4_metrics_train_validation.md",
                             "Metrics on train and validation (test not used)")
        if {"scorecard_raw", "gbm_raw"} <= set(metrics["metrics"]["validation"]):
            main_model, choice = choose_main_model(metrics["metrics"]["validation"])
            write_markdown_table(choice, TABLES_DIR / "m4_main_model.md",
                                 f"Main model by the pre-registered rule: {main_model}")
    if sample == "test":
        final_tables(metrics, preds)
    df = preds[preds[SPLIT_COL] == sample]
    y = df[config.TARGET].to_numpy()
    curves = {
        c.removeprefix("pd_"): (y, df[c].to_numpy())
        for c in df.columns
        if c.startswith("pd_") and not c.endswith("_raw")
    }
    plot_roc(curves, config.FIGURES_DIR / f"roc_{sample}.png", sample)
    for name in ("scorecard", "gbm"):
        if {f"pd_{name}_raw", f"pd_{name}"} <= set(df.columns):
            plot_calibration(y, df[f"pd_{name}_raw"].to_numpy(), df[f"pd_{name}"].to_numpy(),
                             config.FIGURES_DIR / f"calibration_{name}_{sample}.png", sample,
                             model=MODEL_LABELS.get(name, name).split(" (")[0])
    if "grade" in df.columns:
        by_grade = []
        for c in [c for c in df.columns if c.startswith("pd_")]:
            t = pd_by_group(y, df[c].to_numpy(), df["grade"].to_numpy())
            by_grade.append(t.assign(model=MODEL_LABELS.get(c[3:], c[3:])))
        write_markdown_table(pd.concat(by_grade, ignore_index=True),
                             TABLES_DIR / f"pd_by_grade_{sample}.md",
                             f"Mean predicted PD vs observed default rate by grade ({sample})")

    preds["issue_year"] = pd.to_datetime(preds[config.DATE_COL]).dt.year
    plot_default_rate(preds, "issue_year", config.FIGURES_DIR / "default_rate_by_vintage.png")
    if "grade" in preds.columns:
        plot_default_rate(preds, "grade", config.FIGURES_DIR / "default_rate_by_grade.png")


if __name__ == "__main__":
    main()
