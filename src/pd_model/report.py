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
from matplotlib.ticker import PercentFormatter  # noqa: E402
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

# One fixed colour per model, whatever the chart or the subset of models shown.
MODEL_COLORS: dict[str, str] = {
    "benchmark": "#7f7f7f",
    "scorecard": "#d97a1e",
    "scorecard_raw": "#d97a1e",
    "gbm": "#2b6cb0",
    "gbm_raw": "#2b6cb0",
}
# Prefix of the figures that use the test set (milestone 5 onwards).
TEST_FIGURE_PREFIX: str = "m5_"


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
        ax.plot(fpr, tpr, color=MODEL_COLORS.get(name), linewidth=2,
                label=f"{MODEL_LABELS.get(name, name)}  Gini {ginis[name]:.3f}")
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
    after = calibration_table(y, p_after, n_bins)
    under = int((after["observed_rate"] > after["mean_pd"]).sum())
    verdict = "improves" if b_after < b_before else "does not improve"
    prefix = f"{model}: " if model else ""
    in_sample = "\n(in-sample: the calibrator is fitted on this sample)"
    note = in_sample if sample == "validation" else ""
    ax.set_title(f"{prefix}{under}/{n_bins} deciles under-predicted on {sample} after "
                 f"calibration\nmean PD {np.mean(p_before):.1%} -> {np.mean(p_after):.1%} vs "
                 f"{np.mean(y):.1%} observed; Brier {verdict} "
                 f"({b_before:.4f} -> {b_after:.4f}){note}", fontsize=9)
    ax.set_xlabel("Mean predicted PD (decile)")
    ax.set_ylabel("Observed default rate")
    ax.legend(loc="upper left", fontsize=8)
    _style(ax)
    return save_figure(fig, path)


def default_rate_by(df: pd.DataFrame, by: str, target: str = config.TARGET) -> pd.DataFrame:
    """Number of loans and observed default rate per value of ``by``."""
    table = df.groupby(by, observed=True)[target].agg(n="size", default_rate="mean")
    return table.reset_index()


def _level(v: object) -> str:
    """Group label for titles: 2010.0 -> '2010'."""
    if isinstance(v, (int, float, np.integer, np.floating)) and float(v).is_integer():
        return str(int(v))
    return str(v)


def plot_default_rate(
    df: pd.DataFrame, by: str, path: Path, target: str = config.TARGET, sample: str = ""
) -> Path:
    """Bar chart of the observed default rate per value of ``by`` (e.g. issue year, grade)."""
    table = default_rate_by(df, by, target)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(table[by].astype(str), table["default_rate"], color="#3b6ea5")
    ax.yaxis.set_major_formatter(PercentFormatter(xmax=1.0, decimals=None))
    lo = table.loc[table["default_rate"].idxmin()]
    hi = table.loc[table["default_rate"].idxmax()]
    where = f" on {sample}" if sample else ""
    ax.set_title(
        f"Default rate{where} ranges from {lo['default_rate']:.1%} ({_level(lo[by])}) "
        f"to {hi['default_rate']:.1%} ({_level(hi[by])})"
    )
    ax.set_xlabel(by)
    ax.set_ylabel("Observed default rate")
    _style(ax)
    return save_figure(fig, path)


def vintage_table(preds: pd.DataFrame, model: str = config.MAIN_MODEL) -> pd.DataFrame:
    """Observed default rate and mean predicted PD of ``model`` per issue year."""
    year = pd.to_datetime(preds[config.DATE_COL]).dt.year.rename("issue_year")
    grouped = preds.groupby([year, preds[SPLIT_COL]], observed=True)
    table = grouped.agg(n=(config.TARGET, "size"), observed_rate=(config.TARGET, "mean"),
                        mean_pd=(f"pd_{model}", "mean"))
    return table.reset_index()


def plot_vintage_pd(table: pd.DataFrame, path: Path, model: str = config.MAIN_MODEL) -> Path:
    """Observed default rate vs mean predicted PD by vintage, with the set of each year."""
    fig, ax = plt.subplots(figsize=(8, 4.5))
    years = table["issue_year"].astype(int).to_numpy()
    ax.plot(years, table["observed_rate"], color="#1a1a1a", marker="o", linewidth=2,
            label="Observed default rate")
    ax.plot(years, table["mean_pd"], color=MODEL_COLORS.get(model), marker="o", linewidth=2,
            linestyle="--", label=f"Mean predicted PD, {MODEL_LABELS.get(model, model)}")
    for split, shade in (("validation", 0.06), ("test", 0.12)):
        yrs = table.loc[table[SPLIT_COL] == split, "issue_year"].astype(int)
        if len(yrs):
            ax.axvspan(yrs.min() - 0.5, yrs.max() + 0.5, color="grey", alpha=shade, linewidth=0)
            ax.text(yrs.mean(), 0.005, split, ha="center", fontsize=8, color="#444444")
    ax.yaxis.set_major_formatter(PercentFormatter(xmax=1.0, decimals=None))
    ax.set_ylim(0, max(table["observed_rate"].max(), table["mean_pd"].max()) * 1.15)
    ax.set_xticks(years)
    last = table.iloc[-1]
    gap = last["mean_pd"] - last["observed_rate"]
    ax.set_title(f"The model under-predicts the {int(last['issue_year'])} vintage by "
                 f"{abs(gap) * 100:.1f} points ({last['mean_pd']:.1%} vs "
                 f"{last['observed_rate']:.1%} observed)\n"
                 "Train years are in-sample; the validation year is matched by the calibration",
                 fontsize=10)
    ax.set_xlabel("Issue year")
    ax.set_ylabel("Default rate")
    ax.legend(loc="upper left", fontsize=8, frameon=False)
    _style(ax)
    return save_figure(fig, path)


def plot_gini_intervals(boot: pd.DataFrame, criterion: pd.DataFrame, path: Path) -> Path:
    """Test Gini with 95% bootstrap CI per model, and the paired gap vs the benchmark."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 3.6),
                                   gridspec_kw={"width_ratios": [1.2, 1]})
    names = {v: k for k, v in MODEL_LABELS.items()}
    rows = boot[~boot["model"].str.contains("raw")].sort_values("gini")
    for i, r in enumerate(rows.itertuples()):
        color = MODEL_COLORS.get(names.get(r.model, ""), "#333333")
        ax1.plot([r.gini_low, r.gini_high], [i, i], color=color, linewidth=2)
        ax1.plot(r.gini, i, "o", color=color, markersize=8)
        ax1.text(r.gini_high + 0.002, i, f"{r.gini:.3f}", va="center", fontsize=8)
    ax1.set_yticks(range(len(rows)), rows["model"])
    ax1.set_xlabel("Gini on test (95% bootstrap CI)")
    ax1.set_xlim(rows["gini_low"].min() - 0.01, rows["gini_high"].max() + 0.015)
    ax1.set_title("Gini by model", fontsize=10)
    crit = criterion.sort_values("main_model")
    for i, r in enumerate(crit.itertuples()):
        color = MODEL_COLORS["gbm"] if r.main_model else MODEL_COLORS["scorecard"]
        ax2.plot([r.ci_low, r.ci_high], [i, i], color=color, linewidth=2)
        ax2.plot(r.gini_difference, i, "o", color=color, markersize=8)
        ax2.text(r.gini_difference, i + 0.15, f"{r.gini_difference:+.3f}", ha="center",
                 fontsize=8)
    ax2.axvline(0, color="#1a1a1a", linewidth=1)
    ax2.set_yticks(range(len(crit)),
                   [c.split(" - ")[0].replace(" (calibrated)", "") for c in crit["comparison"]])
    ax2.set_ylim(-0.6, len(crit) - 0.4)
    ax2.set_xlabel("Gini gap vs sub_grade (paired, 95% CI)")
    ax2.set_title("Gap vs benchmark", fontsize=10)
    main = criterion[criterion["main_model"]].iloc[0]
    verdict = "met" if main["criterion_met"] else "not met"
    fig.suptitle(f"Success criterion {verdict}: LightGBM beats sub_grade by "
                 f"{main['gini_difference']:+.3f} Gini (CI {main['ci_low']:+.3f} to "
                 f"{main['ci_high']:+.3f})", fontsize=10)
    for ax in (ax1, ax2):
        _style(ax)
        ax.grid(axis="y", visible=False)
    return save_figure(fig, path)


def gini_by_group(df: pd.DataFrame, models: list[str], by: str = "grade",
                  min_defaults: int = 30) -> pd.DataFrame:
    """Gini of each model's PD within each group (e.g. within grade).

    Groups with fewer than ``min_defaults`` defaults or non-defaults are left out.
    Within a grade the benchmark can only rank by sub_grade, so this measures how
    much each model separates borrowers that the lender put in the same class.
    """
    rows = []
    for level, g in df.groupby(by, observed=True):
        y = g[config.TARGET].to_numpy()
        if min(y.sum(), len(y) - y.sum()) < min_defaults:
            continue
        row = {by: level, "n": len(g), "default_rate": y.mean()}
        row.update({m: gini(y, g[f"pd_{m}"].to_numpy()) for m in models})
        rows.append(row)
    return pd.DataFrame(rows)


def rejection_table(df: pd.DataFrame, models: list[str],
                    shares: tuple[float, ...] = (0.05, 0.10, 0.20)) -> pd.DataFrame:
    """Defaults avoided if the riskiest ``share`` of loans by each model were declined.

    For each share and model: the default rate among the declined loans, the share
    of all defaults they contain, and the default rate of the accepted portfolio.
    Ties at the cut-off are broken by row order (stable sort), so exactly
    ``round(share * n)`` loans are declined.
    """
    y = df[config.TARGET].to_numpy()
    n, total = len(y), y.sum()
    rows = []
    for share in shares:
        k = int(round(share * n))
        for m in models:
            order = np.argsort(-df[f"pd_{m}"].to_numpy(), kind="stable")
            declined = y[order[:k]]
            rows.append({
                "declined_share": share, "model": MODEL_LABELS.get(m, m), "declined": k,
                "defaults_declined": int(declined.sum()),
                "default_rate_declined": declined.mean(),
                "share_of_all_defaults": declined.sum() / total,
                "default_rate_accepted": (total - declined.sum()) / (n - k),
            })
    return pd.DataFrame(rows)


def metrics_table(metrics: dict[str, dict[str, dict[str, float]]]) -> pd.DataFrame:
    """Flatten ``{split: {model: {metric: value}}}`` into one row per (model, split)."""
    rows = [
        {"model": MODEL_LABELS.get(model, model), "split": split, **values}
        for split, by_model in metrics.items()
        for model, values in by_model.items()
    ]
    table = pd.DataFrame(rows).sort_values(["model", "split"]).reset_index(drop=True)
    if "n" in table.columns:
        table["n"] = table["n"].astype(int)
    return table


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


def write_table(df: pd.DataFrame, stem: Path, title: str | None = None) -> tuple[Path, Path]:
    """Write ``df`` as ``<stem>.csv`` and ``<stem>.md`` (with a ``# title`` if given)."""
    stem.parent.mkdir(parents=True, exist_ok=True)
    csv_path, md_path = stem.with_suffix(".csv"), stem.with_suffix(".md")
    df.to_csv(csv_path, index=False)
    heading = f"# {title}\n\n" if title else ""
    md_path.write_text(heading + to_markdown(df), encoding="utf-8")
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
    write_table(table, config.REPORTS_DIR / "metrics",
                "Metrics of every model on every split "
                "(test 2015 evaluated once, after the freeze)")

    sample = "test" if "test" in set(preds[SPLIT_COL]) else "validation"
    if sample == "validation":
        write_markdown_table(table, TABLES_DIR / "m4_metrics_train_validation.md",
                             "Metrics on train and validation (test not used)")
        if {"scorecard_raw", "gbm_raw"} <= set(metrics["metrics"]["validation"]):
            main_model, choice = choose_main_model(metrics["metrics"]["validation"])
            write_markdown_table(choice, TABLES_DIR / "m4_main_model.md",
                                 f"Main model by the pre-registered rule: {main_model}")
    prefix = TEST_FIGURE_PREFIX if sample == "test" else ""
    if sample == "test":
        tables = final_tables(metrics, preds)
        plot_gini_intervals(tables["m5_bootstrap_gini_test"], tables["m5_success_criterion"],
                            config.FIGURES_DIR / f"{prefix}gini_bootstrap_test.png")
        plot_vintage_pd(vintage_table(preds),
                        config.FIGURES_DIR / f"{prefix}default_rate_by_vintage.png")
        test = preds[preds[SPLIT_COL] == "test"]
        models = ["benchmark", "scorecard", "gbm"]
        write_markdown_table(gini_by_group(test, models), TABLES_DIR / "m6_gini_by_grade_test.md",
                             "Gini within grade (test): ranking among loans of the same grade")
        write_markdown_table(rejection_table(test, models),
                             TABLES_DIR / "m6_rejection_test.md",
                             "Declining the riskiest loans by each score (test, illustrative)")
    df = preds[preds[SPLIT_COL] == sample]
    y = df[config.TARGET].to_numpy()
    curves = {
        c.removeprefix("pd_"): (y, df[c].to_numpy())
        for c in df.columns
        if c.startswith("pd_") and not c.endswith("_raw")
    }
    plot_roc(curves, config.FIGURES_DIR / f"{prefix}roc_{sample}.png", sample)
    for name in ("scorecard", "gbm"):
        if {f"pd_{name}_raw", f"pd_{name}"} <= set(df.columns):
            plot_calibration(y, df[f"pd_{name}_raw"].to_numpy(), df[f"pd_{name}"].to_numpy(),
                             config.FIGURES_DIR / f"{prefix}calibration_{name}_{sample}.png",
                             sample,
                             model=MODEL_LABELS.get(name, name).split(" (")[0])
    if "grade" in df.columns:
        by_grade = []
        for c in [c for c in df.columns if c.startswith("pd_")]:
            t = pd_by_group(y, df[c].to_numpy(), df["grade"].to_numpy())
            by_grade.append(t.assign(model=MODEL_LABELS.get(c[3:], c[3:])))
        write_markdown_table(pd.concat(by_grade, ignore_index=True),
                             TABLES_DIR / f"pd_by_grade_{sample}.md",
                             f"Mean predicted PD vs observed default rate by grade ({sample})")

    # Descriptive charts that use the target: train only, as in the EDA (milestone 3).
    train = preds[preds[SPLIT_COL] == "train"].copy()
    train["issue_year"] = pd.to_datetime(train[config.DATE_COL]).dt.year
    plot_default_rate(train, "issue_year", config.FIGURES_DIR / "default_rate_by_vintage.png",
                      sample="train")
    if "grade" in train.columns:
        plot_default_rate(train, "grade", config.FIGURES_DIR / "default_rate_by_grade.png",
                          sample="train")


if __name__ == "__main__":
    main()
