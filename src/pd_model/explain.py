"""SHAP explanations for the LightGBM model.

SHAP values are LightGBM's exact TreeSHAP contributions (``pred_contrib``) of
the raw, uncalibrated model, in log-odds units: they add up to the raw logit.
The isotonic calibrator is monotone, so it changes the PD level, not the
ranking; the PD shown for each loan is the calibrated one.

Outputs (``--final``, after the single test evaluation of milestone 5):
- beeswarm of the 15 features with the largest mean |SHAP| on a sample of
  20,000 test loans (seed 42);
- three individual loans chosen by a fixed rule (``pick_cases``): a default
  with high PD (hit), a default with low PD (missed default) and a
  non-default with high PD (false alarm).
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
from pd_model.report import TABLES_DIR, write_markdown_table  # noqa: E402

SHAP_SAMPLE: int = 20_000
SHAP_TOP: int = 15
# A loan has "high" PD at or above this quantile of the sample, "low" at or below 1 - it.
CASE_QUANTILE: float = 0.9
CASES: dict[str, str] = {
    "hit": "Default with high PD (correct)",
    "missed": "Default with low PD (missed)",
    "false_alarm": "Non-default with high PD (false alarm)",
}


def shap_values(model: GBMModel, X: pd.DataFrame) -> tuple[np.ndarray, float, pd.DataFrame]:
    """SHAP values (n x features, log-odds), base value and the prepared matrix."""
    prepared = model.prepare(X)
    contrib = model.model.booster_.predict(prepared, pred_contrib=True)
    contrib = np.asarray(contrib, dtype=float)
    return contrib[:, :-1], float(contrib[0, -1]), prepared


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


def _median_position(pd_values: np.ndarray, mask: np.ndarray) -> int:
    """Position of the loan with the median PD among those in ``mask``."""
    candidates = np.flatnonzero(mask)
    if len(candidates) == 0:
        raise ValueError("No loan satisfies the case definition")
    order = candidates[np.argsort(pd_values[candidates], kind="stable")]
    return int(order[(len(order) - 1) // 2])


def pick_cases(
    y: np.ndarray, pd_values: np.ndarray, quantile: float = CASE_QUANTILE
) -> dict[str, int]:
    """Choose the three illustrative loans with a fixed, outcome-independent rule.

    High PD means PD >= the ``quantile`` of the sample, low PD means PD <= the
    ``1 - quantile`` quantile. Within each group the loan with the median PD is
    taken, so the cases are typical of the group rather than its extremes.
    """
    y, p = np.asarray(y), np.asarray(pd_values, dtype=float)
    high, low = p >= np.quantile(p, quantile), p <= np.quantile(p, 1 - quantile)
    return {
        "hit": _median_position(p, (y == 1) & high),
        "missed": _median_position(p, (y == 1) & low),
        "false_alarm": _median_position(p, (y == 0) & high),
    }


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
    ax.barh(data.index, data.to_numpy(), color="#2b6cb0")
    ax.set_xlabel("mean |SHAP| (log-odds)")
    ax.set_title(f"{importance.index[0]} is the main driver of predicted PD")
    _style_axes(ax)
    return _save(fig, path)


def _numeric_for_colour(prepared: pd.DataFrame) -> pd.DataFrame:
    """Feature values usable as beeswarm colours (categories become their codes)."""
    out = prepared.copy()
    for c in out.columns:
        if isinstance(out[c].dtype, pd.CategoricalDtype):
            out[c] = out[c].cat.codes.replace(-1, np.nan).astype(float)
    return out.astype(float)


def plot_beeswarm(
    values: np.ndarray, base: float, prepared: pd.DataFrame, path: Path, top: int = SHAP_TOP
) -> Path:
    """SHAP beeswarm of the ``top`` features by mean |SHAP|."""
    data = _numeric_for_colour(prepared)
    explanation = shap.Explanation(values=values, base_values=np.full(len(values), base),
                                   data=data.to_numpy(), feature_names=list(data.columns))
    importance = global_importance(values, list(data.columns))
    shap.plots.beeswarm(explanation, max_display=top + 1, show=False, plot_size=(8, 7))
    fig = plt.gcf()
    ax = fig.axes[0]
    ax.set_xlabel("SHAP value (log-odds of default; > 0 = more risk)")
    ax.set_title(
        f"{importance.index[0]} and {importance.index[1]} drive the predicted PD most\n"
        f"(top {top} of {values.shape[1]} features; {len(values):,} test loans; categories "
        "coloured by code)", fontsize=10)
    return _save(fig, path)


def _format_value(v: object) -> str:
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "missing"
    if isinstance(v, (float, np.floating)):
        return f"{v:.0f}" if float(v).is_integer() or abs(v) >= 100 else f"{v:.3g}"
    return str(v)


def plot_example(example: pd.DataFrame, path: Path, top: int = 10, title: str = "") -> Path:
    """Bar chart of the largest SHAP contributions for one loan."""
    data = example.head(top)[::-1]
    colors = np.where(data["shap"] > 0, "#c0392b", "#2b6cb0")
    labels = [f"{f} = {_format_value(v)}"
              for f, v in zip(data["feature"], data["value"], strict=True)]
    fig, ax = plt.subplots(figsize=(7.5, 0.38 * len(data) + 1.6))
    ax.barh(labels, data["shap"], color=colors, height=0.7)
    ax.axvline(0, color="black", linewidth=0.8)
    rest = example["shap"].iloc[top:].sum()
    base = example.attrs.get("base_value", float("nan"))
    ax.set_xlabel("SHAP contribution (log-odds; red = more risk, blue = less)" + chr(10)
                  + f"base value {base:+.2f}; other {len(example) - top} features {rest:+.2f}")
    head = f"{title}: " if title else ""
    ax.set_title(f"{head}PD {example.attrs.get('pd', float('nan')):.1%}", fontsize=10)
    _style_axes(ax)
    return _save(fig, path)


def _save(fig: plt.Figure, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=config.FIGURE_DPI)
    plt.close(fig)
    return path


def case_table(examples: dict[str, pd.DataFrame], y: dict[str, int], top: int = 8) -> pd.DataFrame:
    """Long table of the ``top`` contributions of each illustrative loan."""
    rows = []
    for name, ex in examples.items():
        for rank, r in enumerate(ex.head(top).itertuples(), start=1):
            rows.append({"case": name, "default": y[name], "pd": ex.attrs["pd"], "rank": rank,
                         "feature": r.feature, "value": _format_value(r.value), "shap": r.shap})
    return pd.DataFrame(rows)


def main(argv: list[str] | None = None) -> None:
    """SHAP on validation loans, or on test loans with ``--final`` (after milestone 5)."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--final", action="store_true", help="Explain test-set loans.")
    parser.add_argument("--sample", type=int, default=SHAP_SAMPLE)
    args = parser.parse_args(argv)
    if args.final and not config.FINAL_MARKER.exists():
        raise RuntimeError("Explaining test loans requires the single test evaluation first")
    split = "test" if args.final else "validation"
    df = load_splits(include_test=args.final)[split]
    df = df.sample(min(args.sample, len(df)), random_state=config.SEED).reset_index(drop=True)
    model: GBMModel = joblib.load(MODELS_DIR / "gbm.joblib")
    prefix = "m6_" if args.final else ""

    values, base, prepared = shap_values(model, df)
    importance = global_importance(values, list(prepared.columns))
    plot_beeswarm(values, base, prepared, config.FIGURES_DIR / f"{prefix}shap_beeswarm_{split}.png")
    share = (importance / importance.sum()).rename("share")
    write_markdown_table(
        pd.concat([importance.rename("mean_abs_shap"), share], axis=1).head(SHAP_TOP)
        .rename_axis("feature").reset_index(),
        TABLES_DIR / f"{prefix}shap_importance_{split}.md",
        f"Mean |SHAP| (log-odds) on {len(df):,} {split} loans, top {SHAP_TOP}")

    y = df[config.TARGET].to_numpy()
    cases = pick_cases(y, model.predict_proba(df))
    examples = dict(zip(cases, explain_examples(model, df, list(cases.values())), strict=True))
    for name, example in examples.items():
        plot_example(example, config.FIGURES_DIR / f"{prefix}shap_case_{name}_{split}.png",
                     title=CASES[name])
    write_markdown_table(
        case_table(examples, {n: int(y[i]) for n, i in cases.items()}),
        TABLES_DIR / f"{prefix}shap_cases_{split}.md",
        f"Top SHAP contributions of the three illustrative {split} loans "
        f"(high/low PD = top/bottom {1 - CASE_QUANTILE:.0%} of the sample; median loan of "
        "each group)")
    print(importance.head(SHAP_TOP).to_string())
    for name, example in examples.items():
        print(f"\n{name}: PD {example.attrs['pd']:.3f}")
        print(example.head(8).to_string())


if __name__ == "__main__":
    from pd_model.explain import main as _main

    _main()
