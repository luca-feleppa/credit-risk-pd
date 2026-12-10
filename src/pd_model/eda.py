"""Exploratory data analysis on the perimeter dataset (milestone 3).

Two families of analyses, with a hard rule between them:

* **Target-based** (default rates, WoE, preliminary IV): train only
  (vintages 2007-2013). Every such function calls ``require_train`` and
  raises if it receives rows from validation or test.
* **Target-free** (missing values, first availability of each column,
  distributions, PSI): train, validation and test. ``main`` passes these
  functions a frame from which the target has been dropped.

``python -m pd_model.eda`` writes the figures in ``reports/figures`` and the
full tables in ``reports/tables``. ``reports/eda_summary.md`` is written by
hand from these outputs.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.ticker import PercentFormatter  # noqa: E402

from pd_model import config  # noqa: E402
from pd_model.config import DATE_COL, SPLIT_COL, SPLIT_YEARS, TARGET  # noqa: E402
from pd_model.evaluate import psi, psi_label  # noqa: E402
from pd_model.features import (  # noqa: E402
    MISSING_FLAG_PREFIXES,
    add_derived_features,
    drop_leakage,
)
from pd_model.split import assign_split  # noqa: E402

TABLES_DIR: Path = config.REPORTS_DIR / "tables"

# Missing values that mean "event never happened / no such account" rather
# than "information not available".
STRUCTURAL_MISSING_PREFIXES: tuple[str, ...] = MISSING_FLAG_PREFIXES
STRUCTURAL_MISSING_COLUMNS: tuple[str, ...] = (
    "bc_util",  # no bankcard account
    "bc_open_to_buy",
    "percent_bc_gt_75",
    "il_util",  # no installment account
    "all_util",
)
# Fields of the second applicant: empty by construction for individual loans.
JOINT_PREFIXES: tuple[str, ...] = ("sec_app_",)
JOINT_SUFFIXES: tuple[str, ...] = ("_joint",)

# A column is "introduced later" if its first non-missing value appears this
# many months (or more) after the first month of the perimeter.
INTRODUCED_LAG_MONTHS: int = 12
# A column is "available" from the first issue month in which its missing
# share falls below max(AVAILABLE_MAX_MISSING, steady level + AVAILABLE_MARGIN),
# the steady level being the missing share over the last 12 months of data
# (the first month with values can be partial; structural columns stay
# largely missing even once collected).
AVAILABLE_MAX_MISSING: float = 0.5
AVAILABLE_MARGIN: float = 0.1

# Raw columns replaced by derived features or unusable as such.
EDA_DROP_COLUMNS: tuple[str, ...] = (
    "earliest_cr_line",
    "sec_app_earliest_cr_line",
    "fico_range_low",
    "fico_range_high",
)
NON_FEATURE_COLUMNS: tuple[str, ...] = (TARGET, DATE_COL, SPLIT_COL, "issue_year")

MAIN_NUMERIC: tuple[str, ...] = (
    "fico_mid",
    "dti",
    "annual_inc",
    "loan_amnt",
    "revol_util",
    "credit_history_months",
)
MAIN_CATEGORICAL: tuple[str, ...] = ("emp_length_years", "home_ownership", "purpose")

# Palette (categorical slots in fixed order) and text inks.
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, INK_2, GRID = "#191919", "#666666", "#e3e3e3"


# --------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------
def prepare_eda_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Drop leakage, add derived features and the split; drop raw date strings.

    No imputation and no missing flags: missingness is what the EDA studies.
    """
    out = add_derived_features(drop_leakage(df))
    if SPLIT_COL not in out.columns:
        out[SPLIT_COL] = assign_split(out[DATE_COL])
    return out.drop(columns=[c for c in EDA_DROP_COLUMNS if c in out.columns])


def load_eda_frame(path: Path = config.PERIMETER_PARQUET) -> pd.DataFrame:
    """Read the perimeter parquet and prepare it for the EDA."""
    return prepare_eda_frame(pd.read_parquet(path))


def require_train(df: pd.DataFrame) -> None:
    """Raise unless every row of ``df`` belongs to the train vintages.

    Guard for every analysis that uses the target.
    """
    years = pd.to_datetime(df[DATE_COL]).dt.year
    lo, hi = SPLIT_YEARS["train"]
    outside = int((~years.between(lo, hi)).sum())
    if SPLIT_COL in df.columns:
        outside = max(outside, int((df[SPLIT_COL] != "train").sum()))
    if outside:
        raise ValueError(
            f"Target-based analysis allowed on train only ({lo}-{hi}): "
            f"{outside} rows from other sets"
        )
    if TARGET not in df.columns:
        raise ValueError(f"Target column '{TARGET}' missing")


def candidate_features(df: pd.DataFrame, include_lender: bool = False) -> list[str]:
    """Columns that could enter a model: no target/date/split, no constants.

    The lender's own outputs (grade, sub_grade, int_rate) are included only
    on request, as a reference.
    """
    excluded = set(NON_FEATURE_COLUMNS)
    if not include_lender:
        excluded |= set(config.LENDER_COLUMNS)
    return [
        c
        for c in df.columns
        if c not in excluded
        and not pd.api.types.is_datetime64_any_dtype(df[c])
        and df[c].nunique(dropna=True) > 1
    ]


def constant_columns(df: pd.DataFrame) -> list[str]:
    """Columns with at most one distinct non-missing value (target-free)."""
    return [
        c
        for c in df.columns
        if c not in NON_FEATURE_COLUMNS and df[c].nunique(dropna=True) <= 1
    ]


# --------------------------------------------------------------------------
# Target-based analyses (train only)
# --------------------------------------------------------------------------
def default_rate_by(df: pd.DataFrame, by: str) -> pd.DataFrame:
    """Loans, defaults and default rate per value of ``by`` (train only)."""
    require_train(df)
    table = df.groupby(by, observed=True, dropna=False)[TARGET].agg(
        n="size", defaults="sum", default_rate="mean"
    )
    table["share"] = table["n"] / table["n"].sum()
    return table.reset_index()


def _format_edge(v: float, digits: int = 3) -> str:
    """Compact edge label with ``digits`` significant digits (thousands as ``k``)."""
    if not np.isfinite(v):
        return "inf" if v > 0 else "-inf"
    if abs(v) >= 1000:
        return f"{v / 1000:.{digits}g}k"
    return f"{v:.{digits}g}"


def _band_labels(edges: np.ndarray) -> list[str]:
    """Unique ``[a, b)`` labels, adding precision until no two labels coincide."""
    for digits in range(3, 10):
        labels = [
            f"[{_format_edge(a, digits)}, {_format_edge(b, digits)})"
            for a, b in zip(edges[:-1], edges[1:], strict=True)
        ]
        if len(set(labels)) == len(labels):
            return labels
    return [f"[{a!r}, {b!r})" for a, b in zip(edges[:-1], edges[1:], strict=True)]


def make_bands(
    s: pd.Series, n_bins: int = 10, min_share: float = 0.005, max_levels: int = 12
) -> pd.Series:
    """Band a variable for default-rate tables and IV.

    Numeric with more than ``max_levels`` values: quantile bands (ties merged),
    plus a band of its own for every value holding at least ``1 / n_bins`` of
    the rows (so zero-inflated counts such as ``pub_rec`` keep ``{0}``, ``{1}``,
    ...); numeric with few values or non-numeric: one band per level, levels rarer
    than ``min_share`` folded into ``"Other"``. Missing values get the band
    ``"Missing"``. Returns an ordered categorical.
    """
    is_num = pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s)
    if is_num and s.nunique(dropna=True) > max_levels:
        x = s.astype("float64")
        edges = np.nanquantile(x, np.linspace(0, 1, n_bins + 1))
        shares = x.value_counts(normalize=True)
        values = np.sort(x.dropna().unique())
        for v in shares[shares >= 1.0 / n_bins].index:
            above = values[values > v]
            edges = np.r_[edges, v, above[0] if above.size else v]
        edges = np.unique(edges)
        edges[0], edges[-1] = -np.inf, np.inf
        labels = _band_labels(edges)
        bands = pd.cut(x, edges, labels=labels, right=False).astype("object")
        order = labels
    else:
        values = s.astype("object").where(s.notna())
        shares = values.value_counts(normalize=True)
        rare = set(shares[shares < min_share].index)
        bands = values.where(~values.isin(rare), "Other")
        keys = [k for k in shares.index if k not in rare]
        order = [str(_fmt_level(k)) for k in sorted(keys, key=_sort_key)]
        bands = bands.map(lambda v: v if v == "Other" or pd.isna(v) else str(_fmt_level(v)))
        if rare:
            order.append("Other")
    bands = bands.where(s.notna(), "Missing")
    if bands.eq("Missing").any():
        order = [*order, "Missing"]
    return pd.Series(pd.Categorical(bands, categories=order, ordered=True), index=s.index,
                     name=s.name)


def _fmt_level(v: object) -> object:
    if isinstance(v, float) and v.is_integer():
        return int(v)
    return v


def _sort_key(v: object) -> tuple[int, object]:
    return (0, v) if isinstance(v, int | float | np.number) else (1, str(v))


def woe_table(df: pd.DataFrame, col: str, n_bins: int = 10, smoothing: float = 0.5) -> pd.DataFrame:
    """Default rate, WoE and IV contribution per band of ``col`` (train only).

    WoE = ln(%goods / %bads) with ``smoothing`` added to every count, so a
    positive WoE means lower risk than average.
    """
    require_train(df)
    bands = make_bands(df[col], n_bins=n_bins)
    g = df.groupby(bands, observed=True)[TARGET].agg(n="size", defaults="sum")
    g["default_rate"] = g["defaults"] / g["n"]
    g["share"] = g["n"] / g["n"].sum()
    goods = g["n"] - g["defaults"] + smoothing
    bads = g["defaults"] + smoothing
    pct_good, pct_bad = goods / goods.sum(), bads / bads.sum()
    g["woe"] = np.log(pct_good / pct_bad)
    g["iv"] = (pct_good - pct_bad) * g["woe"]
    out = g.reset_index().rename(columns={col: "band"})
    out.insert(0, "variable", col)
    return out


def iv_table(df: pd.DataFrame, columns: list[str], n_bins: int = 10) -> pd.DataFrame:
    """Preliminary Information Value of each column on quantile bands (train only)."""
    require_train(df)
    rows = []
    for col in columns:
        t = woe_table(df, col, n_bins=n_bins)
        rows.append({
            "variable": col,
            "iv": float(t["iv"].sum()),
            "n_bands": len(t),
            "missing_share": float(df[col].isna().mean()),
            "lender": col in config.LENDER_COLUMNS,
        })
    out = pd.DataFrame(rows).sort_values("iv", ascending=False, ignore_index=True)
    out["above_threshold"] = out["iv"] > config.IV_MIN
    return out


# --------------------------------------------------------------------------
# Target-free analyses (all sets)
# --------------------------------------------------------------------------
def missing_kind(col: str) -> str:
    """Nature of the missing values of ``col`` by construction of the data."""
    if col.startswith(JOINT_PREFIXES) or col.endswith(JOINT_SUFFIXES):
        return "joint-only"
    if col.startswith(STRUCTURAL_MISSING_PREFIXES) or col in STRUCTURAL_MISSING_COLUMNS:
        return "structural"
    return "true"


def column_availability(df: pd.DataFrame) -> pd.DataFrame:
    """First issue month with a value, and missing shares before/after it.

    For every column with at least one missing value: overall missing share,
    share by split, first month with a non-missing value, first month in which
    the column is filled (``AVAILABLE_MAX_MISSING``, ``AVAILABLE_MARGIN``), whether the
    column was introduced later (``INTRODUCED_LAG_MONTHS``), the missing share
    from the availability month on, and the kind of missingness (structural /
    joint-only / true). Uses no target.
    """
    month = pd.to_datetime(df[DATE_COL]).dt.to_period("M")
    start = month.min()
    rows = []
    for col in df.columns:
        if col in NON_FEATURE_COLUMNS:
            continue
        miss = df[col].isna()
        if not miss.any():
            continue
        first = month[~miss].min() if (~miss).any() else None
        lag = (first - start).n if first is not None else None
        by_month = miss.groupby(month).mean()
        steady = float(by_month.iloc[-12:].mean())
        threshold = max(AVAILABLE_MAX_MISSING, steady + AVAILABLE_MARGIN)
        filled = by_month[(by_month < threshold) & (by_month.index >= first)] if first else []
        available = filled.index.min() if len(filled) else None
        after = miss[month >= available].mean() if available is not None else 1.0
        rows.append({
            "variable": col,
            "kind": missing_kind(col),
            "missing_share": float(miss.mean()),
            **{f"missing_{s}": float(miss[df[SPLIT_COL] == s].mean()) for s in SPLIT_YEARS},
            "first_month": str(first) if first is not None else "never",
            "available_month": str(available) if available is not None else "never",
            "introduced_later": first is None or lag >= INTRODUCED_LAG_MONTHS,
            "missing_after_available": float(after),
        })
    return pd.DataFrame(rows).sort_values(
        ["first_month", "kind", "missing_share"], ascending=[True, True, False], ignore_index=True
    )


def missing_by_year(df: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    """Share of missing values per issue year (rows) and column (columns)."""
    year = pd.to_datetime(df[DATE_COL]).dt.year.rename("issue_year")
    return df[columns].isna().groupby(year).mean()


def introduced_later(availability: pd.DataFrame) -> pd.DataFrame:
    """Columns completely empty in the early vintages, grouped by first month."""
    later = availability[availability["introduced_later"]]
    return (
        later.groupby("first_month")["variable"]
        .agg(n="size", variables=lambda v: ", ".join(sorted(v)))
        .reset_index()
    )


def describe_by_split(df: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    """Missing share and quantiles of numeric columns in each set (no target)."""
    rows = []
    for col in columns:
        if not pd.api.types.is_numeric_dtype(df[col]):
            continue
        for name in SPLIT_YEARS:
            x = df.loc[df[SPLIT_COL] == name, col].astype("float64")
            q = x.quantile([0.01, 0.5, 0.99])
            rows.append({
                "variable": col, "split": name, "missing": float(x.isna().mean()),
                "min": x.min(), "p01": q[0.01], "median": q[0.5], "p99": q[0.99], "max": x.max(),
            })
    return pd.DataFrame(rows)


def psi_table(
    df: pd.DataFrame,
    columns: list[str],
    availability: pd.DataFrame | None = None,
    n_bins: int = 10,
) -> pd.DataFrame:
    """PSI of each column from train to validation and from train to test (no target).

    Numeric columns use train deciles, categorical columns their levels; missing
    values have their own bin (see ``evaluate.psi``). With ``availability``
    (from ``column_availability``), columns introduced later also get
    ``psi_test_since_intro``: the PSI computed with only the train loans issued
    from the column's availability month, which separates a genuine change in the
    distribution from the "not yet collected" block of missing values.
    """
    if TARGET in df.columns:
        df = df.drop(columns=TARGET)
    train = df[df[SPLIT_COL] == "train"]
    test = df[df[SPLIT_COL] == "test"]
    first: dict[str, str] = {}
    if availability is not None:
        later = availability[availability["introduced_later"]]
        first = dict(zip(later["variable"], later["available_month"], strict=True))
    month = pd.to_datetime(train[DATE_COL]).dt.to_period("M").astype(str)
    rows = []
    for col in columns:
        row: dict[str, object] = {"variable": col}
        for name in ("validation", "test"):
            other = df.loc[df[SPLIT_COL] == name, col]
            row[f"psi_{name}"] = psi(train[col], other, n_bins=n_bins) if len(other) else np.nan
        row["label_test"] = psi_label(float(row["psi_test"]))
        since = np.nan
        if col in first and first[col] != "never":
            recent = train.loc[month >= first[col], col]
            if len(recent):
                since = psi(recent, test[col], n_bins=n_bins)
        row["available_month"] = first.get(col, "")
        row["psi_test_since_intro"] = since
        rows.append(row)
    return pd.DataFrame(rows).sort_values("psi_test", ascending=False, ignore_index=True)


def lender_proxies(df: pd.DataFrame, columns: list[str], threshold: float = 0.9) -> pd.DataFrame:
    """Spearman correlation of each numeric column with ``int_rate`` (no target).

    A column almost collinear with the lender's price carries the lender's own
    risk assessment into the model.
    """
    rate = df["int_rate"].astype("float64")
    rows = []
    for col in columns:
        if col in config.LENDER_COLUMNS or not pd.api.types.is_numeric_dtype(df[col]):
            continue
        rho = df[col].astype("float64").corr(rate, method="spearman")
        rows.append({"variable": col, "spearman_int_rate": float(rho)})
    if {"installment", "loan_amnt"} <= set(df.columns):
        rho = implied_rate_ratio(df).corr(rate, method="spearman")
        rows.append({"variable": "installment / loan_amnt", "spearman_int_rate": float(rho)})
    out = pd.DataFrame(rows).sort_values(
        "spearman_int_rate", key=np.abs, ascending=False, ignore_index=True
    )
    out["proxy"] = out["spearman_int_rate"].abs() >= threshold
    return out


def implied_rate_ratio(df: pd.DataFrame) -> pd.Series:
    """``installment / loan_amnt``: with a fixed 36-month term, a function of ``int_rate`` only."""
    return df["installment"] / df["loan_amnt"]


# --------------------------------------------------------------------------
# Figures
# --------------------------------------------------------------------------
def _style(ax: plt.Axes, grid_axis: str = "y") -> None:
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(INK_2)
    ax.tick_params(colors=INK_2, labelsize=8)
    ax.grid(axis=grid_axis, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def _pct(ax: plt.Axes, axis: str = "y") -> None:
    fmt = PercentFormatter(xmax=1.0, decimals=None)
    (ax.yaxis if axis == "y" else ax.xaxis).set_major_formatter(fmt)


def _save(fig: plt.Figure, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=config.FIGURE_DPI, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_default_by_year(train: pd.DataFrame, path: Path) -> Path:
    """Default rate per issue year on train, with loan counts."""
    t = default_rate_by(train.assign(issue_year=train[DATE_COL].dt.year), "issue_year")
    fig, ax = plt.subplots(figsize=(7, 3.8))
    ax.bar(t["issue_year"].astype(str), t["default_rate"], width=0.6, color=BLUE)
    for x, (r, n) in enumerate(zip(t["default_rate"], t["n"], strict=True)):
        ax.text(x, r, f"{r:.1%}\nn={n:,}", ha="center", va="bottom", fontsize=7, color=INK)
    lo, hi = t.loc[t["default_rate"].idxmin()], t.loc[t["default_rate"].idxmax()]
    ax.set_title(
        f"Train default rate swings from {lo['default_rate']:.1%} ({int(lo['issue_year'])}) "
        f"to {hi['default_rate']:.1%} ({int(hi['issue_year'])})",
        fontsize=10, color=INK, loc="left",
    )
    ax.set_ylim(0, t["default_rate"].max() * 1.3)
    ax.set_xlabel("Issue year (train, 36-month loans)", color=INK_2, fontsize=8)
    _pct(ax)
    _style(ax)
    return _save(fig, path)


def plot_default_by_grade(train: pd.DataFrame, path: Path, small_n: int = 100) -> Path:
    """Default rate per grade and per sub_grade on train."""
    g = default_rate_by(train, "grade").sort_values("grade")
    s = default_rate_by(train, "sub_grade").sort_values("sub_grade")
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), gridspec_kw={"width_ratios": [1, 3]})
    axes[0].bar(g["grade"], g["default_rate"], width=0.6, color=BLUE)
    for x, r in enumerate(g["default_rate"]):
        axes[0].text(x, r, f"{r:.0%}", ha="center", va="bottom", fontsize=7, color=INK)
    axes[1].bar(s["sub_grade"], s["default_rate"], width=0.6, color=BLUE)
    axes[1].tick_params(axis="x", rotation=90)
    for x, (r, n) in enumerate(zip(s["default_rate"], s["n"], strict=True)):
        if n < small_n:
            axes[1].text(x, r, f"n={n}", ha="center", va="bottom", fontsize=6, color=INK_2)
    inversions = int((s["default_rate"].diff() < 0).sum())
    axes[0].set_title("Grade", fontsize=9, color=INK_2, loc="left")
    axes[1].set_title(
        f"Sub-grade ({inversions} of {len(s) - 1} adjacent steps not increasing; "
        f"n shown where below {small_n})",
        fontsize=9, color=INK_2, loc="left",
    )
    for ax in axes:
        _pct(ax)
        _style(ax)
    fig.suptitle(
        f"Default rate rises with the lender's grade: {g['default_rate'].iloc[0]:.1%} (A) "
        f"to {g['default_rate'].iloc[-1]:.1%} (G) on train",
        fontsize=10, color=INK, x=0.01, ha="left",
    )
    fig.tight_layout()
    return _save(fig, path)


def plot_missing_by_year(df: pd.DataFrame, availability: pd.DataFrame, path: Path) -> Path:
    """Heatmap of the missing share per issue year for every column with missing values."""
    av = availability[availability["missing_share"] < 1.0]
    cols = av["variable"].tolist()
    m = missing_by_year(df, cols)
    fig, ax = plt.subplots(figsize=(7.5, 0.17 * len(cols) + 1.6))
    im = ax.imshow(m.T.to_numpy(), aspect="auto", cmap="Blues", vmin=0, vmax=1)
    split_of = {y: n for n, (lo, hi) in SPLIT_YEARS.items() for y in range(lo, hi + 1)}
    xlabels = [f"{y}\n{split_of.get(y, '')}" for y in m.index]
    ax.set_xticks(range(len(m.index)), xlabels, fontsize=7, color=INK_2)
    tag = {"structural": " [S]", "joint-only": " [J]", "true": ""}
    labels = [f"{v}{tag[k]}" for v, k in zip(av["variable"], av["kind"], strict=True)]
    ax.set_yticks(range(len(cols)), labels, fontsize=6, color=INK_2)
    for x in range(len(m.index)):
        ax.axvline(x - 0.5, color="white", linewidth=1)
    cbar = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
    cbar.ax.tick_params(labelsize=7)
    cbar.set_label("Share missing", fontsize=7, color=INK_2)
    n12 = int(((av["first_month"] >= "2012-01") & (av["first_month"] < "2013-01")).sum())
    n15 = int((av["first_month"] == "2015-12").sum())
    ax.set_title(
        f"{n12} bureau variables only exist from 2012, {n15} only from Dec-2015\n"
        "[S] structural missing (event never happened), [J] joint applications only;\n"
        "columns empty in every year omitted",
        fontsize=9, color=INK, loc="left",
    )
    for s in ax.spines.values():
        s.set_visible(False)
    return _save(fig, path)


def _band_axis(ax: plt.Axes, t: pd.DataFrame, overall: float, title: str,
               horizontal: bool = False) -> None:
    labels = t["band"].astype(str)
    color = [ORANGE if b == "Missing" else BLUE for b in labels]
    if horizontal:
        ax.barh(labels, t["default_rate"], height=0.6, color=color)
        ax.axvline(overall, color=INK_2, linestyle="--", linewidth=0.8)
        ax.invert_yaxis()
        _pct(ax, "x")
        _style(ax, "x")
    else:
        ax.bar(labels, t["default_rate"], width=0.6, color=color)
        ax.axhline(overall, color=INK_2, linestyle="--", linewidth=0.8)
        ax.tick_params(axis="x", rotation=60)
        for lab in ax.get_xticklabels():
            lab.set_ha("right")
        _pct(ax)
        _style(ax)
    ax.set_title(title, fontsize=8.5, color=INK, loc="left")


def _band_title(col: str, t: pd.DataFrame) -> str:
    valid = t[t["band"].astype(str) != "Missing"]
    lo, hi = valid["default_rate"].min(), valid["default_rate"].max()
    return f"{col}: {lo:.1%} to {hi:.1%} (IV {t['iv'].sum():.3f})"


def plot_default_by_band(train: pd.DataFrame, columns: list[str], path: Path,
                         ncols: int = 3, horizontal: bool = False) -> Path:
    """Small multiples of the default rate per band of each column (train only)."""
    require_train(train)
    overall = float(train[TARGET].mean())
    tables = {c: woe_table(train, c) for c in columns}
    nrows = int(np.ceil(len(columns) / ncols))
    size = (4.2 * ncols, 3.4 * nrows) if not horizontal else (4.6 * ncols, 4.2 * nrows)
    fig, axes = plt.subplots(nrows, ncols, figsize=size, squeeze=False)
    for ax, (col, t) in zip(axes.flat, tables.items(), strict=False):
        _band_axis(ax, t, overall, _band_title(col, t), horizontal=horizontal)
    for ax in axes.flat[len(columns):]:
        ax.set_visible(False)
    strongest = max(tables, key=lambda c: tables[c]["iv"].sum())
    fig.suptitle(
        f"{strongest} separates risk best among these variables (train 2007-2013; "
        f"dashed line = average {overall:.1%}; orange = missing)",
        fontsize=10, color=INK, x=0.01, ha="left",
    )
    fig.tight_layout()
    return _save(fig, path)


def plot_default_by_state(train: pd.DataFrame, path: Path, min_share: float = 0.005) -> Path:
    """Default rate per state on train; states below ``min_share`` folded into Other."""
    require_train(train)
    t = woe_table(train, "addr_state")
    t = t.sort_values("default_rate", ascending=False)
    overall = float(train[TARGET].mean())
    fig, ax = plt.subplots(figsize=(6, 0.2 * len(t) + 1.2))
    ax.barh(t["band"].astype(str), t["default_rate"], height=0.6, color=BLUE)
    ax.axvline(overall, color=INK_2, linestyle="--", linewidth=0.8)
    ax.invert_yaxis()
    ax.tick_params(axis="y", labelsize=7)
    _pct(ax, "x")
    _style(ax, "x")
    hi, lo = t.iloc[0], t.iloc[-1]
    ax.set_title(
        f"State matters little: {lo['band']} {lo['default_rate']:.1%} to {hi['band']} "
        f"{hi['default_rate']:.1%}, IV {t['iv'].sum():.3f} (train)",
        fontsize=9, color=INK, loc="left",
    )
    return _save(fig, path)


def plot_iv(iv: pd.DataFrame, path: Path, top: int = 30) -> Path:
    """Preliminary IV of the top variables on train; lender outputs marked."""
    t = iv.head(top)
    labels = [f"{v} (lender)" if lender else v for v, lender in zip(t["variable"], t["lender"],
                                                                   strict=True)]
    fig, ax = plt.subplots(figsize=(6.5, 0.22 * len(t) + 1.4))
    ax.barh(labels, t["iv"], height=0.6, color=[ORANGE if x else BLUE for x in t["lender"]])
    ax.axvline(config.IV_MIN, color=INK_2, linestyle="--", linewidth=0.8)
    ax.text(config.IV_MIN, len(t) - 0.4, f" IV {config.IV_MIN}", fontsize=7, color=INK_2)
    ax.invert_yaxis()
    ax.tick_params(axis="y", labelsize=7)
    _style(ax, "x")
    best = iv[~iv["lender"]].iloc[0]
    n_ok = int((iv["above_threshold"] & ~iv["lender"]).sum())
    ax.set_title(
        f"{n_ok} candidate variables pass IV > {config.IV_MIN}; the best, {best['variable']} "
        f"({best['iv']:.2f}),\nis far below the lender's own sub_grade "
        f"({iv.set_index('variable').loc['sub_grade', 'iv']:.2f}) (train, preliminary deciles)",
        fontsize=9, color=INK, loc="left",
    )
    return _save(fig, path)


def plot_psi(psi_df: pd.DataFrame, path: Path, top: int = 35) -> Path:
    """PSI train->test for the least stable variables, with and without the pre-introduction block.

    Orange: all train loans as reference. Blue (variables introduced later
    only): train loans issued once the variable is available.
    """
    t = psi_df.head(top).iloc[::-1]
    y = np.arange(len(t))
    cap = 1.0
    fig, ax = plt.subplots(figsize=(7.5, 0.24 * len(t) + 1.8))
    ax.barh(y + 0.2, np.minimum(t["psi_test"], cap), height=0.36, color=ORANGE,
            label="all train 2007-2013 -> test")
    since = t["psi_test_since_intro"]
    ax.barh(y - 0.2, np.minimum(since.fillna(0), cap), height=0.36, color=BLUE,
            label="train from availability month -> test")
    for yi, v in zip(y, t["psi_test"], strict=True):
        if v > cap:
            ax.text(cap, yi + 0.2, f" {v:.1f}", va="center", fontsize=6, color=INK_2)
    for thr, name in ((config.PSI_STABLE, "0.10"), (config.PSI_UNSTABLE, "0.25")):
        ax.axvline(thr, color=INK_2, linestyle="--", linewidth=0.8)
        ax.text(thr, len(t) - 0.2, f" {name}", fontsize=7, color=INK_2)
    labels = [f"{v} (from {m})" if isinstance(m, str) and m and m != "never" else v
              for v, m in zip(t["variable"], t["available_month"], strict=True)]
    ax.set_yticks(y, labels, fontsize=6.5)
    ax.set_xlim(0, cap * 1.12)
    ax.set_xlabel(f"PSI (bars capped at {cap:g})", fontsize=8, color=INK_2)
    ax.legend(fontsize=7, frameon=False, loc="lower right")
    _style(ax, "x")
    intro = psi_df[psi_df["psi_test_since_intro"].notna()]
    n_ok = int((intro["psi_test_since_intro"] < config.PSI_STABLE).sum())
    counts = psi_df["label_test"].value_counts()
    ax.set_title(
        f"{counts.get('unstable', 0)} variables are unstable train -> test (PSI > 0.25), "
        f"but for {n_ok} of the {len(intro)} introduced later\nthe shift is only their "
        "pre-introduction missing block: PSI < 0.10 once it is removed",
        fontsize=9, color=INK, loc="left",
    )
    return _save(fig, path)


# --------------------------------------------------------------------------
# Orchestration
# --------------------------------------------------------------------------
@dataclass
class EDAResults:
    """Tables produced by ``run_eda``."""

    default_by_year: pd.DataFrame
    default_by_grade: pd.DataFrame
    default_by_sub_grade: pd.DataFrame
    woe: pd.DataFrame
    iv: pd.DataFrame
    availability: pd.DataFrame
    introduced: pd.DataFrame
    constants: list[str]
    distributions: pd.DataFrame
    psi: pd.DataFrame
    proxies: pd.DataFrame
    figures: list[Path]


def run_eda(df: pd.DataFrame, figures_dir: Path = config.FIGURES_DIR) -> EDAResults:
    """Run every analysis on a prepared frame (``prepare_eda_frame``) and save the figures."""
    train = df[df[SPLIT_COL] == "train"]
    blind = df.drop(columns=TARGET)  # every target-free analysis gets this frame
    features = candidate_features(blind)
    with_lender = candidate_features(blind, include_lender=True)

    availability = column_availability(blind)
    psi_df = psi_table(blind, features, availability)
    iv = iv_table(train, with_lender)
    woe = pd.concat(
        [woe_table(train, c) for c in [*MAIN_NUMERIC, *MAIN_CATEGORICAL, "addr_state"]],
        ignore_index=True,
    )
    figures = [
        plot_default_by_year(train, figures_dir / "eda_default_rate_by_year.png"),
        plot_default_by_grade(train, figures_dir / "eda_default_rate_by_grade.png"),
        plot_missing_by_year(blind, availability, figures_dir / "eda_missing_by_year.png"),
        plot_default_by_band(train, list(MAIN_NUMERIC),
                             figures_dir / "eda_default_by_band_numeric.png"),
        plot_default_by_band(train, list(MAIN_CATEGORICAL),
                             figures_dir / "eda_default_by_band_categorical.png",
                             horizontal=True),
        plot_default_by_state(train, figures_dir / "eda_default_by_state.png"),
        plot_iv(iv, figures_dir / "eda_iv_train.png"),
        plot_psi(psi_df, figures_dir / "eda_psi_train_vs_test.png"),
    ]
    return EDAResults(
        default_by_year=default_rate_by(train.assign(issue_year=train[DATE_COL].dt.year),
                                        "issue_year"),
        default_by_grade=default_rate_by(train, "grade"),
        default_by_sub_grade=default_rate_by(train, "sub_grade"),
        woe=woe,
        iv=iv,
        availability=availability,
        introduced=introduced_later(availability),
        constants=constant_columns(blind),
        distributions=describe_by_split(blind, features),
        psi=psi_df,
        proxies=lender_proxies(train.drop(columns=TARGET), features),
        figures=figures,
    )


def _md(df: pd.DataFrame, floatfmt: str = ".4f") -> str:
    """Render a frame as a GitHub markdown table without optional dependencies."""
    def cell(v: object) -> str:
        if isinstance(v, float | np.floating):
            return "" if np.isnan(v) else format(v, floatfmt)
        return str(v)

    head = "| " + " | ".join(map(str, df.columns)) + " |"
    sep = "|" + "|".join("---" for _ in df.columns) + "|"
    body = ["| " + " | ".join(cell(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join([head, sep, *body])


def write_tables(res: EDAResults, tables_dir: Path = TABLES_DIR) -> list[Path]:
    """Write every EDA table as markdown in ``tables_dir``."""
    tables_dir.mkdir(parents=True, exist_ok=True)
    items = {
        "eda_default_by_year_train": res.default_by_year,
        "eda_default_by_grade_train": res.default_by_grade,
        "eda_default_by_sub_grade_train": res.default_by_sub_grade,
        "eda_woe_main_variables_train": res.woe,
        "eda_iv_train": res.iv,
        "eda_missing_availability": res.availability,
        "eda_introduced_later": res.introduced,
        "eda_distributions_by_split": res.distributions,
        "eda_psi": res.psi,
        "eda_lender_proxies_train": res.proxies,
    }
    paths = []
    for name, table in items.items():
        path = tables_dir / f"{name}.md"
        path.write_text(f"# {name}\n\n{_md(table)}\n", encoding="utf-8")
        paths.append(path)
    path = tables_dir / "eda_constant_columns.md"
    path.write_text("# eda_constant_columns\n\n" + "\n".join(f"- `{c}`" for c in res.constants)
                    + "\n", encoding="utf-8")
    paths.append(path)
    return paths


def main(argv: list[str] | None = None) -> None:
    """Load the perimeter, run the EDA, write figures and tables."""
    parser = argparse.ArgumentParser(description="Exploratory data analysis (milestone 3)")
    parser.parse_args(argv)
    res = run_eda(load_eda_frame())
    tables = write_tables(res)
    for p in [*res.figures, *tables]:
        print(p.relative_to(config.ROOT_DIR))


if __name__ == "__main__":
    main()
