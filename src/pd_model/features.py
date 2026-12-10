"""Feature engineering: leakage removal, cleaning and derived features.

Only information available at origination may be used. ``drop_leakage``
removes payment/recovery/post-origination columns, hardship and settlement
programmes, identifiers and free text (lists in ``config``). The lender's own
risk outputs (grade, sub_grade, int_rate) are kept in the dataset because the
benchmark needs ``sub_grade``; the modelling code excludes them.

Missing values with a meaning (e.g. ``mths_since_*`` = event never happened)
are not imputed: a ``<col>_missing`` flag is added instead.

Decisions approved after the EDA (PREREGISTRATION.md, section 6.1):

* T1/T2/T4 (``clean_values``): rare ``home_ownership`` and ``purpose`` levels
  folded, ``dti`` sentinel 999 set to missing;
* B1 (``add_not_collected_flags``): bureau variables introduced in 2012 are
  "not collected" on loans issued before ``config.COLLECTION_START``; one
  ``not_collected_<YYYYMM>`` flag per start month, and the structural
  ``<col>_missing`` flags only mark missing values that were collected;
* the exclusions E1-E9 are applied when the model features are selected
  (``evaluate.model_feature_columns``): the columns stay in the data.
"""

from __future__ import annotations

import argparse
from collections.abc import Iterable

import numpy as np
import pandas as pd

from pd_model.config import (
    COLLECTION_START,
    DATE_COL,
    DTI_SENTINEL,
    FEATURES_PARQUET,
    HOME_OWNERSHIP_OTHER,
    ID_TEXT_COLUMNS,
    LEAKAGE_COLUMNS,
    LEAKAGE_PREFIXES,
    MISSING_FLAG_SUFFIX,
    NOT_COLLECTED_PREFIX,
    PERIMETER_PARQUET,
    PURPOSE_TO_OTHER,
    STRUCTURAL_MISSING_COLUMNS,
    STRUCTURAL_MISSING_PREFIXES,
    TARGET,
)
from pd_model.data import parse_issue_date, parse_month_year

MISSING_FLAG_PREFIXES: tuple[str, ...] = STRUCTURAL_MISSING_PREFIXES


# --------------------------------------------------------------------------
# Leakage
# --------------------------------------------------------------------------
def is_forbidden(column: str) -> bool:
    """True if ``column`` is a leakage, identifier or free-text column."""
    return (
        column in LEAKAGE_COLUMNS
        or column in ID_TEXT_COLUMNS
        or column.startswith(LEAKAGE_PREFIXES)
    )


def forbidden_columns(columns: Iterable[str]) -> list[str]:
    """Forbidden columns among ``columns``, in their original order."""
    return [c for c in columns if is_forbidden(c)]


def drop_leakage(df: pd.DataFrame) -> pd.DataFrame:
    """Remove every forbidden column (``loan_status`` included).

    Raises:
        ValueError: if the target has not been built yet, since dropping
            ``loan_status`` before would lose it.
    """
    if TARGET not in df.columns:
        raise ValueError(f"Build the target '{TARGET}' before dropping loan_status")
    return df.drop(columns=forbidden_columns(df.columns))


# --------------------------------------------------------------------------
# Cleaning helpers
# --------------------------------------------------------------------------
def safe_divide(num: pd.Series, den: pd.Series) -> pd.Series:
    """Element-wise ``num / den`` with NaN where ``den`` is missing or <= 0."""
    num = pd.to_numeric(num, errors="coerce").astype("float64")
    den = pd.to_numeric(den, errors="coerce").astype("float64")
    return (num / den.where(den > 0)).astype("float64")


def percent_to_number(s: pd.Series) -> pd.Series:
    """Convert ``"29.7%"`` strings (or numbers) to floats in percentage points."""
    if pd.api.types.is_numeric_dtype(s):
        return s.astype("float64")
    cleaned = s.astype("string").str.strip().str.rstrip("%")
    return pd.to_numeric(cleaned, errors="coerce").astype("float64")


def emp_length_to_years(s: pd.Series) -> pd.Series:
    """Map ``emp_length`` strings to years: ``"< 1 year"`` -> 0, ``"10+ years"`` -> 10.

    ``"n/a"`` and missing values become NaN.
    """
    text = s.astype("string").str.strip()
    years = pd.to_numeric(text.str.extract(r"(\d+)")[0], errors="coerce").astype("float64")
    years[text.str.startswith("<").fillna(False).astype(bool)] = 0.0
    return years


def months_between(start: pd.Series, end: pd.Series) -> pd.Series:
    """Whole calendar months from ``start`` to ``end`` (both datetime)."""
    months = (end.dt.year - start.dt.year) * 12 + (end.dt.month - start.dt.month)
    return months.astype("float64")


def clean_values(df: pd.DataFrame) -> pd.DataFrame:
    """Transformations T1, T2, T4.

    - ``home_ownership``: OTHER / NONE / ANY -> OTHER;
    - ``purpose``: ``config.PURPOSE_TO_OTHER`` -> ``other``;
    - ``dti`` >= ``DTI_SENTINEL`` (999) -> missing.
    """
    out = df.copy()
    if "home_ownership" in out.columns:
        home = out["home_ownership"].astype("string").str.strip().str.upper()
        out["home_ownership"] = home.where(~home.isin(HOME_OWNERSHIP_OTHER), "OTHER")
    if "purpose" in out.columns:
        purpose = out["purpose"].astype("string").str.strip()
        out["purpose"] = purpose.where(~purpose.isin(PURPOSE_TO_OTHER), "other")
    if "dti" in out.columns:
        dti = pd.to_numeric(out["dti"], errors="coerce").astype("float64")
        out["dti"] = dti.where(dti < DTI_SENTINEL)
    return out


# --------------------------------------------------------------------------
# Derived features
# --------------------------------------------------------------------------
def add_derived_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add derived features; each one is built only if its inputs are present.

    - ``fico_mid``: mean of ``fico_range_low`` and ``fico_range_high``;
    - ``credit_history_months``: months from ``earliest_cr_line`` to ``issue_d``;
    - ``loan_to_income``: ``loan_amnt / annual_inc``;
    - ``installment_to_income``: ``installment * 12 / annual_inc``;
    - ``revol_util``: numeric percentage;
    - ``emp_length_years`` + ``emp_length_missing`` (raw ``emp_length`` dropped).

    Ratios with zero or missing income are NaN.
    """
    out = df.copy()
    cols = set(out.columns)
    if {"fico_range_low", "fico_range_high"} <= cols:
        out["fico_mid"] = (out["fico_range_low"] + out["fico_range_high"]) / 2.0
    if {"earliest_cr_line", "issue_d"} <= cols:
        out["credit_history_months"] = months_between(
            parse_month_year(out["earliest_cr_line"]), parse_issue_date(out["issue_d"])
        )
    if {"loan_amnt", "annual_inc"} <= cols:
        out["loan_to_income"] = safe_divide(out["loan_amnt"], out["annual_inc"])
    if {"installment", "annual_inc"} <= cols:
        out["installment_to_income"] = safe_divide(out["installment"] * 12, out["annual_inc"])
    if "revol_util" in cols:
        out["revol_util"] = percent_to_number(out["revol_util"])
    if "emp_length" in cols:
        out["emp_length_years"] = emp_length_to_years(out["emp_length"])
        out["emp_length_missing"] = out["emp_length_years"].isna().astype("int8")
        out = out.drop(columns="emp_length")
    return out


def not_collected_flag(start: str) -> str:
    """Name of the flag of loans issued before ``start`` (e.g. ``not_collected_201209``)."""
    return f"{NOT_COLLECTED_PREFIX}{start[:7].replace('-', '')}"


def not_collected_mask(df: pd.DataFrame, column: str) -> pd.Series:
    """True where ``column`` is missing because it was not yet collected (B1).

    Requires the issue date; columns without a collection start are never
    "not collected".
    """
    start = COLLECTION_START.get(column)
    if start is None or DATE_COL not in df.columns:
        return pd.Series(False, index=df.index)
    issued = parse_issue_date(df[DATE_COL])
    return df[column].isna() & (issued < pd.Timestamp(start))


def add_not_collected_flags(df: pd.DataFrame) -> pd.DataFrame:
    """One int8 flag per collection start month: loan issued before that month (B1).

    The flags exist in every split (all zeros from 2013 on) so that the schema
    is stable.
    """
    if DATE_COL not in df.columns:
        return df.copy()
    issued = parse_issue_date(df[DATE_COL])
    flags = {
        not_collected_flag(start): (issued < pd.Timestamp(start)).astype("int8")
        for start in sorted(set(COLLECTION_START.values()))
    }
    return df.assign(**flags)


def _has_structural_missing(column: str) -> bool:
    return (
        column.startswith(STRUCTURAL_MISSING_PREFIXES) or column in STRUCTURAL_MISSING_COLUMNS
    ) and not column.endswith(MISSING_FLAG_SUFFIX)


def add_missing_flags(
    df: pd.DataFrame, prefixes: tuple[str, ...] = MISSING_FLAG_PREFIXES
) -> pd.DataFrame:
    """Add ``<col>_missing`` int8 flags for columns whose missingness has a meaning.

    Flags are created for every column with one of ``prefixes`` or listed in
    ``config.STRUCTURAL_MISSING_COLUMNS`` (even when no value is missing in
    this frame) so that all splits share the same schema. A value missing
    because it was not yet collected (B1) is not flagged as structural.
    Values are left untouched: no imputation.
    """
    targets = [
        c for c in df.columns
        if (c.startswith(prefixes) or _has_structural_missing(c))
        and not c.endswith(MISSING_FLAG_SUFFIX)
    ]
    flags = {
        f"{c}{MISSING_FLAG_SUFFIX}": (df[c].isna() & ~not_collected_mask(df, c)).astype("int8")
        for c in targets
    }
    return df.assign(**flags) if flags else df.copy()


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Full pipeline: leakage removal, cleaning, derived features, B1 and missing flags."""
    out = drop_leakage(df)
    out = clean_values(out)
    out = add_derived_features(out)
    out = add_not_collected_flags(out)
    out = add_missing_flags(out)
    if "earliest_cr_line" in out.columns:
        out = out.drop(columns="earliest_cr_line")
    return out


def main(argv: list[str] | None = None) -> None:
    """Read the perimeter parquet, build features and write the processed parquet."""
    parser = argparse.ArgumentParser(description="Build model features")
    parser.parse_args(argv)
    df = pd.read_parquet(PERIMETER_PARQUET)
    out = build_features(df)
    FEATURES_PARQUET.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(FEATURES_PARQUET, index=False, compression="zstd")
    n_num = int(np.sum([pd.api.types.is_numeric_dtype(out[c]) for c in out.columns]))
    print(f"Features written: {FEATURES_PARQUET.name} {out.shape}, {n_num} numeric columns")


if __name__ == "__main__":
    main()
