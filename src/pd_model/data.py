"""Ingestion: raw CSV -> parquet, perimeter filters and target definition.

Pipeline (``python -m pd_model.data``):

1. ``convert_raw_to_parquet``: stream the gzipped CSV in chunks into a single
   parquet file with a stable schema (text columns as string, everything else
   as float64). Non-loan rows (the summary/footer lines of the Kaggle file) are
   dropped and counted.
2. ``build_perimeter``: apply the perimeter filters (36-month term, vintages
   2007-06..2015-12, credit-policy exclusions, non-final statuses), build the
   binary target, attach the out-of-time split and write the interim parquet
   plus a JSON log with every count.

The raw file in ``data/raw`` is never modified.
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from pd_model.config import (
    CSV_CHUNKSIZE,
    DEFAULT_STATUSES,
    GOOD_STATUSES,
    INGESTION_LOG,
    ISSUE_END,
    ISSUE_START,
    PERIMETER_PARQUET,
    POLICY_EXCLUDED_PREFIX,
    RAW_FILE,
    RAW_PARQUET,
    RAW_STR_DTYPES,
    SPLIT_COL,
    SPLIT_YEARS,
    TARGET,
    TERM_KEEP,
)
from pd_model.split import assign_split

logger = logging.getLogger(__name__)

PERIMETER_COLUMNS: tuple[str, ...] = ("term", "issue_d", "loan_status")
REQUIRED_LOAN_COLUMNS: tuple[str, ...] = ("loan_amnt", "issue_d")

MONTHS: dict[str, int] = {
    m: i
    for i, m in enumerate(
        ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"],
        start=1,
    )
}

FILTER_REASONS: dict[str, str] = {
    "invalid_rows": "missing or unparsable issue_d, term or loan_status",
    "term_not_36_months": "perimeter restricted to 36-month loans",
    "vintage_out_of_range": (
        f"issued outside {ISSUE_START[:7]}..{ISSUE_END[:7]}: later vintages have not "
        "reached maturity at the 2018Q4 snapshot (censoring bias)"
    ),
    "policy_excluded": (
        "status 'Does not meet the credit policy': loans granted outside the "
        "lender's standard credit policy"
    ),
    "non_final_status": "loan still open at the snapshot: final outcome not observed",
}


# --------------------------------------------------------------------------
# Parsing helpers
# --------------------------------------------------------------------------
def parse_month_year(s: pd.Series) -> pd.Series:
    """Parse ``"Mon-YYYY"`` strings (e.g. ``"Dec-2015"``) into month-start Timestamps.

    Locale independent; unparsable values become ``NaT``. Datetime input is
    returned unchanged.
    """
    if pd.api.types.is_datetime64_any_dtype(s):
        return s
    parts = s.astype("string").str.strip().str.extract(r"^([A-Za-z]{3})-(\d{4})$")
    month = pd.to_numeric(parts[0].str.lower().map(MONTHS), errors="coerce")
    year = pd.to_numeric(parts[1], errors="coerce")
    frame = pd.DataFrame({"year": year, "month": month, "day": 1}, index=s.index)
    valid = frame["year"].notna() & frame["month"].notna()
    out = pd.Series(pd.NaT, index=s.index, dtype="datetime64[ns]")
    if valid.any():
        out[valid] = pd.to_datetime(frame.loc[valid].astype("int64"))
    return out


def parse_issue_date(s: pd.Series) -> pd.Series:
    """Parse the ``issue_d`` column (format ``ISSUE_DATE_FORMAT``, e.g. ``"Dec-2015"``)."""
    return parse_month_year(s)


def _value_counts(s: pd.Series) -> dict[str, int]:
    """Value counts as a JSON-friendly dict, missing values included."""
    vc = s.astype("string").fillna("<missing>").value_counts()
    return {str(k): int(v) for k, v in vc.items()}


# --------------------------------------------------------------------------
# Raw CSV -> parquet
# --------------------------------------------------------------------------
def _csv_columns(path: Path) -> list[str]:
    """Header of the raw CSV."""
    return list(pd.read_csv(path, nrows=0).columns)


def read_raw_csv(path: Path = RAW_FILE, chunksize: int = CSV_CHUNKSIZE) -> Iterator[pd.DataFrame]:
    """Iterate over the raw CSV in chunks with explicit string dtypes for text columns."""
    columns = _csv_columns(path)
    dtype = {c: t for c, t in RAW_STR_DTYPES.items() if c in columns}
    yield from pd.read_csv(path, chunksize=chunksize, dtype=dtype, low_memory=False)


def raw_schema(columns: list[str]) -> pa.Schema:
    """Stable arrow schema: string for text columns, float64 for everything else."""
    return pa.schema(
        [pa.field(c, pa.string() if c in RAW_STR_DTYPES else pa.float64()) for c in columns]
    )


def _coerce_chunk(chunk: pd.DataFrame, coerced: dict[str, int]) -> pd.DataFrame:
    """Cast text columns to string and all others to float64, counting coerced values."""
    out = {}
    for col in chunk.columns:
        s = chunk[col]
        if col in RAW_STR_DTYPES:
            out[col] = s.astype("string")
            continue
        if not pd.api.types.is_numeric_dtype(s):
            num = pd.to_numeric(s, errors="coerce")
            lost = int((s.notna() & num.isna()).sum())
            if lost:
                coerced[col] = coerced.get(col, 0) + lost
            s = num
        out[col] = s.astype("float64")
    return pd.DataFrame(out, index=chunk.index)


def _loan_rows(chunk: pd.DataFrame) -> pd.Series:
    """Boolean mask of genuine loan rows (footer/summary rows have no amount or date)."""
    mask = pd.Series(True, index=chunk.index)
    for col in REQUIRED_LOAN_COLUMNS:
        mask &= chunk[col].notna()
    return mask


def meta_path(dst: Path) -> Path:
    """Sidecar JSON with the conversion counts for a raw parquet file."""
    return dst.with_suffix(".meta.json")


def convert_raw_to_parquet(
    src: Path = RAW_FILE,
    dst: Path = RAW_PARQUET,
    chunksize: int = CSV_CHUNKSIZE,
    overwrite: bool = False,
) -> int:
    """Stream the raw CSV into a single parquet file.

    Non-loan rows are dropped and counted; values that cannot be parsed as
    numbers in numeric columns are set to NaN and counted per column. Counts
    are written to ``meta_path(dst)``.

    Returns:
        Number of loan rows written.
    """
    src, dst = Path(src), Path(dst)
    if dst.exists() and not overwrite:
        logger.info("%s exists, skipping conversion", dst)
        return pq.ParquetFile(dst).metadata.num_rows

    start = time.perf_counter()
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.name + ".tmp")
    columns = _csv_columns(src)
    missing = [c for c in REQUIRED_LOAN_COLUMNS if c not in columns]
    if missing:
        raise ValueError(f"Raw file lacks required columns: {missing}")
    schema = raw_schema(columns)

    rows_read = rows_written = 0
    coerced: dict[str, int] = {}
    with pq.ParquetWriter(tmp, schema, compression="zstd") as writer:
        for chunk in read_raw_csv(src, chunksize=chunksize):
            rows_read += len(chunk)
            chunk = _coerce_chunk(chunk, coerced)
            chunk = chunk.loc[_loan_rows(chunk)]
            rows_written += len(chunk)
            writer.write_table(pa.Table.from_pandas(chunk, schema=schema, preserve_index=False))
    tmp.replace(dst)

    meta = {
        "source": src.name,
        "csv_rows_read": rows_read,
        "non_loan_rows_dropped": rows_read - rows_written,
        "rows_written": rows_written,
        "n_columns": len(columns),
        "coerced_to_nan": coerced,
        "elapsed_seconds": round(time.perf_counter() - start, 2),
        "parquet_bytes": dst.stat().st_size,
    }
    meta_path(dst).write_text(json.dumps(meta, indent=2), encoding="utf-8")
    if coerced:
        logger.warning("Non-numeric values coerced to NaN: %s", coerced)
    return rows_written


# --------------------------------------------------------------------------
# Perimeter and target
# --------------------------------------------------------------------------
def _drop_step(
    df: pd.DataFrame,
    remove: pd.Series,
    name: str,
    removed: dict[str, Any],
    breakdown: pd.Series | None = None,
) -> pd.DataFrame:
    """Remove the rows flagged in ``remove`` and record the count and reason."""
    entry: dict[str, Any] = {"n": int(remove.sum()), "reason": FILTER_REASONS[name]}
    if breakdown is not None:
        entry["breakdown"] = _value_counts(breakdown[remove])
    removed[name] = entry
    return df.loc[~remove]


def apply_perimeter(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Apply the perimeter filters in a fixed order, counting removed rows.

    Order: (1) invalid rows, (2) term other than 36 months, (3) vintage outside
    ``ISSUE_START..ISSUE_END``, (4) "Does not meet the credit policy" statuses,
    (5) non-final statuses. In the output ``term`` and ``loan_status`` are
    stripped strings and ``issue_d`` is a Timestamp.

    Returns:
        ``(filtered_df, counts)`` where ``counts`` has ``rows_in``, ``removed``
        (one entry per filter with ``n``, ``reason`` and an optional
        ``breakdown``) and ``rows_out``.
    """
    out = df.assign(
        term=df["term"].astype("string").str.strip(),
        loan_status=df["loan_status"].astype("string").str.strip(),
        issue_d=parse_issue_date(df["issue_d"]),
    )
    removed: dict[str, Any] = {}

    invalid = out["issue_d"].isna() | out["term"].isna() | out["loan_status"].isna()
    out = _drop_step(out, invalid, "invalid_rows", removed)

    out = _drop_step(out, out["term"] != TERM_KEEP, "term_not_36_months", removed, out["term"])

    in_range = out["issue_d"].between(pd.Timestamp(ISSUE_START), pd.Timestamp(ISSUE_END))
    year = out["issue_d"].dt.year.astype("string")
    out = _drop_step(out, ~in_range, "vintage_out_of_range", removed, year)

    policy = out["loan_status"].str.startswith(POLICY_EXCLUDED_PREFIX)
    out = _drop_step(out, policy, "policy_excluded", removed, out["loan_status"])

    final = out["loan_status"].isin(DEFAULT_STATUSES + GOOD_STATUSES)
    out = _drop_step(out, ~final, "non_final_status", removed, out["loan_status"])

    counts = {"rows_in": len(df), "removed": removed, "rows_out": len(out)}
    return out, counts


def make_target(df: pd.DataFrame) -> pd.DataFrame:
    """Add the binary target: 1 for Charged Off / Default, 0 for Fully Paid.

    Raises:
        ValueError: if any status is neither a default nor a good final status
            (the perimeter must be applied first).
    """
    status = df["loan_status"].astype("string").str.strip()
    unknown = ~status.isin(DEFAULT_STATUSES + GOOD_STATUSES)
    if unknown.any():
        raise ValueError(f"Statuses without a target mapping: {_value_counts(status[unknown])}")
    return df.assign(**{TARGET: status.isin(DEFAULT_STATUSES).astype("int8")})


# --------------------------------------------------------------------------
# Raw parquet -> perimeter parquet
# --------------------------------------------------------------------------
def _read_rows(src: Path, positions: np.ndarray, batch_size: int = CSV_CHUNKSIZE) -> pd.DataFrame:
    """Read only the given (sorted) row positions of a parquet file, batch by batch."""
    pf = pq.ParquetFile(src)
    tables: list[pa.Table] = []
    offset = 0
    for batch in pf.iter_batches(batch_size=batch_size):
        n = batch.num_rows
        lo, hi = np.searchsorted(positions, [offset, offset + n])
        if hi > lo:
            local = pa.array(positions[lo:hi] - offset)
            tables.append(pa.Table.from_batches([batch]).take(local))
        offset += n
    table = pa.concat_tables(tables) if tables else pf.schema_arrow.empty_table()
    out = table.to_pandas()
    out.index = pd.Index(positions)
    return out


def _rate_table(df: pd.DataFrame, by: str) -> dict[str, dict[str, Any]]:
    """Rows, defaults and default rate per group."""
    grouped = df.groupby(by, observed=True)[TARGET].agg(["size", "sum", "mean"])
    return {
        str(k): {
            "rows": int(r["size"]),
            "defaults": int(r["sum"]),
            "default_rate": float(r["mean"]),
        }
        for k, r in grouped.iterrows()
    }


def _split_table(df: pd.DataFrame) -> dict[str, dict[str, Any]]:
    """Per-split rows and default rates, in train/validation/test order."""
    rates = _rate_table(df, SPLIT_COL)
    return {
        name: {"years": list(SPLIT_YEARS[name]), **rates.get(name, {"rows": 0, "defaults": 0})}
        for name in SPLIT_YEARS
    }


def build_perimeter(
    src: Path = RAW_PARQUET,
    dst: Path = PERIMETER_PARQUET,
    log_path: Path = INGESTION_LOG,
) -> dict[str, Any]:
    """Apply perimeter and target to the raw parquet and write the interim dataset.

    Memory-aware: the filters run on the three perimeter columns only; the full
    rows are then read batch by batch keeping just the selected positions.

    Returns:
        The ingestion log (also written as JSON to ``log_path``).
    """
    start = time.perf_counter()
    src, dst, log_path = Path(src), Path(dst), Path(log_path)
    narrow = pd.read_parquet(src, columns=list(PERIMETER_COLUMNS))
    kept, counts = apply_perimeter(narrow)

    full = _read_rows(src, kept.index.to_numpy())
    for col in PERIMETER_COLUMNS:
        full[col] = kept[col]
    full = make_target(full)
    full["issue_year"] = full["issue_d"].dt.year.astype("int16")
    full[SPLIT_COL] = assign_split(full["issue_d"])
    full = full.reset_index(drop=True)

    dst.parent.mkdir(parents=True, exist_ok=True)
    full.to_parquet(dst, index=False, compression="zstd")

    meta_file = meta_path(src)
    conversion = json.loads(meta_file.read_text(encoding="utf-8")) if meta_file.exists() else {}
    log: dict[str, Any] = {
        "conversion": conversion,
        "rows_read": counts["rows_in"],
        "perimeter": counts,
        "rows_final": len(full),
        "n_columns": full.shape[1],
        "default_rate_overall": float(full[TARGET].mean()) if len(full) else None,
        "by_split": _split_table(full),
        "by_issue_year": _rate_table(full, "issue_year"),
        "elapsed_seconds": round(time.perf_counter() - start, 2),
        "parquet_file": dst.name,
        "parquet_bytes": dst.stat().st_size,
    }
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_path.write_text(json.dumps(log, indent=2), encoding="utf-8")
    return log


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------
def format_summary(log: dict[str, Any]) -> str:
    """Human-readable summary of the ingestion log."""
    conv = log.get("conversion", {})
    lines = ["== Ingestion summary =="]
    if conv:
        lines += [
            f"CSV rows read:              {conv['csv_rows_read']:>10,}",
            f"  non-loan rows dropped:    {conv['non_loan_rows_dropped']:>10,}",
            f"Rows in raw parquet:        {conv['rows_written']:>10,}"
            f"  ({conv['parquet_bytes'] / 1e6:,.1f} MB, {conv['elapsed_seconds']:.1f} s)",
        ]
    lines.append(f"Rows entering perimeter:    {log['rows_read']:>10,}")
    for name, entry in log["perimeter"]["removed"].items():
        lines.append(f"  - {name:<26}{entry['n']:>10,}   {entry['reason']}")
        if name in {"policy_excluded", "non_final_status"}:
            for status, n in entry.get("breakdown", {}).items():
                lines.append(f"      {status:<52}{n:>8,}")
    lines.append(f"Rows final:                 {log['rows_final']:>10,}")
    lines.append("\nSplit         years        rows   defaults   rate")
    for name, s in log["by_split"].items():
        rate = s.get("default_rate", float("nan"))
        yrs = f"{s['years'][0]}-{s['years'][1]}"
        lines.append(f"{name:<12}{yrs:>11}{s['rows']:>10,}{s['defaults']:>10,}{rate:>9.2%}")
    lines.append("\nIssue year     rows   defaults   rate")
    for year, s in log["by_issue_year"].items():
        lines.append(f"{year:<9}{s['rows']:>10,}{s['defaults']:>10,}{s['default_rate']:>9.2%}")
    lines.append(
        f"\nPerimeter parquet: {log['parquet_file']} "
        f"({log['parquet_bytes'] / 1e6:,.1f} MB), built in {log['elapsed_seconds']:.1f} s"
    )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    """Run conversion and perimeter construction, then print the summary."""
    parser = argparse.ArgumentParser(description="Raw CSV -> parquet -> perimeter + target")
    parser.add_argument("--overwrite", action="store_true", help="rebuild the raw parquet")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    start = time.perf_counter()
    convert_raw_to_parquet(overwrite=args.overwrite)
    log = build_perimeter()
    print(format_summary(log))
    print(f"Total elapsed: {time.perf_counter() - start:.1f} s")


if __name__ == "__main__":
    main()
