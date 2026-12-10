"""Perimeter filters, target definition and raw-file conversion."""

from __future__ import annotations

import gzip
import json

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from pd_model.config import ISSUE_END, ISSUE_START, POLICY_EXCLUDED_PREFIX, TARGET
from pd_model.data import (
    apply_perimeter,
    build_perimeter,
    convert_raw_to_parquet,
    format_summary,
    make_target,
    meta_path,
    parse_issue_date,
)


def _row(term: str = " 36 months", issue_d: str = "Jun-2012", status: str = "Fully Paid") -> dict:
    return {"term": term, "issue_d": issue_d, "loan_status": status}


# --------------------------------------------------------------------------
# Target
# --------------------------------------------------------------------------
def test_make_target_mapping() -> None:
    df = pd.DataFrame({"loan_status": ["Fully Paid", "Charged Off", "Default", " Fully Paid "]})
    out = make_target(df)
    assert out[TARGET].tolist() == [0, 1, 1, 0]
    assert out[TARGET].dtype == "int8"
    assert "loan_status" in out.columns


@pytest.mark.parametrize("status", ["Current", "In Grace Period", "Late (31-120 days)"])
def test_make_target_rejects_non_final(status: str) -> None:
    with pytest.raises(ValueError):
        make_target(pd.DataFrame({"loan_status": ["Fully Paid", status]}))


# --------------------------------------------------------------------------
# Perimeter
# --------------------------------------------------------------------------
def test_parse_issue_date() -> None:
    out = parse_issue_date(pd.Series(["Dec-2015", "jun-2007", "bad", None]))
    assert out.iloc[0] == pd.Timestamp("2015-12-01")
    assert out.iloc[1] == pd.Timestamp("2007-06-01")
    assert out.iloc[2:].isna().all()


def test_perimeter_output_is_in_scope(synthetic_raw: pd.DataFrame) -> None:
    out, _ = apply_perimeter(synthetic_raw)
    assert len(out) > 0
    assert (out["term"] == "36 months").all()
    assert out["issue_d"].between(pd.Timestamp(ISSUE_START), pd.Timestamp(ISSUE_END)).all()
    assert set(out["loan_status"]) <= {"Fully Paid", "Charged Off", "Default"}
    assert make_target(out)[TARGET].isin([0, 1]).all()


def test_perimeter_counts_add_up(synthetic_raw: pd.DataFrame) -> None:
    out, counts = apply_perimeter(synthetic_raw)
    removed = sum(e["n"] for e in counts["removed"].values())
    assert counts["rows_in"] == len(synthetic_raw)
    assert counts["rows_out"] == len(out)
    assert counts["rows_in"] == counts["rows_out"] + removed
    assert list(counts["removed"]) == [
        "invalid_rows", "term_not_36_months", "vintage_out_of_range",
        "policy_excluded", "non_final_status",
    ]  # fmt: skip
    for entry in counts["removed"].values():
        assert entry["reason"]
        if "breakdown" in entry:
            assert sum(entry["breakdown"].values()) == entry["n"]


def test_vintage_boundaries() -> None:
    dates = ["May-2007", "Jun-2007", "Dec-2015", "Jan-2016", "Dec-2006"]
    out, counts = apply_perimeter(pd.DataFrame([_row(issue_d=d) for d in dates]))
    assert out["issue_d"].dt.strftime("%Y-%m").tolist() == ["2007-06", "2015-12"]
    assert counts["removed"]["vintage_out_of_range"]["n"] == 3


def test_term_filter() -> None:
    df = pd.DataFrame([_row(term=" 36 months"), _row(term=" 60 months"), _row(term="36 months")])
    out, counts = apply_perimeter(df)
    assert len(out) == 2
    assert counts["removed"]["term_not_36_months"]["breakdown"] == {"60 months": 1}


def test_policy_and_non_final_exclusions() -> None:
    statuses = [
        "Fully Paid",
        f"{POLICY_EXCLUDED_PREFIX}. Status:Fully Paid",
        f"{POLICY_EXCLUDED_PREFIX}. Status:Charged Off",
        "Current",
        "In Grace Period",
        "Late (16-30 days)",
        "Charged Off",
    ]
    out, counts = apply_perimeter(pd.DataFrame([_row(status=s) for s in statuses]))
    assert out["loan_status"].tolist() == ["Fully Paid", "Charged Off"]
    assert counts["removed"]["policy_excluded"]["n"] == 2
    assert counts["removed"]["non_final_status"]["breakdown"] == {
        "Current": 1, "In Grace Period": 1, "Late (16-30 days)": 1,
    }  # fmt: skip


def test_invalid_rows_removed() -> None:
    df = pd.DataFrame([_row(), _row(issue_d="not a date"), _row(status=None), _row(term=None)])
    out, counts = apply_perimeter(df)
    assert len(out) == 1
    assert counts["removed"]["invalid_rows"]["n"] == 3


# --------------------------------------------------------------------------
# Raw CSV -> parquet -> perimeter (end to end on a tiny synthetic file)
# --------------------------------------------------------------------------
def _write_gz_csv(df: pd.DataFrame, path) -> None:
    with gzip.open(path, "wt", encoding="utf-8", newline="") as f:
        df.to_csv(f, index=False)


def test_convert_raw_to_parquet_schema_and_footer(tmp_path) -> None:
    rows = pd.DataFrame(
        {
            "id": ["1", "2", "3", "4", "Total amount funded in policy code 1: 123"],
            "loan_amnt": [1000.0, 2000.0, 3000.0, 4000.0, None],
            "term": [" 36 months"] * 4 + [None],
            "issue_d": ["Jan-2012", "Feb-2012", "Mar-2012", "Apr-2012", None],
            "loan_status": ["Fully Paid"] * 4 + [None],
            "mths_since_last_delinq": [None, None, 5.0, None, None],  # all-NaN first chunk
            "revol_util": [10.0, 20.0, "x", 40.0, None],
        }
    )
    src, dst = tmp_path / "raw.csv.gz", tmp_path / "raw.parquet"
    _write_gz_csv(rows, src)

    written = convert_raw_to_parquet(src, dst, chunksize=2)
    assert written == 4
    schema = pq.read_schema(dst)
    assert schema.field("id").type == pa.string()
    assert schema.field("term").type == pa.string()
    for col in ["loan_amnt", "mths_since_last_delinq", "revol_util"]:
        assert schema.field(col).type == pa.float64()

    meta = json.loads(meta_path(dst).read_text(encoding="utf-8"))
    assert meta["csv_rows_read"] == 5
    assert meta["non_loan_rows_dropped"] == 1
    assert meta["coerced_to_nan"] == {"revol_util": 1}
    assert convert_raw_to_parquet(src, dst) == 4  # existing file is not rebuilt


def test_build_perimeter_end_to_end(synthetic_raw: pd.DataFrame, tmp_path) -> None:
    src = tmp_path / "raw.csv.gz"
    raw_pq, out_pq = tmp_path / "raw.parquet", tmp_path / "per.parquet"
    log_path = tmp_path / "log.json"
    _write_gz_csv(synthetic_raw, src)
    convert_raw_to_parquet(src, raw_pq, chunksize=500)

    log = build_perimeter(raw_pq, out_pq, log_path)
    df = pd.read_parquet(out_pq)

    assert log["rows_read"] == len(synthetic_raw)
    assert log["rows_final"] == len(df)
    assert sum(s["rows"] for s in log["by_split"].values()) == len(df)
    assert sum(s["rows"] for s in log["by_issue_year"].values()) == len(df)
    assert set(df["split"]) == {"train", "validation", "test"}
    assert df[TARGET].isin([0, 1]).all()
    assert log["by_split"]["test"]["default_rate"] == pytest.approx(
        df.loc[df["split"] == "test", TARGET].mean()
    )
    # rows carry their own values, not someone else's after the positional read
    merged = df.merge(synthetic_raw[["id", "loan_amnt"]], on="id", suffixes=("", "_src"))
    assert len(merged) == len(df)
    assert (merged["loan_amnt"] == merged["loan_amnt_src"]).all()
    assert json.loads(log_path.read_text(encoding="utf-8"))["parquet_bytes"] > 0
    assert "Rows final" in format_summary(log)
