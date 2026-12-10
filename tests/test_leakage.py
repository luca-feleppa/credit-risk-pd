"""No information from after origination may reach the features."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from pd_model.config import ID_TEXT_COLUMNS, LEAKAGE_COLUMNS, TARGET
from pd_model.data import apply_perimeter, make_target
from pd_model.features import (
    add_derived_features,
    add_missing_flags,
    build_features,
    drop_leakage,
    forbidden_columns,
)

# Pre-registered minimum list, written out independently of config so that an
# accidental edit of config cannot silently weaken the check.
PREREGISTERED_LEAKAGE = [
    "total_pymnt", "total_pymnt_inv", "total_rec_prncp", "total_rec_int",
    "total_rec_late_fee", "recoveries", "collection_recovery_fee", "last_pymnt_d",
    "last_pymnt_amnt", "next_pymnt_d", "last_credit_pull_d", "last_fico_range_high",
    "last_fico_range_low", "out_prncp", "out_prncp_inv", "pymnt_plan", "loan_status",
    "orig_projected_additional_accrued_interest",
]  # fmt: skip
PREFIXED = [
    "hardship_flag", "hardship_type", "hardship_amount", "hardship_loan_status",
    "settlement_status", "settlement_date", "settlement_amount",
    "debt_settlement_flag", "debt_settlement_flag_date",
]  # fmt: skip
ID_TEXT = ["id", "member_id", "url", "desc", "title", "emp_title", "zip_code"]


def _perimeter_with_target(raw: pd.DataFrame) -> pd.DataFrame:
    kept, _ = apply_perimeter(raw)
    return make_target(kept)


def test_every_forbidden_name_is_caught() -> None:
    names = PREREGISTERED_LEAKAGE + PREFIXED + ID_TEXT
    assert forbidden_columns(names) == names


def test_config_lists_cover_preregistration() -> None:
    assert set(PREREGISTERED_LEAKAGE) <= set(LEAKAGE_COLUMNS)
    assert set(ID_TEXT) <= set(ID_TEXT_COLUMNS)


def test_allowed_columns_are_kept() -> None:
    allowed = ["loan_amnt", "fico_range_low", "dti", "annual_inc", "sub_grade", "issue_d"]
    assert forbidden_columns(allowed) == []


def test_drop_leakage_removes_all(synthetic_raw: pd.DataFrame) -> None:
    out = drop_leakage(_perimeter_with_target(synthetic_raw))
    assert forbidden_columns(out.columns) == []
    assert not set(PREREGISTERED_LEAKAGE + PREFIXED + ID_TEXT) & set(out.columns)
    assert TARGET in out.columns


def test_drop_leakage_requires_target(synthetic_raw: pd.DataFrame) -> None:
    with pytest.raises(ValueError):
        drop_leakage(synthetic_raw)


def test_build_features_output_is_clean(synthetic_raw: pd.DataFrame) -> None:
    out = build_features(_perimeter_with_target(synthetic_raw))
    assert forbidden_columns(out.columns) == []
    for col in ["fico_mid", "credit_history_months", "loan_to_income",
                "installment_to_income", "emp_length_years", "emp_length_missing",
                "mths_since_last_delinq_missing", "sub_grade", TARGET]:  # fmt: skip
        assert col in out.columns
    assert pd.api.types.is_float_dtype(out["revol_util"])


def test_derived_feature_values() -> None:
    df = pd.DataFrame(
        {
            "fico_range_low": [700.0, 660.0],
            "fico_range_high": [704.0, 664.0],
            "earliest_cr_line": ["Jan-2000", "Dec-2010"],
            "issue_d": ["Mar-2001", "Dec-2015"],
            "loan_amnt": [10_000.0, 5_000.0],
            "installment": [300.0, 150.0],
            "annual_inc": [50_000.0, 0.0],
            "revol_util": ["29.7%", None],
            "emp_length": ["< 1 year", "10+ years"],
        }
    )
    out = add_derived_features(df)
    assert out["fico_mid"].tolist() == [702.0, 662.0]
    assert out["credit_history_months"].tolist() == [14.0, 60.0]
    assert out["loan_to_income"].iloc[0] == pytest.approx(0.2)
    assert np.isnan(out["loan_to_income"].iloc[1])  # zero income -> NaN
    assert out["installment_to_income"].iloc[0] == pytest.approx(300 * 12 / 50_000)
    assert out["revol_util"].iloc[0] == pytest.approx(29.7)
    assert np.isnan(out["revol_util"].iloc[1])
    assert out["emp_length_years"].tolist() == [0.0, 10.0]
    assert "emp_length" not in out.columns


def test_emp_length_missing_flag() -> None:
    out = add_derived_features(pd.DataFrame({"emp_length": ["n/a", None, "3 years"]}))
    assert out["emp_length_missing"].tolist() == [1, 1, 0]
    assert out["emp_length_years"].iloc[2] == 3.0


def test_missing_flags_do_not_impute() -> None:
    df = pd.DataFrame({"mths_since_last_delinq": [np.nan, 12.0], "mo_sin_rcnt_tl": [3.0, 4.0]})
    out = add_missing_flags(df)
    assert out["mths_since_last_delinq_missing"].tolist() == [1, 0]
    assert out["mo_sin_rcnt_tl_missing"].tolist() == [0, 0]
    assert np.isnan(out["mths_since_last_delinq"].iloc[0])
