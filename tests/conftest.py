"""Synthetic datasets for the test suite (the real data are never used in tests)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from pd_model.config import SEED, TARGET

N_ROWS = 2_000
MONTH_ABBR = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]

STATUSES = [
    "Fully Paid",
    "Charged Off",
    "Default",
    "Current",
    "Late (31-120 days)",
    "Late (16-30 days)",
    "In Grace Period",
    "Does not meet the credit policy. Status:Fully Paid",
    "Does not meet the credit policy. Status:Charged Off",
]
STATUS_PROBS = [0.55, 0.20, 0.02, 0.10, 0.03, 0.02, 0.02, 0.04, 0.02]
SUB_GRADES = [f"{g}{i}" for g in "ABCDEFG" for i in range(1, 6)]


def _month_year(rng: np.random.Generator, years: np.ndarray) -> list[str]:
    months = rng.integers(0, 12, size=len(years))
    return [f"{MONTH_ABBR[m]}-{y}" for m, y in zip(months, years, strict=True)]


@pytest.fixture
def rng() -> np.random.Generator:
    """Seeded random generator."""
    return np.random.default_rng(SEED)


@pytest.fixture
def synthetic_raw(rng: np.random.Generator) -> pd.DataFrame:
    """Raw-like Lending Club extract: mixed terms, vintages 2006-2017, every status."""
    n = N_ROWS
    fico_low = rng.integers(660, 800, size=n).astype(float)
    annual_inc = rng.lognormal(11, 0.5, size=n)
    annual_inc[:5] = 0.0  # zero income -> ratios must be NaN
    loan_amnt = rng.integers(1, 35, size=n) * 1_000.0
    revol = rng.uniform(0, 100, size=n).round(1)
    mths_delinq = rng.integers(0, 80, size=n).astype(float)
    mths_delinq[rng.random(n) < 0.5] = np.nan
    sub_grade = rng.choice(SUB_GRADES, size=n)
    return pd.DataFrame(
        {
            "id": [str(100_000 + i) for i in range(n)],
            "member_id": pd.Series([pd.NA] * n, dtype="string"),
            "url": [f"https://example.org/loan/{i}" for i in range(n)],
            "emp_title": rng.choice(["teacher", "nurse", "engineer", None], size=n),
            "zip_code": rng.choice(["100xx", "941xx", "606xx"], size=n),
            "desc": None,
            "title": "Debt consolidation",
            "loan_amnt": loan_amnt,
            "term": rng.choice([" 36 months", " 60 months"], size=n, p=[0.75, 0.25]),
            "int_rate": rng.uniform(5, 25, size=n).round(2),
            "installment": loan_amnt / 30.0,
            "grade": [s[0] for s in sub_grade],
            "sub_grade": sub_grade,
            "emp_length": rng.choice(
                ["< 1 year", "1 year", "5 years", "10+ years", "n/a", None], size=n
            ),
            "annual_inc": annual_inc,
            "issue_d": _month_year(rng, rng.integers(2006, 2018, size=n)),
            "loan_status": rng.choice(STATUSES, size=n, p=STATUS_PROBS),
            "dti": rng.uniform(0, 40, size=n).round(2),
            "earliest_cr_line": _month_year(rng, rng.integers(1980, 2005, size=n)),
            "fico_range_low": fico_low,
            "fico_range_high": fico_low + 4,
            "revol_util": [f"{v}%" for v in revol],
            "mths_since_last_delinq": mths_delinq,
            "total_pymnt": rng.uniform(0, 40_000, size=n),
            "recoveries": rng.uniform(0, 1_000, size=n),
            "last_pymnt_d": _month_year(rng, rng.integers(2008, 2019, size=n)),
            "last_fico_range_high": fico_low,
            "out_prncp": 0.0,
            "pymnt_plan": "n",
            "hardship_flag": "N",
            "hardship_amount": np.nan,
            "settlement_status": None,
            "settlement_amount": np.nan,
            "debt_settlement_flag": "N",
            "orig_projected_additional_accrued_interest": np.nan,
        }
    )


@pytest.fixture
def synthetic_loans(rng: np.random.Generator) -> pd.DataFrame:
    """Post-perimeter loans 2007-06..2015-12 whose default depends on the features."""
    n = N_ROWS
    months = pd.date_range("2007-06-01", "2015-12-01", freq="MS")
    issue_d = pd.Series(rng.choice(months, size=n)).sort_values(ignore_index=True)
    fico = rng.normal(700, 30, size=n)
    dti = rng.uniform(0, 40, size=n)
    annual_inc = rng.lognormal(11, 0.5, size=n)
    loan_amnt = rng.integers(1, 35, size=n) * 1_000.0
    logit = -2.0 - 0.03 * (fico - 700) + 0.04 * (dti - 18) + 2.0 * (loan_amnt / annual_inc - 0.2)
    pd_true = 1.0 / (1.0 + np.exp(-logit))
    default = (rng.random(n) < pd_true).astype("int8")
    grade_idx = np.clip((pd_true * 35).astype(int), 0, len(SUB_GRADES) - 1)
    return pd.DataFrame(
        {
            "issue_d": issue_d,
            "fico_mid": fico,
            "dti": dti,
            "annual_inc": annual_inc,
            "loan_amnt": loan_amnt,
            "loan_to_income": loan_amnt / annual_inc,
            "sub_grade": np.array(SUB_GRADES)[grade_idx],
            "loan_status": np.where(default == 1, "Charged Off", "Fully Paid"),
            TARGET: default,
            "issue_year": issue_d.dt.year.astype("int16"),
        }
    )
