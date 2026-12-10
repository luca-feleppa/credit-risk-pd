"""Project-wide configuration: paths, split dates, seed and column lists.

Every other module imports its constants from here, so that methodological
choices (perimeter, target definition, out-of-time split, forbidden columns)
are fixed in a single place and documented in PREREGISTRATION.md.
"""

from __future__ import annotations

from pathlib import Path

# --------------------------------------------------------------------------
# Reproducibility
# --------------------------------------------------------------------------
SEED: int = 42

# --------------------------------------------------------------------------
# Paths
# --------------------------------------------------------------------------
ROOT_DIR: Path = Path(__file__).resolve().parents[2]
DATA_DIR: Path = ROOT_DIR / "data"
RAW_DIR: Path = DATA_DIR / "raw"
INTERIM_DIR: Path = DATA_DIR / "interim"
PROCESSED_DIR: Path = DATA_DIR / "processed"
REPORTS_DIR: Path = ROOT_DIR / "reports"
FIGURES_DIR: Path = REPORTS_DIR / "figures"
MODELS_DIR: Path = DATA_DIR / "models"  # fitted models, predictions, metrics (not versioned)

RAW_FILE: Path = RAW_DIR / "accepted_2007_to_2018Q4.csv.gz"
RAW_PARQUET: Path = INTERIM_DIR / "accepted_raw.parquet"
PERIMETER_PARQUET: Path = INTERIM_DIR / "loans_perimeter.parquet"
INGESTION_LOG: Path = INTERIM_DIR / "ingestion_counts.json"
FEATURES_PARQUET: Path = PROCESSED_DIR / "loans_features.parquet"

CSV_CHUNKSIZE: int = 200_000
FIGURE_DPI: int = 150

# --------------------------------------------------------------------------
# Perimeter
# --------------------------------------------------------------------------
TERM_KEEP: str = "36 months"  # raw values carry a leading space (" 36 months")
ISSUE_DATE_FORMAT: str = "%b-%Y"  # e.g. "Dec-2015"
ISSUE_START: str = "2007-06-01"  # inclusive
ISSUE_END: str = "2015-12-31"  # inclusive

# Rows whose status starts with this prefix fall outside the credit policy.
POLICY_EXCLUDED_PREFIX: str = "Does not meet the credit policy"

# --------------------------------------------------------------------------
# Target
# --------------------------------------------------------------------------
TARGET: str = "default"
DEFAULT_STATUSES: tuple[str, ...] = ("Charged Off", "Default")
GOOD_STATUSES: tuple[str, ...] = ("Fully Paid",)
# Any other status (Current, Late (16-30 days), Late (31-120 days),
# In Grace Period, ...) is non-final and excluded.

# --------------------------------------------------------------------------
# Out-of-time split (by issue year)
# --------------------------------------------------------------------------
DATE_COL: str = "issue_d"
SPLIT_COL: str = "split"
SPLIT_YEARS: dict[str, tuple[int, int]] = {
    "train": (2007, 2013),
    "validation": (2014, 2014),
    "test": (2015, 2015),
}

# --------------------------------------------------------------------------
# Columns
# --------------------------------------------------------------------------
# Information not available at origination (payments, recoveries, later
# bureau pulls, hardship/settlement programmes) -> forbidden as features.
LEAKAGE_COLUMNS: tuple[str, ...] = (
    "total_pymnt",
    "total_pymnt_inv",
    "total_rec_prncp",
    "total_rec_int",
    "total_rec_late_fee",
    "recoveries",
    "collection_recovery_fee",
    "last_pymnt_d",
    "last_pymnt_amnt",
    "next_pymnt_d",
    "last_credit_pull_d",
    "last_fico_range_high",
    "last_fico_range_low",
    "out_prncp",
    "out_prncp_inv",
    "pymnt_plan",
    "loan_status",
    "orig_projected_additional_accrued_interest",
    "payment_plan_start_date",
    "deferral_term",
)
LEAKAGE_PREFIXES: tuple[str, ...] = ("hardship_", "settlement_", "debt_settlement")

# Identifiers and free text.
ID_TEXT_COLUMNS: tuple[str, ...] = (
    "id",
    "member_id",
    "url",
    "desc",
    "title",
    "emp_title",
    "zip_code",
)

# Outputs of the lender's own model: excluded from the main model,
# sub_grade is used as benchmark.
LENDER_COLUMNS: tuple[str, ...] = ("grade", "sub_grade", "int_rate")
BENCHMARK_COL: str = "sub_grade"

# Columns read from the raw CSV (everything is read, leakage columns
# included, so that the ingestion log can document them; they are dropped
# in features.py). Explicit dtypes for the text columns that pandas would
# otherwise infer inconsistently across chunks.
RAW_STR_DTYPES: dict[str, str] = {
    "id": "string",
    "member_id": "string",
    "term": "string",
    "grade": "string",
    "sub_grade": "string",
    "emp_title": "string",
    "emp_length": "string",
    "home_ownership": "string",
    "verification_status": "string",
    "issue_d": "string",
    "loan_status": "string",
    "pymnt_plan": "string",
    "url": "string",
    "desc": "string",
    "purpose": "string",
    "title": "string",
    "zip_code": "string",
    "addr_state": "string",
    "earliest_cr_line": "string",
    "initial_list_status": "string",
    "last_pymnt_d": "string",
    "next_pymnt_d": "string",
    "last_credit_pull_d": "string",
    "application_type": "string",
    "verification_status_joint": "string",
    "sec_app_earliest_cr_line": "string",
    "hardship_flag": "string",
    "hardship_type": "string",
    "hardship_reason": "string",
    "hardship_status": "string",
    "hardship_start_date": "string",
    "hardship_end_date": "string",
    "payment_plan_start_date": "string",
    "hardship_loan_status": "string",
    "disbursement_method": "string",
    "debt_settlement_flag": "string",
    "debt_settlement_flag_date": "string",
    "settlement_status": "string",
    "settlement_date": "string",
}

# Features with monotone economic meaning (sign: +1 risk increases with the
# value, -1 risk decreases). Used by the LightGBM monotone constraints.
MONOTONE_CONSTRAINTS: dict[str, int] = {
    "fico_mid": -1,
    "dti": 1,
    "loan_to_income": 1,
    "installment_to_income": 1,
    "revol_util": 1,
    "inq_last_6mths": 1,
}

# Scorecard scaling: 600 points at odds 50:1 (good:bad), PDO = 20.
SCORE_BASE_POINTS: float = 600.0
SCORE_BASE_ODDS: float = 50.0
SCORE_PDO: float = 20.0

# Variable selection thresholds.
IV_MIN: float = 0.02
CORR_MAX: float = 0.7

# Stability thresholds.
PSI_STABLE: float = 0.10
PSI_UNSTABLE: float = 0.25

N_BOOTSTRAP: int = 1_000
