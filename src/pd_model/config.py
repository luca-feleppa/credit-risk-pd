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
EXTERNAL_DIR: Path = DATA_DIR / "external"  # cached macro downloads (Part 2, not versioned)
TABLES_DIR: Path = REPORTS_DIR / "tables"

RAW_FILE: Path = RAW_DIR / "accepted_2007_to_2018Q4.csv.gz"
RAW_PARQUET: Path = INTERIM_DIR / "accepted_raw.parquet"
PERIMETER_PARQUET: Path = INTERIM_DIR / "loans_perimeter.parquet"
INGESTION_LOG: Path = INTERIM_DIR / "ingestion_counts.json"
FEATURES_PARQUET: Path = PROCESSED_DIR / "loans_features.parquet"
MACRO_STATE_PARQUET: Path = PROCESSED_DIR / "macro_state.parquet"
MACRO_NATIONAL_PARQUET: Path = PROCESSED_DIR / "macro_national.parquet"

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

# --------------------------------------------------------------------------
# Feature decisions approved after the EDA (PREREGISTRATION.md, section 6.1)
# --------------------------------------------------------------------------
# Variables introduced in December 2015: absent from train and validation (E3).
DEC2015_COLUMNS: tuple[str, ...] = (
    "open_acc_6m", "open_act_il", "open_il_12m", "open_il_24m", "mths_since_rcnt_il",
    "total_bal_il", "il_util", "open_rv_12m", "open_rv_24m", "max_bal_bc", "all_util",
    "inq_fi", "total_cu_tl", "inq_last_12m",
)  # fmt: skip

# Raw columns replaced by derived features (their derived missing flags are kept).
REPLACED_RAW_COLUMNS: tuple[str, ...] = (
    "fico_range_low", "fico_range_high", "earliest_cr_line", "emp_length",
)  # fmt: skip

# Never used as model features; the columns stay in the data (addr_state is
# needed later for the join with state-level macro data).
EXCLUDED_FEATURES: tuple[str, ...] = (
    # E1 constant or empty
    "term", "policy_code", "disbursement_method", "revol_bal_joint",
    # E2 joint applications (all in the test year)
    "application_type", "annual_inc_joint", "dti_joint", "verification_status_joint",
    # E3 introduced in December 2015
    *DEC2015_COLUMNS,
    # E4 proxies of the lender's interest rate (deviation D1)
    "installment", "installment_to_income",
    # E5 redundant with loan_amnt / investor demand
    "funded_amnt", "funded_amnt_inv",
    # E6 funding channel, E7 lender decision, E8 no signal, E9 low IV
    "initial_list_status", "verification_status", "num_tl_120dpd_2m", "addr_state",
    # raw columns replaced by derived features
    *REPLACED_RAW_COLUMNS,
)  # fmt: skip
EXCLUDED_FEATURE_PREFIXES: tuple[str, ...] = ("sec_app_",)

# B1: month from which each bureau variable introduced in 2012 is collected
# (first month with a steady missing share; reports/tables/eda_missing_availability.md).
# A missing value on a loan issued before that month is "not collected".
COLLECTION_START: dict[str, str] = {
    **dict.fromkeys(
        ("acc_open_past_24mths", "bc_open_to_buy", "bc_util", "mort_acc",
         "mths_since_recent_bc", "mths_since_recent_inq", "percent_bc_gt_75",
         "total_bal_ex_mort", "total_bc_limit"),
        "2012-04-01",
    ),
    **dict.fromkeys(("num_bc_sats", "num_sats"), "2012-06-01"),
    "mths_since_recent_revol_delinq": "2012-08-01",
    **dict.fromkeys(
        ("avg_cur_bal", "mo_sin_old_il_acct", "mo_sin_old_rev_tl_op", "mo_sin_rcnt_rev_tl_op",
         "mo_sin_rcnt_tl", "mths_since_recent_bc_dlq", "num_accts_ever_120_pd",
         "num_actv_bc_tl", "num_actv_rev_tl", "num_bc_tl", "num_il_tl", "num_op_rev_tl",
         "num_rev_accts", "num_rev_tl_bal_gt_0", "num_tl_120dpd_2m", "num_tl_30dpd",
         "num_tl_90g_dpd_24m", "num_tl_op_past_12m", "pct_tl_nvr_dlq", "tot_coll_amt",
         "tot_cur_bal", "tot_hi_cred_lim", "total_il_high_credit_limit", "total_rev_hi_lim"),
        "2012-09-01",
    ),
    "mths_since_last_major_derog": "2012-11-01",
}  # fmt: skip
NOT_COLLECTED_PREFIX: str = "not_collected_"
# Special code used by the scorecard for "not collected" (outside every valid range).
NOT_COLLECTED_CODE: float = -999.0

# Structural missing values ("event never happened / no such account"): flagged, never imputed.
STRUCTURAL_MISSING_PREFIXES: tuple[str, ...] = ("mths_since_", "mo_sin_")
STRUCTURAL_MISSING_COLUMNS: tuple[str, ...] = ("bc_util", "bc_open_to_buy", "percent_bc_gt_75")
MISSING_FLAG_SUFFIX: str = "_missing"

# Transformations T1, T2, T4.
HOME_OWNERSHIP_OTHER: tuple[str, ...] = ("OTHER", "NONE", "ANY")
PURPOSE_TO_OTHER: tuple[str, ...] = ("educational", "renewable_energy", "wedding")
DTI_SENTINEL: float = 999.0

# B2 sensitivity (deviation D2): train restricted to loans issued from this date.
B2_TRAIN_START: str = "2012-09-01"

# Expected economic direction of each variable (+1: risk increases with the
# value, -1: risk decreases). A scorecard variable whose observed binning trend
# contradicts it is dropped (PREREGISTRATION.md, section 7.1).
EXPECTED_DIRECTION: dict[str, int] = {
    "fico_mid": -1, "annual_inc": -1, "loan_to_income": 1, "dti": 1, "revol_util": 1,
    "inq_last_6mths": 1, "credit_history_months": -1, "emp_length_years": -1,
    "delinq_2yrs": 1, "pub_rec": 1, "pub_rec_bankruptcies": 1, "tax_liens": 1,
    "collections_12_mths_ex_med": 1, "chargeoff_within_12_mths": 1, "acc_now_delinq": 1,
    "mths_since_last_delinq": -1, "mths_since_last_record": -1,
    "mths_since_last_major_derog": -1, "mths_since_recent_revol_delinq": -1,
    "mths_since_recent_bc_dlq": -1, "mths_since_recent_inq": -1, "mths_since_recent_bc": -1,
    "mo_sin_rcnt_tl": -1, "mo_sin_rcnt_rev_tl_op": -1, "mo_sin_old_rev_tl_op": -1,
    "mo_sin_old_il_acct": -1, "bc_open_to_buy": -1, "total_bc_limit": -1,
    "tot_hi_cred_lim": -1, "total_rev_hi_lim": -1, "avg_cur_bal": -1, "tot_cur_bal": -1,
    "mort_acc": -1, "bc_util": 1, "percent_bc_gt_75": 1, "acc_open_past_24mths": 1,
    "num_tl_op_past_12m": 1, "pct_tl_nvr_dlq": -1, "num_accts_ever_120_pd": 1,
    "num_tl_90g_dpd_24m": 1, "num_tl_30dpd": 1, "tot_coll_amt": 1,
}  # fmt: skip

# LightGBM tuning grid on the validation set (PREREGISTRATION.md, section 7.1).
GBM_GRID: dict[str, tuple] = {"num_leaves": (15, 31, 63), "min_child_samples": (200, 1000)}
GBM_LEARNING_RATE: float = 0.03
GBM_EARLY_STOPPING: int = 100

# Calibration method chosen by 5-fold CV Brier on the validation set.
CALIBRATION_METHODS: tuple[str, ...] = ("isotonic", "sigmoid")
CALIBRATION_CV_FOLDS: int = 5

# Main model: higher validation Gini; scorecard if the gap is below this.
MAIN_MODEL_TIE: float = 0.01

# Features with monotone economic meaning (sign: +1 risk increases with the
# value, -1 risk decreases). Used by the LightGBM monotone constraints.
MONOTONE_CONSTRAINTS: dict[str, int] = {
    "fico_mid": -1,
    "dti": 1,
    "loan_to_income": 1,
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

# --------------------------------------------------------------------------
# Test evaluation (milestone 5)
# --------------------------------------------------------------------------
# Main model declared at the end of milestone 4 (PREREGISTRATION.md, section 7).
MAIN_MODEL: str = "gbm"
# SHA-256 of the frozen artifacts, written by ``python -m pd_model.freeze``
# and checked by ``python -m pd_model.evaluate --final``.
FREEZE_FILE: Path = REPORTS_DIR / "prereg_freeze.json"
FROZEN_ARTIFACTS: tuple[Path, ...] = (
    MODELS_DIR / "benchmark.joblib",
    MODELS_DIR / "scorecard.joblib",
    MODELS_DIR / "gbm.joblib",
    FEATURES_PARQUET,
)
# Written by the final evaluation; its presence blocks a second run on the test set.
FINAL_MARKER: Path = MODELS_DIR / "final_evaluation_done.json"

# --------------------------------------------------------------------------
# Part 2, stage A (PREREGISTRATION_v2.md, section 4 and addendum A)
# --------------------------------------------------------------------------
P2_MODELS_DIR: Path = MODELS_DIR / "p2"

# Expected sign of the state macro variables (section 3.3), used as LightGBM
# monotone constraints; the deviations of addendum A.4 keep the same sign.
MACRO_MONOTONE_CONSTRAINTS: dict[str, int] = {
    "state_ur": 1, "state_ur_chg12": 1, "state_hpi_yoy": -1,
    "state_ur_dev": 1, "state_ur_chg12_dev": 1, "state_hpi_yoy_dev": -1,
}  # fmt: skip

# Discard rule (addendum A.3): estimated training time above this -> remedies, then discard.
TIME_BUDGET_HOURS: float = 8.0

# Neural networks (section 4.3, addendum A.5).
NN_BATCH_SIZE: int = 1024
NN_PREDICT_BATCH: int = 8192
NN_QUANTILES: int = 1000
TABM_K: int = 32
TABM_GRID: dict[str, tuple] = {"n_blocks": (2, 3), "d_block": (256, 512)}
TABM_LR: float = 1e-3
TABM_WEIGHT_DECAY: float = 1e-4
TABM_MAX_EPOCHS: int = 100
TABM_PATIENCE: int = 10
FTT_MAX_EPOCHS: int = 50
FTT_PATIENCE: int = 5

# TabPFN (section 4.4, addendum A.5).
TABPFN_CONTEXT: int = 10_000
TABPFN_EVAL: int = 50_000
TABPFN_EVAL_FALLBACK: int = 20_000
TABPFN_TRAIN_EVAL: int = 10_000
TABPFN_PILOT: int = 1_000
# Rows per predict_proba call (addendum C): 1,000 unless the bitwise check allows 10,000
# (environment variable PD_TABPFN_PREDICT_BATCH). Each call re-encodes the context.
TABPFN_PREDICT_BATCH: int = 1_000
TABPFN_PREDICT_BATCH_LARGE: int = 10_000
TABPFN_BATCH_CHECK_ROWS: int = 2_000
