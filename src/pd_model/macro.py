"""Real-time macro data for Part 2 (PREREGISTRATION_v2.md, section 3).

Every macro value attached to a loan must have been public before the loan's
*information date*: the first day of the month before the issue month.

- Revised series (state unemployment, state house prices, payrolls) are read from
  the ALFRED vintage in force at that date: the last vintage published strictly
  before it, and the last observation contained in that vintage. Changes over
  12 months are computed inside the same vintage.
- Market series (Baa - 10-year Treasury spread) are not revised: mean of the last
  full calendar month before the information date.
- Survey expectations (SPF median unemployment forecasts) are never revised: the
  last survey whose news release precedes the information date.

A missing vintage leaves the value missing (with a flag on the loan): nothing is
ever back-filled with revised data or with later observations.

Downloads are cached in ``data/external`` (not versioned) together with a
manifest of sources, download times and SHA-256 hashes. The FRED API key is read
from the ``FRED_API_KEY`` environment variable only and never written anywhere.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from pd_model import config

# --------------------------------------------------------------------------
# Sources and download window
# --------------------------------------------------------------------------
FRED_API_URL = "https://api.stlouisfed.org/fred/"
SPF_BASE_URL = (
    "https://www.philadelphiafed.org/-/media/frbp/assets/surveys-and-data/"
    "survey-of-professional-forecasters"
)
SPF_LEVEL_URL = f"{SPF_BASE_URL}/historical-data/medianlevel.xlsx"
SPF_RELEASE_URL = f"{SPF_BASE_URL}/spf-release-dates.txt"

FRED_DIR: Path = config.EXTERNAL_DIR / "fred"
SPF_DIR: Path = config.EXTERNAL_DIR / "spf"
MANIFEST: Path = config.EXTERNAL_DIR / "manifest.json"
SPF_LEVEL_FILE: Path = SPF_DIR / "medianLevel.xlsx"
SPF_RELEASE_FILE: Path = SPF_DIR / "spf-release-dates.txt"

# Information dates run from 2007-05-01 to 2015-11-01: the windows cover them
# with the 12-month history needed for changes.
REALTIME_START = "2005-01-01"
REALTIME_END = "2015-12-31"
OBSERVATION_START = "2004-01-01"
DAILY_START = "2006-01-01"
FAR_FUTURE = "2200-01-01"  # stands for FRED's open-ended "9999-12-31"
FRED_PAUSE_S = 0.6  # FRED allows 120 requests per minute
FRED_PAGE = {"observations": 100_000, "vintage_dates": 10_000}  # API maxima

PAYEMS = "PAYEMS"
BAA = "BAA10Y"
# Earliest ALFRED vintage of BAA10Y: used only to check that the series is not revised.
BAA_CHECK_VINTAGE = "2014-01-27"

STATES: tuple[str, ...] = (
    "AK", "AL", "AR", "AZ", "CA", "CO", "CT", "DC", "DE", "FL", "GA", "HI", "IA",
    "ID", "IL", "IN", "KS", "KY", "LA", "MA", "MD", "ME", "MI", "MN", "MO", "MS",
    "MT", "NC", "ND", "NE", "NH", "NJ", "NM", "NV", "NY", "OH", "OK", "OR", "PA",
    "RI", "SC", "SD", "TN", "TX", "UT", "VA", "VT", "WA", "WI", "WV", "WY",
)  # fmt: skip

STATE_VARIABLES: tuple[str, ...] = ("state_ur", "state_ur_chg12", "state_hpi_yoy")
STATE_FLAGS: tuple[str, ...] = ("state_ur_missing", "state_hpi_missing")
NATIONAL_VARIABLES: tuple[str, ...] = ("spf_unemp_chg", "baa_spread", "payems_yoy")
ISSUE_MONTH = "issue_month"
INFO_DATE = "info_date"
STATE = "state"


def state_ur_id(state: str) -> str:
    """FRED id of the seasonally adjusted state unemployment rate (BLS LAUS)."""
    return f"{state}UR"


def state_hpi_id(state: str) -> str:
    """FRED id of the FHFA all-transactions house price index of a state."""
    return f"{state}STHPI"


# --------------------------------------------------------------------------
# Information date
# --------------------------------------------------------------------------
def information_date(issue_month: pd.Series) -> pd.Series:
    """First day of the month before the issue month (PREREGISTRATION_v2.md, 3.1)."""
    months = pd.to_datetime(issue_month).dt.to_period("M") - 1
    return months.dt.to_timestamp()


def issue_months() -> pd.DatetimeIndex:
    """All issue months of the perimeter (2007-06 to 2015-12)."""
    return pd.date_range(config.ISSUE_START, config.ISSUE_END, freq="MS")


def latest_before(dates: pd.DatetimeIndex, when: pd.Timestamp) -> pd.Timestamp:
    """Last date of the sorted index ``dates`` strictly before ``when`` (NaT if none)."""
    i = dates.searchsorted(when, side="left")
    return dates[i - 1] if i > 0 else pd.NaT


# --------------------------------------------------------------------------
# Downloads (FRED / ALFRED, Philadelphia Fed) with a local cache
# --------------------------------------------------------------------------
def fred_api_key() -> str:
    """The FRED API key, from the environment only."""
    key = os.environ.get("FRED_API_KEY", "").strip()
    if not key:
        raise RuntimeError(
            "FRED_API_KEY is not set: request a free key on fred.stlouisfed.org and "
            "store it as a user environment variable."
        )
    return key


def _fred_get(endpoint: str, params: dict[str, object]) -> dict:
    """One FRED API call with retries. Error messages never contain the key."""
    query = {**params, "api_key": fred_api_key(), "file_type": "json"}
    for attempt in range(6):
        resp = requests.get(FRED_API_URL + endpoint, params=query, timeout=120)
        time.sleep(FRED_PAUSE_S)
        if resp.status_code == 429 or resp.status_code >= 500:
            time.sleep(10 * (attempt + 1))
            continue
        if resp.status_code != 200:
            try:
                detail = resp.json().get("error_message", "")
            except ValueError:
                detail = ""
            raise RuntimeError(
                f"FRED {endpoint} for {params.get('series_id')}: HTTP {resp.status_code} {detail}"
            )
        return resp.json()
    raise RuntimeError(f"FRED {endpoint} for {params.get('series_id')}: too many retries")


def _fred_paged(endpoint: str, key: str, params: dict[str, object]) -> list[dict]:
    rows: list[dict] = []
    while True:
        page = _fred_get(endpoint, {**params, "limit": FRED_PAGE[key], "offset": len(rows)})
        batch = page.get(key, [])
        rows.extend(batch)
        if not batch or len(rows) >= int(page.get("count", len(rows))):
            return rows


def _clean_observations(rows: list[dict]) -> pd.DataFrame:
    df = pd.DataFrame(rows)
    df["date"] = pd.to_datetime(df["date"])
    df["value"] = pd.to_numeric(df["value"].replace(".", np.nan))
    for col in ("realtime_start", "realtime_end"):
        df[col] = pd.to_datetime(df[col].replace("9999-12-31", FAR_FUTURE))
    return df[["date", "value", "realtime_start", "realtime_end"]]


def fetch_realtime(series_id: str) -> pd.DataFrame:
    """All values of a series with the real-time period in which each was in force."""
    rows = _fred_paged("series/observations", "observations", {
        "series_id": series_id, "realtime_start": REALTIME_START,
        "realtime_end": REALTIME_END, "observation_start": OBSERVATION_START,
    })  # fmt: skip
    return _clean_observations(rows)


def fetch_vintage_dates(series_id: str) -> pd.DataFrame:
    """Dates on which a new vintage of the series was published (ALFRED)."""
    rows = _fred_paged("series/vintagedates", "vintage_dates", {
        "series_id": series_id, "realtime_start": REALTIME_START, "realtime_end": REALTIME_END,
    })  # fmt: skip
    return pd.DataFrame({"vintage_date": pd.to_datetime(pd.Series(rows, dtype="string"))})


def fetch_daily(series_id: str, vintage: str | None = None) -> pd.DataFrame:
    """Daily observations from DAILY_START: today's values, or those of one vintage."""
    params: dict[str, object] = {
        "series_id": series_id, "observation_start": DAILY_START,
        "observation_end": REALTIME_END,
    }  # fmt: skip
    if vintage is not None:
        params["vintage_dates"] = vintage
    rows = _fred_paged("series/observations", "observations", params)
    return _clean_observations(rows)[["date", "value"]]


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _record(path: Path, source: str) -> None:
    """Add a cached file to the manifest (source, download time, hash)."""
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8")) if MANIFEST.exists() else {}
    manifest[path.relative_to(config.EXTERNAL_DIR).as_posix()] = {
        "source": source,
        "downloaded_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "sha256": _sha256(path),
    }
    MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    MANIFEST.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")


def cached_frame(
    path: Path, fetch: Callable[[], pd.DataFrame], source: str, refresh: bool = False
) -> pd.DataFrame:
    """Read ``path`` if cached, otherwise download with ``fetch`` and cache it."""
    if path.exists() and not refresh:
        return pd.read_parquet(path)
    df = fetch()
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, index=False)
    _record(path, source)
    return df


def cached_file(path: Path, url: str, refresh: bool = False) -> Path:
    """Download ``url`` to ``path`` unless it is already cached."""
    if path.exists() and not refresh:
        return path
    resp = requests.get(url, timeout=120)
    resp.raise_for_status()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(resp.content)
    _record(path, url)
    return path


@dataclass(frozen=True)
class RealtimeSeries:
    """A revised series: values with their real-time periods, and vintage dates."""

    series_id: str
    observations: pd.DataFrame
    vintages: pd.DatetimeIndex


def load_realtime(series_id: str, refresh: bool = False) -> RealtimeSeries:
    """Real-time observations and vintage dates of one ALFRED series (cached)."""
    window = f"realtime {REALTIME_START}..{REALTIME_END}"
    obs = cached_frame(
        FRED_DIR / f"{series_id}_realtime.parquet", lambda: fetch_realtime(series_id),
        f"FRED API series/observations series_id={series_id} {window} "
        f"observation_start={OBSERVATION_START}", refresh,
    )  # fmt: skip
    vint = cached_frame(
        FRED_DIR / f"{series_id}_vintages.parquet", lambda: fetch_vintage_dates(series_id),
        f"FRED API series/vintagedates series_id={series_id} {window}", refresh,
    )  # fmt: skip
    vintages = pd.DatetimeIndex(vint["vintage_date"]).sort_values().unique()
    return RealtimeSeries(series_id, obs, vintages)


# --------------------------------------------------------------------------
# Real-time readings
# --------------------------------------------------------------------------
def vintage_snapshot(observations: pd.DataFrame, vintage: pd.Timestamp) -> pd.Series:
    """The series as published in ``vintage``, indexed by observation date."""
    in_force = (observations["realtime_start"] <= vintage) & (
        observations["realtime_end"] >= vintage
    )
    snap = observations.loc[in_force].set_index("date")["value"].dropna().sort_index()
    if snap.index.has_duplicates:
        raise ValueError(f"Two values in force on {vintage.date()} for the same date")
    return snap


def realtime_reading(
    series: RealtimeSeries, info_date: pd.Timestamp, transform: str = "level",
    cache: dict[pd.Timestamp, pd.Series] | None = None,
) -> dict[str, object]:
    """Value known before ``info_date``, with the vintage and observation used.

    ``transform``: ``level`` (last observation), ``diff12`` (change over 12 months)
    or ``pct12`` (% change over 12 months); both changes use the same vintage.
    """
    out: dict[str, object] = {"value": np.nan, "vintage": pd.NaT, "obs": pd.NaT}
    vintage = latest_before(series.vintages, info_date)
    if pd.isna(vintage):
        return out
    if cache is not None and vintage in cache:
        snap = cache[vintage]
    else:
        snap = vintage_snapshot(series.observations, vintage)
        if cache is not None:
            cache[vintage] = snap
    if snap.empty:
        return out
    last = snap.index.max()
    out.update(vintage=vintage, obs=last)
    current = snap[last]
    if transform == "level":
        out["value"] = current
        return out
    prev = snap.get(last - pd.DateOffset(months=12))
    if prev is None or pd.isna(prev):
        return out
    if transform == "diff12":
        out["value"] = current - prev
    elif transform == "pct12":
        out["value"] = 100.0 * (current / prev - 1.0)
    else:
        raise ValueError(f"Unknown transform {transform!r}")
    return out


def monthly_mean_before(daily: pd.DataFrame, info_date: pd.Timestamp) -> dict[str, object]:
    """Mean of the last full calendar month before ``info_date`` (market series)."""
    month = info_date.to_period("M") - 1
    start, end = month.start_time, month.end_time
    sel = daily[(daily["date"] >= start) & (daily["date"] <= end) & daily["value"].notna()]
    sel = sel[sel["date"] < info_date]
    if sel.empty:
        return {"value": np.nan, "month": str(month), "last_obs": pd.NaT}
    return {"value": sel["value"].mean(), "month": str(month), "last_obs": sel["date"].max()}


# --------------------------------------------------------------------------
# Survey of Professional Forecasters
# --------------------------------------------------------------------------
_RELEASE_ROW = re.compile(r"^\s*(?:(\d{4})\s+)?Q([1-4])\s+(\S+)(?:\s+(\S+))?")


def parse_spf_release_dates(text: str) -> pd.DataFrame:
    """Survey quarter and news release date from the Philadelphia Fed text file."""
    rows, year = [], None
    for line in text.splitlines():
        m = _RELEASE_ROW.match(line)
        if not m:
            continue
        year = int(m.group(1)) if m.group(1) else year
        release = (m.group(4) or "").strip("*")
        if year is None or not release:
            continue
        rows.append({
            "survey_year": year, "survey_quarter": int(m.group(2)),
            "release_date": pd.to_datetime(release, format="%m/%d/%y"),
        })  # fmt: skip
    return pd.DataFrame(rows)


def load_spf_unemp(path: Path) -> pd.DataFrame:
    """Median SPF forecasts of the unemployment rate: current quarter and 4 quarters on."""
    df = pd.read_excel(path, sheet_name="UNEMP")
    return pd.DataFrame({
        "survey_year": df["YEAR"].astype(int), "survey_quarter": df["QUARTER"].astype(int),
        "unemp2": pd.to_numeric(df["UNEMP2"], errors="coerce"),
        "unemp6": pd.to_numeric(df["UNEMP6"], errors="coerce"),
    })  # fmt: skip


def spf_table(level_path: Path, release_path: Path) -> pd.DataFrame:
    """SPF surveys with release date and expected change in unemployment (UNEMP6 - UNEMP2)."""
    releases = parse_spf_release_dates(release_path.read_text(encoding="utf-8", errors="replace"))
    spf = load_spf_unemp(level_path).merge(releases, on=["survey_year", "survey_quarter"])
    spf["spf_unemp_chg"] = spf["unemp6"] - spf["unemp2"]
    return spf.dropna(subset=["release_date"]).sort_values("release_date").reset_index(drop=True)


def spf_reading(spf: pd.DataFrame, info_date: pd.Timestamp) -> dict[str, object]:
    """Last SPF survey released strictly before ``info_date``."""
    known = spf[spf["release_date"] < info_date]
    if known.empty:
        return {"value": np.nan, "survey": None, "release": pd.NaT}
    row = known.iloc[-1]
    return {
        "value": row["spf_unemp_chg"], "release": row["release_date"],
        "survey": f"{row['survey_year']}Q{row['survey_quarter']}",
    }  # fmt: skip


# --------------------------------------------------------------------------
# Monthly tables
# --------------------------------------------------------------------------
def _month_frame(months: pd.DatetimeIndex) -> pd.DataFrame:
    frame = pd.DataFrame({ISSUE_MONTH: months})
    frame[INFO_DATE] = information_date(frame[ISSUE_MONTH])
    return frame


def build_state_table(
    unemployment: dict[str, RealtimeSeries], house_prices: dict[str, RealtimeSeries],
    months: pd.DatetimeIndex,
) -> pd.DataFrame:
    """One row per (issue month, state) with the state variables and their provenance."""
    rows = []
    for state in sorted(unemployment):
        ur_cache: dict[pd.Timestamp, pd.Series] = {}
        hpi_cache: dict[pd.Timestamp, pd.Series] = {}
        for month, info in _month_frame(months).itertuples(index=False):
            ur = realtime_reading(unemployment[state], info, "level", ur_cache)
            chg = realtime_reading(unemployment[state], info, "diff12", ur_cache)
            hpi = realtime_reading(house_prices[state], info, "pct12", hpi_cache)
            rows.append({
                ISSUE_MONTH: month, INFO_DATE: info, STATE: state,
                "state_ur": ur["value"], "state_ur_chg12": chg["value"],
                "ur_vintage": ur["vintage"], "ur_obs": ur["obs"],
                "state_hpi_yoy": hpi["value"],
                "hpi_vintage": hpi["vintage"], "hpi_obs": hpi["obs"],
            })  # fmt: skip
    return pd.DataFrame(rows)


def build_national_table(
    spf: pd.DataFrame, baa_daily: pd.DataFrame, payems: RealtimeSeries,
    months: pd.DatetimeIndex,
) -> pd.DataFrame:
    """One row per issue month with the national variables and their provenance."""
    rows, cache = [], {}
    for month, info in _month_frame(months).itertuples(index=False):
        s = spf_reading(spf, info)
        b = monthly_mean_before(baa_daily, info)
        p = realtime_reading(payems, info, "pct12", cache)
        rows.append({
            ISSUE_MONTH: month, INFO_DATE: info,
            "spf_unemp_chg": s["value"], "spf_survey": s["survey"], "spf_release": s["release"],
            "baa_spread": b["value"], "baa_month": b["month"], "baa_last_obs": b["last_obs"],
            "payems_yoy": p["value"], "payems_vintage": p["vintage"], "payems_obs": p["obs"],
        })  # fmt: skip
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------
# Look-ahead checks (one rule per variable)
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class LookaheadRule:
    """Provenance columns of a variable.

    ``published`` is the date the value became public (vintage, survey release or
    last market quote): it must precede the information date. ``period`` is the
    start of the observed period and ``period_months`` its length: the period
    must be over by the information date (and, for a vintage, by the vintage).
    """

    variable: str
    published: str
    period: str | None = None
    period_months: int = 0


STATE_RULES: tuple[LookaheadRule, ...] = (
    LookaheadRule("state_ur", "ur_vintage", "ur_obs", 1),
    LookaheadRule("state_ur_chg12", "ur_vintage", "ur_obs", 1),
    LookaheadRule("state_hpi_yoy", "hpi_vintage", "hpi_obs", 3),
)
NATIONAL_RULES: tuple[LookaheadRule, ...] = (
    LookaheadRule("spf_unemp_chg", "spf_release"),
    LookaheadRule("baa_spread", "baa_last_obs"),
    LookaheadRule("payems_yoy", "payems_vintage", "payems_obs", 1),
)


def lookahead_violations(table: pd.DataFrame, rule: LookaheadRule) -> pd.DataFrame:
    """Rows where a value of ``rule.variable`` was not public before the information date."""
    has_value = table[rule.variable].notna()
    published = pd.to_datetime(table[rule.published])
    bad = has_value & (published.isna() | (published >= table[INFO_DATE]))
    if rule.period is not None and rule.period_months > 0:
        period_end = pd.to_datetime(table[rule.period]) + pd.DateOffset(months=rule.period_months)
        bad |= has_value & (period_end.isna() | (period_end > table[INFO_DATE]))
        bad |= has_value & (period_end > published)
    return table.loc[bad]


def check_no_lookahead(state: pd.DataFrame, national: pd.DataFrame) -> dict[str, int]:
    """Number of look-ahead violations per variable (all must be zero)."""
    counts = {r.variable: len(lookahead_violations(state, r)) for r in STATE_RULES}
    counts |= {r.variable: len(lookahead_violations(national, r)) for r in NATIONAL_RULES}
    return counts


# --------------------------------------------------------------------------
# Join with loans, coverage, revision check
# --------------------------------------------------------------------------
def attach_macro(loans: pd.DataFrame, state: pd.DataFrame, national: pd.DataFrame) -> pd.DataFrame:
    """Macro columns aligned with ``loans`` (same index); ``addr_state`` is only the key.

    Adds ``state_ur_missing`` and ``state_hpi_missing`` flags. ``addr_state`` itself
    is not returned, so it cannot become a feature by accident.
    """
    keys = pd.DataFrame({
        ISSUE_MONTH: pd.to_datetime(loans[config.DATE_COL]).dt.to_period("M").dt.to_timestamp(),
        STATE: loans["addr_state"].astype("string").to_numpy(),
    })  # fmt: skip
    st = state[[ISSUE_MONTH, STATE, *STATE_VARIABLES]].astype({STATE: "string"})
    nat = national[[ISSUE_MONTH, *NATIONAL_VARIABLES]]
    if st.duplicated([ISSUE_MONTH, STATE]).any() or nat.duplicated(ISSUE_MONTH).any():
        raise ValueError("Macro tables must have one row per key")
    # Left merges keep the order of the loans.
    out = keys.merge(st, on=[ISSUE_MONTH, STATE], how="left")
    out = out.merge(nat, on=ISSUE_MONTH, how="left")
    out.index = loans.index
    out["state_ur_missing"] = out["state_ur"].isna().astype("int8")
    out["state_hpi_missing"] = out["state_hpi_yoy"].isna().astype("int8")
    return out[[*STATE_VARIABLES, *STATE_FLAGS, *NATIONAL_VARIABLES]]


def coverage_by_year(loans: pd.DataFrame, macro: pd.DataFrame) -> pd.DataFrame:
    """Loans per issue year and share of loans with each macro variable available."""
    year = pd.to_datetime(loans[config.DATE_COL]).dt.year.rename("issue_year")
    avail = macro[[*STATE_VARIABLES, *NATIONAL_VARIABLES]].notna()
    table = avail.groupby(year).mean()
    table.insert(0, "loans", year.value_counts().sort_index())
    total = avail.mean().to_frame("all").T
    total.insert(0, "loans", len(loans))
    return pd.concat([table, total.rename(index={"all": "2007-2015"})])


def revision_check(current: pd.DataFrame, vintage: pd.DataFrame) -> dict[str, float]:
    """Compare today's daily values with an old vintage on their common dates."""
    both = current.merge(vintage, on="date", suffixes=("_now", "_then")).dropna()
    diff = (both["value_now"] - both["value_then"]).abs()
    return {
        "common_days": int(len(both)),
        "max_abs_diff": float(diff.max()) if len(both) else float("nan"),
        "days_different": int((diff > 1e-9).sum()),
    }


def _months_between(later: pd.Series, earlier: pd.Series) -> pd.Series:
    return (later.dt.year - earlier.dt.year) * 12 + (later.dt.month - earlier.dt.month)


def staleness_table(state: pd.DataFrame, national: pd.DataFrame) -> pd.DataFrame:
    """How old the values are at the information date (rows with a value only).

    ``days_since_publication``: information date minus vintage / release / last quote.
    ``months_since_period``: information date minus start of the observed period.
    """
    rows = []
    for table, rules in ((state, STATE_RULES), (national, NATIONAL_RULES)):
        for rule in rules:
            t = table[table[rule.variable].notna()]
            pub = (t[INFO_DATE] - pd.to_datetime(t[rule.published])).dt.days
            row = {"variable": rule.variable, "rows": len(t),
                   "days_since_publication_median": int(pub.median()),
                   "days_since_publication_max": int(pub.max())}
            if rule.period is not None:
                lag = _months_between(t[INFO_DATE], pd.to_datetime(t[rule.period]))
                row |= {"months_since_period_min": int(lag.min()),
                        "months_since_period_max": int(lag.max())}
            rows.append(row)
    out = pd.DataFrame(rows)
    for col in ("months_since_period_min", "months_since_period_max"):
        out[col] = out[col].astype("Int64")
    return out


# --------------------------------------------------------------------------
# Pipeline
# --------------------------------------------------------------------------
def download_all(refresh: bool = False) -> dict[str, object]:
    """Download (or read from cache) every series used in Part 2."""
    unemployment = {s: load_realtime(state_ur_id(s), refresh) for s in STATES}
    house_prices = {s: load_realtime(state_hpi_id(s), refresh) for s in STATES}
    payems = load_realtime(PAYEMS, refresh)
    baa_now = cached_frame(
        FRED_DIR / f"{BAA}_daily.parquet", lambda: fetch_daily(BAA),
        f"FRED API series/observations series_id={BAA} from {DAILY_START} (current values)",
        refresh,
    )  # fmt: skip
    baa_then = cached_frame(
        FRED_DIR / f"{BAA}_vintage_{BAA_CHECK_VINTAGE}.parquet",
        lambda: fetch_daily(BAA, BAA_CHECK_VINTAGE),
        f"FRED API series/observations series_id={BAA} vintage_dates={BAA_CHECK_VINTAGE}",
        refresh,
    )  # fmt: skip
    level = cached_file(SPF_LEVEL_FILE, SPF_LEVEL_URL, refresh)
    release = cached_file(SPF_RELEASE_FILE, SPF_RELEASE_URL, refresh)
    return {
        "unemployment": unemployment, "house_prices": house_prices, "payems": payems,
        "baa_now": baa_now, "baa_then": baa_then, "spf": spf_table(level, release),
    }  # fmt: skip


def series_summary(sources: dict[str, object]) -> pd.DataFrame:
    """Vintages available per revised series (first vintage, count)."""
    rows = []
    groups = [("state_ur", sources["unemployment"]), ("state_hpi_yoy", sources["house_prices"])]
    for name, series in groups:
        firsts = pd.Series({s: rs.vintages.min() for s, rs in series.items()})
        counts = pd.Series({s: len(rs.vintages) for s, rs in series.items()})
        rows.append({
            "variable": name, "series": len(series),
            "first_vintage_min": firsts.min().date(), "first_vintage_max": firsts.max().date(),
            "vintages_median": int(counts.median()),
        })  # fmt: skip
    p = sources["payems"]
    rows.append({
        "variable": "payems_yoy", "series": 1, "first_vintage_min": p.vintages.min().date(),
        "first_vintage_max": p.vintages.min().date(), "vintages_median": len(p.vintages),
    })  # fmt: skip
    return pd.DataFrame(rows)


def write_coverage_report(
    path: Path, summary: pd.DataFrame, coverage: pd.DataFrame, missing: pd.Series,
    staleness: pd.DataFrame,
    violations: dict[str, int], baa_check: dict[str, float], spf: pd.DataFrame,
) -> Path:
    """Markdown report of P2-1: sources, vintages, coverage by year, checks."""
    from pd_model.report import to_markdown

    cov = coverage.copy()
    for col in cov.columns[1:]:
        cov[col] = cov[col].map(lambda v: f"{v:.1%}")
    cov = cov.rename_axis("issue_year").reset_index()
    stale = staleness.astype("object").where(staleness.notna(), "")
    checks = pd.DataFrame({"variable": list(violations), "violations": list(violations.values())})
    spf_used = spf[(spf["release_date"] >= "2007-01-01") & (spf["release_date"] < "2015-11-01")]
    lines = [
        "# P2-1 Dati macro: copertura e controlli",
        "",
        "Generato da `python -m pd_model.macro`. Data di informazione di un prestito emesso nel "
        "mese *m*: primo giorno del mese *m*−1; si usano solo valori pubblicati prima.",
        "",
        "## Vintage delle serie rivedute (ALFRED, finestra 2005–2015)",
        "",
        to_markdown(summary),
        "",
        "## Copertura per anno di emissione (quota di prestiti con il valore)",
        "",
        to_markdown(cov),
        "",
        "Prestiti senza valore (mancante con flag, mai riempito): "
        + ", ".join(f"`{k}` {v:,}" for k, v in missing.items()) + ".",
        "",
        "## Età dei valori alla data di informazione",
        "",
        "Giorni dalla pubblicazione (vintage, rilascio dell'indagine o ultima quotazione) e mesi "
        "dall'inizio del periodo osservato.",
        "",
        to_markdown(stale),
        "",
        "## Controllo di assenza di look-ahead (violazioni per variabile)",
        "",
        "Per ogni valore: pubblicazione strettamente prima della data di informazione, periodo "
        "osservato concluso entro quella data e, per le vintage, entro la data della vintage.",
        "",
        to_markdown(checks),
        "",
        "## Revisioni dello spread BAA10Y",
        "",
        f"Valori giornalieri di oggi confrontati con la vintage ALFRED del {BAA_CHECK_VINTAGE} "
        f"(la prima disponibile): {baa_check['common_days']} giorni in comune, "
        f"{baa_check['days_different']} diversi, differenza massima "
        f"{baa_check['max_abs_diff']:.4f} punti.",
        "",
        "## SPF",
        "",
        f"Indagini usate (rilasciate tra il 2007 e l'ottobre 2015): {len(spf_used)}, dalla "
        f"{spf_used['survey_year'].iloc[0]}Q{spf_used['survey_quarter'].iloc[0]} alla "
        f"{spf_used['survey_year'].iloc[-1]}Q{spf_used['survey_quarter'].iloc[-1]}.",
        "",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def plot_national(national: pd.DataFrame, path: Path) -> Path:
    """The three national variables by issue month (values known at the information date)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from pd_model.report import _style, save_figure

    labels = {
        "spf_unemp_chg": "Expected change in unemployment, 4 quarters (SPF, pp)",
        "baa_spread": "Baa - 10y Treasury spread (pp)",
        "payems_yoy": "Payroll employment, % change over 12 months (real-time)",
    }
    fig, axes = plt.subplots(3, 1, figsize=(8, 7.5), sharex=True)
    for ax, (col, label) in zip(axes, labels.items(), strict=True):
        ax.plot(national[ISSUE_MONTH], national[col], color="#2b6cb0", linewidth=2)
        ax.set_title(label, loc="left", fontsize=10)
        ax.axhline(0, color="grey", linewidth=0.8)
        for split_start in ("2014-01-01", "2015-01-01"):
            ax.axvline(pd.Timestamp(split_start), color="grey", linestyle="--", linewidth=0.8)
        _style(ax)
    axes[0].text(pd.Timestamp("2014-01-15"), axes[0].get_ylim()[1], "validation", va="top",
                 fontsize=8, color="grey")
    axes[0].text(pd.Timestamp("2015-01-15"), axes[0].get_ylim()[1], "test", va="top",
                 fontsize=8, color="grey")
    axes[-1].set_xlabel("Issue month")
    fig.suptitle("After 2010 expected unemployment and the Baa spread move little,\n"
                 "while payroll growth rises slowly", fontsize=11)
    return save_figure(fig, path)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--refresh", action="store_true", help="download again, ignore cache")
    args = parser.parse_args(argv)

    t0 = time.perf_counter()
    sources = download_all(args.refresh)
    months = issue_months()
    state = build_state_table(sources["unemployment"], sources["house_prices"], months)
    national = build_national_table(sources["spf"], sources["baa_now"], sources["payems"], months)

    violations = check_no_lookahead(state, national)
    if any(violations.values()):
        raise RuntimeError(f"Look-ahead violations: {violations}")

    state.to_parquet(config.MACRO_STATE_PARQUET, index=False)
    national.to_parquet(config.MACRO_NATIONAL_PARQUET, index=False)

    # Only issue month and state of the loans are read: no target, no features.
    loans = pd.read_parquet(config.FEATURES_PARQUET, columns=[config.DATE_COL, "addr_state"])
    unknown = set(loans["addr_state"].unique()) - set(STATES)
    if unknown:
        raise RuntimeError(f"States without macro series: {sorted(unknown)}")
    macro = attach_macro(loans, state, national)
    coverage = coverage_by_year(loans, macro)
    baa_check = revision_check(sources["baa_now"], sources["baa_then"])
    report = write_coverage_report(
        config.TABLES_DIR / "p2_macro_coverage.md", series_summary(sources), coverage,
        macro[[*STATE_VARIABLES, *NATIONAL_VARIABLES]].isna().sum(),
        staleness_table(state, national), violations, baa_check, sources["spf"],
    )  # fmt: skip
    figure = plot_national(national, config.FIGURES_DIR / "p2_macro_national.png")
    print(f"Macro tables: {config.MACRO_STATE_PARQUET.name} ({len(state)} rows), "
          f"{config.MACRO_NATIONAL_PARQUET.name} ({len(national)} rows)")
    print(f"Look-ahead violations: {violations}")
    print(f"Report: {report}\nFigure: {figure}\nElapsed: {time.perf_counter() - t0:.0f} s")


if __name__ == "__main__":
    main()
