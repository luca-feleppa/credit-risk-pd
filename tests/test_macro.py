"""Real-time macro data: information date, vintages, no look-ahead (synthetic data, no network)."""

from __future__ import annotations

import os
import subprocess

import numpy as np
import pandas as pd
import pytest

from pd_model import config, macro

T = pd.Timestamp


def _realtime(rows: list[tuple[str, float, str, str]]) -> pd.DataFrame:
    """(observation date, value, realtime_start, realtime_end) -> FRED-like frame."""
    df = pd.DataFrame(rows, columns=["date", "value", "realtime_start", "realtime_end"])
    for col in ("date", "realtime_start", "realtime_end"):
        df[col] = pd.to_datetime(df[col])
    return df


@pytest.fixture
def monthly_series() -> macro.RealtimeSeries:
    """Monthly series with two vintages: 2012-03-09 and 2012-04-06 (which revises Feb)."""
    rows = [(f"2011-{m:02d}-01", 5.0, "2012-03-09", macro.FAR_FUTURE) for m in range(1, 13)]
    rows += [
        ("2012-01-01", 6.0, "2012-03-09", macro.FAR_FUTURE),
        ("2012-02-01", 7.0, "2012-03-09", "2012-04-05"),  # first release of Feb
        ("2012-02-01", 7.5, "2012-04-06", macro.FAR_FUTURE),  # revised Feb
        ("2012-03-01", 8.0, "2012-04-06", macro.FAR_FUTURE),  # March, first published in April
    ]
    vintages = pd.DatetimeIndex([T("2012-03-09"), T("2012-04-06")])
    return macro.RealtimeSeries("TEST", _realtime(rows), vintages)


@pytest.fixture
def quarterly_series() -> macro.RealtimeSeries:
    """Quarterly index (house prices): 2011Q1-2012Q1 published on 2012-04-20."""
    dates = ["2011-01-01", "2011-04-01", "2011-07-01", "2011-10-01", "2012-01-01"]
    rows = [(d, 100.0 + i, "2012-04-20", macro.FAR_FUTURE) for i, d in enumerate(dates)]
    return macro.RealtimeSeries("TESTQ", _realtime(rows), pd.DatetimeIndex([T("2012-04-20")]))


# --------------------------------------------------------------------------
# Information date and vintage choice
# --------------------------------------------------------------------------
def test_information_date_is_first_day_of_previous_month():
    issue = pd.Series(pd.to_datetime(["2012-03-01", "2013-01-01", "2015-12-01"]))
    got = macro.information_date(issue)
    assert list(got) == [T("2012-02-01"), T("2012-12-01"), T("2015-11-01")]


def test_issue_months_cover_the_perimeter():
    months = macro.issue_months()
    assert months[0] == T("2007-06-01") and months[-1] == T("2015-12-01")
    assert len(months) == 103


def test_latest_before_is_strict():
    dates = pd.DatetimeIndex([T("2012-01-10"), T("2012-02-01"), T("2012-03-05")])
    # A vintage published on the information date itself is not used.
    assert macro.latest_before(dates, T("2012-02-01")) == T("2012-01-10")
    assert macro.latest_before(dates, T("2012-02-02")) == T("2012-02-01")
    assert pd.isna(macro.latest_before(dates, T("2012-01-10")))


# --------------------------------------------------------------------------
# Real-time readings
# --------------------------------------------------------------------------
def test_reading_uses_the_vintage_in_force_not_the_revision(monthly_series):
    got = macro.realtime_reading(monthly_series, T("2012-04-01"))
    # On 2012-04-01 only the March vintage exists: Feb = 7.0 (first release), no March value.
    assert got["value"] == 7.0
    assert got["vintage"] == T("2012-03-09")
    assert got["obs"] == T("2012-02-01")


def test_reading_after_revision_uses_the_new_vintage(monthly_series):
    got = macro.realtime_reading(monthly_series, T("2012-05-01"))
    assert got["value"] == 8.0 and got["obs"] == T("2012-03-01")
    assert got["vintage"] == T("2012-04-06")


def test_changes_are_computed_inside_one_vintage(monthly_series):
    diff = macro.realtime_reading(monthly_series, T("2012-04-01"), "diff12")
    pct = macro.realtime_reading(monthly_series, T("2012-04-01"), "pct12")
    assert diff["value"] == pytest.approx(7.0 - 5.0)
    assert pct["value"] == pytest.approx(100 * (7.0 / 5.0 - 1))


def test_quarterly_change_uses_same_quarter_a_year_earlier(quarterly_series):
    got = macro.realtime_reading(quarterly_series, T("2012-06-01"), "pct12")
    assert got["obs"] == T("2012-01-01")
    assert got["value"] == pytest.approx(100 * (104.0 / 100.0 - 1))


def test_no_vintage_means_missing_never_backfilled(monthly_series):
    got = macro.realtime_reading(monthly_series, T("2012-03-01"))
    assert np.isnan(got["value"]) and pd.isna(got["vintage"]) and pd.isna(got["obs"])


def test_missing_history_for_change_gives_missing(monthly_series):
    short = macro.RealtimeSeries(
        "SHORT", monthly_series.observations.query("date >= '2012-01-01'"),
        monthly_series.vintages,
    )
    assert np.isnan(macro.realtime_reading(short, T("2012-05-01"), "diff12")["value"])


def test_snapshot_rejects_two_values_in_force():
    bad = _realtime([("2012-01-01", 1.0, "2012-02-01", macro.FAR_FUTURE),
                     ("2012-01-01", 2.0, "2012-02-01", macro.FAR_FUTURE)])
    with pytest.raises(ValueError):
        macro.vintage_snapshot(bad, T("2012-03-01"))


def test_market_mean_uses_last_full_month_before_information_date():
    days = pd.date_range("2012-01-01", "2012-03-31", freq="D")
    daily = pd.DataFrame({"date": days, "value": np.where(days.month == 1, 1.0, 9.0)})
    daily.loc[daily["date"] == T("2012-01-16"), "value"] = np.nan  # holiday
    got = macro.monthly_mean_before(daily, T("2012-02-01"))
    assert got["value"] == 1.0 and got["month"] == "2012-01"
    assert got["last_obs"] == T("2012-01-31")


# --------------------------------------------------------------------------
# SPF
# --------------------------------------------------------------------------
RELEASE_TEXT = """Deadline and Release Dates for the Survey of Professional Forecasters

Survey         True Deadline Date       News Release Date

2013 Q1             2/11/13             2/15/13
     Q2             5/7/13              5/10/13
     Q3\t            8/12/13\t\t8/16/13
     Q4             11/18/13**          11/25/13**
1990 Q3             8/23/90
"""


def test_parse_spf_release_dates():
    got = macro.parse_spf_release_dates(RELEASE_TEXT)
    assert list(got["survey_quarter"]) == [1, 2, 3, 4]
    assert set(got["survey_year"]) == {2013}
    assert got["release_date"].iloc[3] == T("2013-11-25")  # footnote markers removed


def test_spf_reading_uses_last_survey_released_before():
    spf = pd.DataFrame({
        "survey_year": [2013, 2013], "survey_quarter": [1, 2],
        "release_date": [T("2013-02-15"), T("2013-05-10")], "spf_unemp_chg": [-0.3, -0.5],
    })  # fmt: skip
    assert macro.spf_reading(spf, T("2013-05-10"))["value"] == -0.3  # same day: not yet known
    assert macro.spf_reading(spf, T("2013-06-01"))["survey"] == "2013Q2"
    assert np.isnan(macro.spf_reading(spf, T("2013-01-01"))["value"])


# --------------------------------------------------------------------------
# Look-ahead checks: one planted violation per variable
# --------------------------------------------------------------------------
def _clean_tables(monthly_series, quarterly_series) -> tuple[pd.DataFrame, pd.DataFrame]:
    months = pd.DatetimeIndex([T("2012-06-01"), T("2012-07-01")])
    state = macro.build_state_table({"CA": monthly_series}, {"CA": quarterly_series}, months)
    spf = pd.DataFrame({
        "survey_year": [2012], "survey_quarter": [1], "release_date": [T("2012-02-10")],
        "spf_unemp_chg": [0.1],
    })  # fmt: skip
    days = pd.date_range("2012-01-01", "2012-07-31", freq="D")
    daily = pd.DataFrame({"date": days, "value": 3.0})
    national = macro.build_national_table(spf, daily, monthly_series, months)
    return state, national


def test_clean_tables_have_no_violations(monthly_series, quarterly_series):
    state, national = _clean_tables(monthly_series, quarterly_series)
    assert state[list(macro.STATE_VARIABLES)].notna().all().all()
    assert national[list(macro.NATIONAL_VARIABLES)].notna().all().all()
    assert set(macro.check_no_lookahead(state, national).values()) == {0}


ALL_RULES = macro.STATE_RULES + macro.NATIONAL_RULES


@pytest.mark.parametrize("rule", ALL_RULES, ids=lambda r: r.variable)
def test_planted_future_publication_is_caught(monthly_series, quarterly_series, rule):
    state, national = _clean_tables(monthly_series, quarterly_series)
    table = state if rule in macro.STATE_RULES else national
    table.loc[0, rule.published] = table.loc[0, macro.INFO_DATE]  # published on the date itself
    assert macro.check_no_lookahead(state, national)[rule.variable] == 1


@pytest.mark.parametrize("rule", [r for r in ALL_RULES if r.period_months],
                         ids=lambda r: r.variable)
def test_planted_unfinished_period_is_caught(monthly_series, quarterly_series, rule):
    state, national = _clean_tables(monthly_series, quarterly_series)
    table = state if rule in macro.STATE_RULES else national
    table.loc[0, rule.period] = table.loc[0, macro.INFO_DATE]  # period not over yet
    assert macro.check_no_lookahead(state, national)[rule.variable] == 1


def test_value_without_provenance_is_a_violation(monthly_series, quarterly_series):
    state, national = _clean_tables(monthly_series, quarterly_series)
    national.loc[0, "payems_vintage"] = pd.NaT
    assert macro.check_no_lookahead(state, national)["payems_yoy"] == 1


# --------------------------------------------------------------------------
# Join with loans
# --------------------------------------------------------------------------
def test_attach_macro_keeps_order_and_never_returns_addr_state(monthly_series, quarterly_series):
    state, national = _clean_tables(monthly_series, quarterly_series)
    loans = pd.DataFrame({
        config.DATE_COL: pd.to_datetime(["2012-07-01", "2012-06-01", "2012-07-01"]),
        "addr_state": ["CA", "CA", "NY"],
    }, index=[10, 11, 12])  # fmt: skip
    got = macro.attach_macro(loans, state, national)
    assert list(got.index) == [10, 11, 12]
    assert "addr_state" not in got.columns
    assert got.loc[12, "state_ur_missing"] == 1 and np.isnan(got.loc[12, "state_ur"])
    assert got.loc[10, "state_ur_missing"] == 0
    july = national.set_index(macro.ISSUE_MONTH).loc[T("2012-07-01"), "payems_yoy"]
    assert got.loc[12, "payems_yoy"] == july  # national values do not need the state


# --------------------------------------------------------------------------
# Real cached data (skipped when the macro tables have not been built)
# --------------------------------------------------------------------------
@pytest.mark.skipif(not config.MACRO_STATE_PARQUET.exists(), reason="macro tables not built")
@pytest.mark.parametrize("rule", ALL_RULES, ids=lambda r: r.variable)
def test_real_tables_have_no_lookahead(rule):
    state = pd.read_parquet(config.MACRO_STATE_PARQUET)
    national = pd.read_parquet(config.MACRO_NATIONAL_PARQUET)
    table = state if rule in macro.STATE_RULES else national
    assert table[rule.variable].notna().any()
    assert len(macro.lookahead_violations(table, rule)) == 0


def test_fred_key_never_in_tracked_files():
    key = os.environ.get("FRED_API_KEY", "").strip()
    if not key:
        pytest.skip("FRED_API_KEY not set")
    files = subprocess.run(["git", "ls-files"], capture_output=True, text=True,
                           cwd=config.ROOT_DIR, check=True).stdout.split()
    for name in files:
        path = config.ROOT_DIR / name
        if path.is_file():
            assert key.encode() not in path.read_bytes(), name
