"""Out-of-time split: correct years per set and no temporal overlap."""

from __future__ import annotations

import pandas as pd
import pytest

from pd_model.config import SPLIT_YEARS
from pd_model.split import assign_split, check_no_overlap, split_out_of_time


def test_assign_split_maps_years() -> None:
    dates = pd.Series(pd.to_datetime(["2007-06-01", "2013-12-01", "2014-01-01", "2015-12-01"]))
    assert assign_split(dates).tolist() == ["train", "train", "validation", "test"]


@pytest.mark.parametrize("date", ["2006-12-01", "2016-01-01"])
def test_assign_split_rejects_out_of_range(date: str) -> None:
    with pytest.raises(ValueError):
        assign_split(pd.Series(pd.to_datetime([date])))


def test_split_years_per_set(synthetic_loans: pd.DataFrame) -> None:
    splits = split_out_of_time(synthetic_loans)
    assert list(splits) == ["train", "validation", "test"]
    for name, part in splits.items():
        lo, hi = SPLIT_YEARS[name]
        assert not part.empty
        assert part["issue_d"].dt.year.between(lo, hi).all()


def test_split_is_a_partition(synthetic_loans: pd.DataFrame) -> None:
    splits = split_out_of_time(synthetic_loans)
    assert sum(len(p) for p in splits.values()) == len(synthetic_loans)
    idx = pd.Index([]).append([p.index for p in splits.values()])
    assert idx.is_unique


def test_no_temporal_overlap(synthetic_loans: pd.DataFrame) -> None:
    splits = split_out_of_time(synthetic_loans)
    assert splits["train"]["issue_d"].max() < splits["validation"]["issue_d"].min()
    assert splits["validation"]["issue_d"].max() < splits["test"]["issue_d"].min()


def test_check_no_overlap_detects_overlap() -> None:
    a = pd.DataFrame({"issue_d": pd.to_datetime(["2013-01-01", "2014-06-01"])}, index=[0, 1])
    b = pd.DataFrame({"issue_d": pd.to_datetime(["2014-03-01"])}, index=[2])
    with pytest.raises(ValueError, match="overlap"):
        check_no_overlap({"train": a, "validation": b})


def test_check_no_overlap_detects_shared_rows() -> None:
    a = pd.DataFrame({"issue_d": pd.to_datetime(["2013-01-01"])}, index=[0])
    b = pd.DataFrame({"issue_d": pd.to_datetime(["2014-01-01"])}, index=[0])
    with pytest.raises(ValueError, match="shared"):
        check_no_overlap({"train": a, "validation": b})
