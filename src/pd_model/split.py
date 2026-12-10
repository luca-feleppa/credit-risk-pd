"""Out-of-time split by issue year.

Train 2007-2013, validation 2014, test 2015 (see ``config.SPLIT_YEARS``).
The split is purely temporal: no loan issued in a later set can be older than
any loan in an earlier set.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from pd_model.config import DATE_COL, SPLIT_COL, SPLIT_YEARS


def assign_split(issue_d: pd.Series) -> pd.Series:
    """Map each issue date to ``"train"``, ``"validation"`` or ``"test"``.

    Args:
        issue_d: issue dates (datetime-like).

    Returns:
        Series of split names aligned with ``issue_d``.

    Raises:
        ValueError: if any date is missing or falls outside every split.
    """
    years = pd.to_datetime(issue_d).dt.year
    conditions = [years.between(lo, hi) for lo, hi in SPLIT_YEARS.values()]
    labels = np.select(conditions, list(SPLIT_YEARS), default="")
    if (labels == "").any():
        bad = sorted({str(y) for y in years[labels == ""].tolist()})
        raise ValueError(f"Issue years outside every split: {bad}")
    return pd.Series(labels, index=issue_d.index, name=SPLIT_COL, dtype=object)


def check_no_overlap(splits: dict[str, pd.DataFrame], date_col: str = DATE_COL) -> None:
    """Verify that the splits are disjoint and strictly ordered in time.

    Splits are compared in the order of ``splits`` (train, validation, test):
    the latest date of an earlier set must precede the earliest date of every
    later set, and no index label may appear in two sets.

    Raises:
        ValueError: on temporal overlap or shared rows.
    """
    names = list(splits)
    for i, earlier in enumerate(names):
        for later in names[i + 1 :]:
            a, b = splits[earlier], splits[later]
            shared = a.index.intersection(b.index)
            if len(shared) > 0:
                raise ValueError(f"{len(shared)} rows shared between {earlier} and {later}")
            if a.empty or b.empty:
                continue
            if a[date_col].max() >= b[date_col].min():
                raise ValueError(
                    f"Temporal overlap: max {date_col} of {earlier} "
                    f"({a[date_col].max()}) >= min of {later} ({b[date_col].min()})"
                )


def split_out_of_time(df: pd.DataFrame, date_col: str = DATE_COL) -> dict[str, pd.DataFrame]:
    """Split ``df`` into train / validation / test by issue year.

    Returns:
        Ordered dict ``{"train": ..., "validation": ..., "test": ...}``.
    """
    labels = assign_split(df[date_col])
    splits = {name: df.loc[labels == name] for name in SPLIT_YEARS}
    check_no_overlap(splits, date_col=date_col)
    return splits
