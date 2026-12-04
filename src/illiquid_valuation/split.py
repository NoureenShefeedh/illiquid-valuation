"""Time-ordered train / calibration / test split.

Random splits on time-series bond data leak the future into the past and make
calibration look better than it is. Here every split boundary is a calendar
day, so the three sets are strictly disjoint in time:

    max(train.day) < min(calib.day) <= max(calib.day) < min(test.day)
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def time_split(
    df: pd.DataFrame, train: float = 0.5, calib: float = 0.25
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    if not (0.0 < train and 0.0 < calib and train + calib < 1.0):
        raise ValueError("need train > 0, calib > 0 and train + calib < 1")
    days = np.sort(df["day"].unique())
    if days.size < 3:
        raise ValueError("need at least 3 distinct days to split")
    c1 = days[int(len(days) * train)]
    c2 = days[int(len(days) * (train + calib))]
    tr = df[df["day"] < c1]
    ca = df[(df["day"] >= c1) & (df["day"] < c2)]
    te = df[df["day"] >= c2]
    if min(len(tr), len(ca), len(te)) == 0:
        raise ValueError("a split came out empty; adjust fractions")
    return tr.reset_index(drop=True), ca.reset_index(drop=True), te.reset_index(drop=True)
