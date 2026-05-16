

"""
spread.py
Calculates spread and z-score between two assets.
"""

import pandas as pd
import numpy as np


def calculate_spread(data: pd.DataFrame, first: str = 'stock_a', second: str = 'stock_b') -> pd.Series:
    """
    Computes the price difference (spread) between two columns.
    """
    spread_val = data[first] - data[second]
    return spread_val


def calculate_zscore(spread_vals: pd.Series, window: int = 21) -> pd.Series:
    """
    Calculates rolling z-score for spread values.
    """
    mean_roll = spread_vals.rolling(window=window, min_periods=1).mean()
    std_roll = spread_vals.rolling(window=window, min_periods=1).std(ddof=0)

    std_adj = std_roll.replace(0, 1e-8)

    z_vals = (spread_vals - mean_roll) / std_adj
    return z_vals
 