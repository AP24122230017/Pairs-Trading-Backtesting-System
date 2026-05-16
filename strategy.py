"""
strategy.py
Implements trading logic and performance metrics.
"""

import pandas as pd
import numpy as np


def create_trade_signals(z_series: pd.Series, entry_lvl: float = 2.0, exit_lvl: float = 0.1) -> pd.DataFrame:
    """
    Generates entry and exit signals using z-score thresholds.
    """
    result = pd.DataFrame(index=z_series.index)

    result['signal'] = 0
    result.loc[z_series > entry_lvl, 'signal'] = -1
    result.loc[z_series < -entry_lvl, 'signal'] = 1

    result['position'] = result['signal'].replace(0, np.nan).ffill().fillna(0)

    # exit logic
    exit_zone = (z_series > -exit_lvl) & (z_series < exit_lvl)

    long_close = (result['position'] == 1) & exit_zone
    short_close = (result['position'] == -1) & exit_zone

    result.loc[long_close | short_close, 'position'] = 0
    result['position'] = result['position'].replace(0, np.nan).ffill().fillna(0)

    prev_pos = result['position'].shift(1, fill_value=0)
    z_diff = z_series - z_series.shift(1, fill_value=0)

    result['pnl'] = prev_pos * z_diff

    return result


def compute_statistics(trade_df: pd.DataFrame) -> dict:
    """
    Computes performance metrics.
    """
    total = trade_df['pnl'].sum()

    trades = ((trade_df['signal'].diff().abs() > 0) & (trade_df['signal'] != 0)).sum()

    avg = trade_df['pnl'].mean()
    volatility = trade_df['pnl'].std(ddof=0)

    sharpe_ratio = 0.0
    if volatility > 0:
        sharpe_ratio = (avg / volatility) * np.sqrt(252)

    return {
        'Total PnL': round(total, 4),
        'Number of Trades': int(trades),
        'Sharpe': round(sharpe_ratio, 4)
    }