"""
main.py
Controls execution of the pairs trading workflow.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Updated local imports (renamed functions)
from spread import calculate_spread, calculate_zscore
from strategy import create_trade_signals, compute_statistics
from visualization import plot_spread_chart, plot_zscore_chart, plot_3d_view


def execute_backtest(n_steps=500, seed_val=19):
    """
    Runs the full pairs trading simulation.
    """
    np.random.seed(seed_val)

    # Generate synthetic price data
    dates = pd.date_range(start='2025-01-01', periods=n_steps)
    asset_a = np.cumsum(np.random.normal(0, 1, n_steps)) + 50
    asset_b = asset_a + np.random.normal(0, 1, n_steps) + 5

    df = pd.DataFrame({
        'date': dates,
        'stock_a': asset_a,
        'stock_b': asset_b
    })

    # Step 1: Core calculations
    df['spread'] = calculate_spread(df, 'stock_a', 'stock_b')
    df['z_score'] = calculate_zscore(df['spread'], window=21)

    # Step 2: Signal generation
    signals_df = create_trade_signals(df['z_score'])
    final_df = pd.concat([df, signals_df], axis=1)

    # Step 3: Metrics
    performance = compute_statistics(final_df)

    print("--- Sample Trades ---")
    sample = final_df[['date', 'signal', 'position', 'spread', 'z_score', 'pnl']].dropna()
    print(sample.head(10).to_string())

    print("\n--- Performance Summary ---")
    for key, value in performance.items():
        print(f"{key}: {value}")

    # Step 4: Visualization
    plot_spread_chart(final_df)
    plot_zscore_chart(final_df)
    plot_3d_view(final_df)

    plt.show()


if __name__ == "__main__":
    execute_backtest()