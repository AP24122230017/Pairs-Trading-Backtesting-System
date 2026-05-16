"""
visualization.py
Plots spread, z-score, and 3D scatter visuals.
"""

import pandas as pd
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D


def plot_spread_chart(df: pd.DataFrame):
    plt.style.use('dark_background')
    fig, ax = plt.subplots(figsize=(10, 5))

    ax.plot(df['date'], df['spread'], color='cyan', lw=1.5)
    ax.set_title('Spread Over Time', color='white')

    ax.set_xlabel('Date', color='white')
    ax.set_ylabel('Spread', color='white')

    ax.grid(alpha=0.3)
    plt.tight_layout()


def plot_zscore_chart(df: pd.DataFrame):
    plt.style.use('dark_background')
    fig, ax = plt.subplots(figsize=(10, 5))

    ax.plot(df['date'], df['z_score'], color='orange', lw=1.5)

    ax.axhline(2.0, color='red', linestyle='--', lw=1)
    ax.axhline(-2.0, color='green', linestyle='--', lw=1)
    ax.axhline(0, color='gray', linestyle=':')

    ax.set_title('Z-Score View', color='white')
    ax.set_xlabel('Date', color='white')
    ax.set_ylabel('Z-Score', color='white')

    ax.grid(alpha=0.3)
    plt.tight_layout()


def plot_3d_view(df: pd.DataFrame):
    plt.style.use('dark_background')
    fig = plt.figure(figsize=(10, 7))
    ax = fig.add_subplot(111, projection='3d')

    x_vals = df['spread']
    y_vals = df['z_score']
    z_vals = df['pnl'].cumsum()

    colors = plt.cm.viridis((z_vals - z_vals.min()) / (z_vals.max() - z_vals.min()))

    ax.scatter(x_vals, y_vals, z_vals, c=colors, s=15, alpha=0.7)

    ax.set_xlabel('Spread', color='white')
    ax.set_ylabel('Z-Score', color='white')
    ax.set_zlabel('Cumulative PnL', color='white')

    ax.set_title('3D Strategy Performance', color='white')

    plt.tight_layout()