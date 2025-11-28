"""
eda.py
Exploratory Data Analysis: quick plots and summary statistics saved to figures/.
Each plotting function also calls plt.show() for interactive inspection.
"""

import matplotlib.pyplot as plt
import os
import pandas as pd


def plot_series(df: pd.DataFrame, target_col: str, out_path: str = "figures/eda_trend.png"):
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    plt.figure(figsize=(12, 4))
    plt.plot(df.index, df[target_col], label=target_col)
    plt.title(f"{target_col} over time")
    plt.xlabel("Date")
    plt.ylabel(target_col)
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.show()
    plt.close()


def plot_histograms(df: pd.DataFrame, numeric_cols: list, out_path: str = "figures/eda_histograms.png"):
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    n = len(numeric_cols)
    cols = min(3, n)
    rows = (n + cols - 1) // cols
    plt.figure(figsize=(4 * cols, 3 * rows))
    for i, c in enumerate(numeric_cols, 1):
        plt.subplot(rows, cols, i)
        df[c].dropna().hist(bins=40)
        plt.title(c)
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.show()
    plt.close()


def plot_category_counts(df: pd.DataFrame, cat_cols: list, out_path: str = "figures/eda_categories.png"):
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    plt.figure(figsize=(12, 4 * max(1, len(cat_cols))))
    for i, c in enumerate(cat_cols, 1):
        plt.subplot(len(cat_cols), 1, i)
        df[c].value_counts().head(20).plot(kind="bar")
        plt.title(c)
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.show()
    plt.close()


def run_eda(df: pd.DataFrame, target_col: str, numeric_cols: list, cat_cols: list):
    plot_series(df, target_col)
    if numeric_cols:
        plot_histograms(df, numeric_cols)
    if cat_cols:
        plot_category_counts(df, cat_cols)
    summary = df.describe(include="all")
    os.makedirs("figures", exist_ok=True)
    summary.to_csv("figures/eda_summary.csv")
    print("EDA completed. Figures & summary saved to figures/")
