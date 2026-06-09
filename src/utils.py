"""
utils.py
========
Reusable helpers shared across milestones: reproducible seeding, a missing-data
report, and small matplotlib plotting functions used in the EDA notebook.
"""
from __future__ import annotations

import os
import random
from typing import Optional

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def set_global_seed(seed: int = 42) -> None:
    """Seed python, numpy and (if available) tensorflow for reproducibility."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    try:
        import tensorflow as tf

        tf.random.set_seed(seed)
    except Exception:
        pass


def missing_data_report(df: pd.DataFrame) -> pd.DataFrame:
    """Return a per-column missing-value report sorted by missing fraction."""
    n = len(df)
    report = pd.DataFrame(
        {
            "dtype": df.dtypes.astype(str),
            "n_missing": df.isna().sum(),
            "pct_missing": (df.isna().mean() * 100).round(2),
            "n_unique": df.nunique(dropna=True),
        }
    )
    report.index.name = "column"
    return report.sort_values("pct_missing", ascending=False)


def plot_histogram(
    series: pd.Series,
    title: str,
    xlabel: str,
    bins: int = 30,
    clip_quantile: Optional[float] = None,
    ax: Optional[plt.Axes] = None,
):
    """Generic histogram with optional upper-quantile clipping for long tails."""
    if ax is None:
        _, ax = plt.subplots(figsize=(6, 4))
    data = series.dropna()
    if clip_quantile is not None and len(data) > 0:
        upper = data.quantile(clip_quantile)
        data = data[data <= upper]
    ax.hist(data, bins=bins, color="#4C72B0", edgecolor="white")
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("count")
    return ax


def plot_rating_distribution(df: pd.DataFrame, col: str = "rating", ax=None):
    """Bar plot of (rounded) rating frequencies -- highlights class imbalance."""
    if ax is None:
        _, ax = plt.subplots(figsize=(6, 4))
    counts = df[col].round().value_counts().sort_index()
    ax.bar(counts.index.astype(str), counts.values, color="#55A868", edgecolor="white")
    ax.set_title("Rating distribution")
    ax.set_xlabel("rating")
    ax.set_ylabel("count")
    return ax


def plot_image_availability(product_df: pd.DataFrame, ax=None):
    """Pie/bar of how many products have a usable cached image."""
    if ax is None:
        _, ax = plt.subplots(figsize=(5, 4))
    has_url = product_df["image_url"].notna()
    if "image_ok" in product_df.columns:
        ok = product_df["image_ok"].fillna(False).astype(bool)
    else:
        ok = has_url
    categories = ["no url", "url, broken", "url, ok"]
    values = [
        int((~has_url).sum()),
        int((has_url & ~ok).sum()),
        int(ok.sum()),
    ]
    ax.bar(categories, values, color=["#C44E52", "#DD8452", "#55A868"], edgecolor="white")
    ax.set_title("Image availability")
    ax.set_ylabel("products")
    return ax


def quick_overview(df: pd.DataFrame, name: str = "frame") -> None:
    """Print a compact shape + dtype + head summary for a frame."""
    print(f"=== {name} ===")
    print(f"shape: {df.shape}")
    print(df.dtypes.to_string())
    print("-" * 40)
