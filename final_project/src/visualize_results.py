from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


@dataclass
class VizSettings:
    """
    Configuration settings for visualization outputs.

    Attributes:
        input_path: Path to the processed dataset CSV.
        out_fig_dir: Directory to save figure outputs.
        target_col: Target column name (Spotify popularity).

        candidate_feature_cols: Candidate audio feature columns. Only columns present
            in the dataset will be used.
        low_quantile: Lower quantile threshold for defining the "low popularity" group.
        high_quantile: Upper quantile threshold for defining the "high popularity" group.
        max_features_in_grids: Maximum number of features shown in multi-plot grids to
            keep figures readable.
    """
    input_path: str = "data/processed/spotify_tracks_cleaned.csv"
    out_fig_dir: str = "outputs/figures"
    target_col: str = "popularity"

    candidate_feature_cols: Tuple[str, ...] = (
        "danceability", "energy", "valence", "acousticness",
        "instrumentalness", "liveness", "speechiness",
        "loudness", "tempo", "duration_ms", "key", "mode", "time_signature",
        "weeks_on_chart", "streams",
    )

    low_quantile: float = 0.25
    high_quantile: float = 0.75

    max_features_in_grids: int = 12


SETTINGS = VizSettings()


def ensure_dirs() -> None:
    """
    Create the output directory for figures if it does not exist.

    This prevents errors when saving PNG files.
    """
    os.makedirs(SETTINGS.out_fig_dir, exist_ok=True)


def load_data(path: str) -> pd.DataFrame:
    """
    Load the processed dataset from CSV and validate the target column exists.

    Args:
        path: Path to the CSV file.

    Returns:
        The loaded dataset as a pandas DataFrame.

    Raises:
        ValueError: If the popularity (target) column is missing.
    """
    df = pd.read_csv(path)
    if SETTINGS.target_col not in df.columns:
        raise ValueError(f"Missing target column '{SETTINGS.target_col}' in {path}")
    return df


def get_feature_cols(df: pd.DataFrame) -> List[str]:
    """
    Identify usable feature columns from the candidate list and coerce them to numeric.

    Args:
        df: Input dataset.

    Returns:
        A list of feature column names present in the dataset.
    """
    cols = [c for c in SETTINGS.candidate_feature_cols if c in df.columns]
    for c in cols:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    return cols


def plot_corr_heatmap(df: pd.DataFrame, cols: List[str], filename: str) -> None:
    """
    Plot and save a correlation heatmap for the given columns.

    Args:
        df: Input dataset.
        cols: Columns to include in the correlation matrix.
        filename: Output PNG filename (saved under SETTINGS.out_fig_dir).

    Output:
        Saves a PNG figure to outputs/figures/.
    """
    corr = df[cols].corr(numeric_only=True)

    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111)
    im = ax.imshow(corr.values, aspect="auto")
    fig.colorbar(im)

    ax.set_xticks(range(len(corr.columns)))
    ax.set_yticks(range(len(corr.columns)))
    ax.set_xticklabels(corr.columns, rotation=90)
    ax.set_yticklabels(corr.columns)

    ax.set_title("Correlation Heatmap")
    fig.tight_layout()

    out_path = os.path.join(SETTINGS.out_fig_dir, filename)
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    print(f"[INFO] Saved -> {out_path}")


def plot_pair_scatter_grid(df: pd.DataFrame, x_cols: List[str], y_col: str, filename: str) -> None:
    """
    Plot and save a grid of scatter plots: each feature (x) vs the target (y).

    The number of plotted features is capped by SETTINGS.max_features_in_grids.

    Args:
        df: Input dataset.
        x_cols: Feature columns used as x-axes.
        y_col: Target column used as y-axis (e.g., popularity).
        filename: Output PNG filename.

    Output:
        Saves a PNG figure to outputs/figures/.
    """
    x_cols = x_cols[:SETTINGS.max_features_in_grids]
    n = len(x_cols)
    if n == 0:
        return

    ncols = 3
    nrows = int(np.ceil(n / ncols))

    fig = plt.figure(figsize=(ncols * 5, nrows * 4))
    for i, x in enumerate(x_cols, start=1):
        ax = fig.add_subplot(nrows, ncols, i)
        ax.scatter(df[x], df[y_col], alpha=0.6)
        ax.set_xlabel(x)
        ax.set_ylabel(y_col)
        ax.set_title(f"{x} vs {y_col}")

    fig.tight_layout()
    out_path = os.path.join(SETTINGS.out_fig_dir, filename)
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    print(f"[INFO] Saved -> {out_path}")


def plot_feature_histograms_grid(df: pd.DataFrame, cols: List[str], filename: str) -> None:
    """
    Plot and save a grid of histograms for selected feature columns.

    The number of plotted features is capped by SETTINGS.max_features_in_grids.

    Args:
        df: Input dataset.
        cols: Feature columns to plot.
        filename: Output PNG filename.

    Output:
        Saves a PNG figure to outputs/figures/.
    """
    cols = cols[:SETTINGS.max_features_in_grids]
    n = len(cols)
    if n == 0:
        return

    ncols = 3
    nrows = int(np.ceil(n / ncols))

    fig = plt.figure(figsize=(ncols * 5, nrows * 4))
    for i, c in enumerate(cols, start=1):
        ax = fig.add_subplot(nrows, ncols, i)
        ax.hist(df[c].dropna(), bins=20)
        ax.set_title(c)
        ax.set_xlabel(c)
        ax.set_ylabel("count")

    fig.tight_layout()
    out_path = os.path.join(SETTINGS.out_fig_dir, filename)
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    print(f"[INFO] Saved -> {out_path}")


def plot_boxplots_by_popularity_group(df: pd.DataFrame, feature_cols: List[str], filename: str) -> None:
    """
    Plot and save boxplots of feature distributions for low vs high popularity groups.

    Low/high groups are defined by quantiles of popularity (e.g., bottom 25% vs top 25%).
    For each feature, two boxplots are shown: low group and high group.

    Args:
        df: Input dataset.
        feature_cols: Feature columns to plot.
        filename: Output PNG filename.

    Output:
        Saves a PNG figure to outputs/figures/.
    """
    s = df[SETTINGS.target_col].dropna()
    low_cut = s.quantile(SETTINGS.low_quantile)
    high_cut = s.quantile(SETTINGS.high_quantile)

    low = df[df[SETTINGS.target_col] <= low_cut].copy()
    high = df[df[SETTINGS.target_col] >= high_cut].copy()

    feature_cols = feature_cols[:SETTINGS.max_features_in_grids]
    n = len(feature_cols)
    if n == 0:
        return

    fig = plt.figure(figsize=(max(10, n * 0.9), 6))
    ax = fig.add_subplot(111)

    positions = []
    box_data = []
    labels = []

    pos = 1
    for c in feature_cols:
        box_data.append(pd.to_numeric(low[c], errors="coerce").dropna().values)
        box_data.append(pd.to_numeric(high[c], errors="coerce").dropna().values)
        positions.extend([pos, pos + 0.35])
        labels.extend([f"{c}\nlow", f"{c}\nhigh"])
        pos += 1

    ax.boxplot(box_data, positions=positions, widths=0.25, showfliers=False)
    ax.set_xticks(positions)
    ax.set_xticklabels(labels, rotation=90)
    ax.set_ylabel("value")
    ax.set_title(
        f"Feature Distributions: Low (<=Q{SETTINGS.low_quantile}) vs High (>=Q{SETTINGS.high_quantile}) Popularity"
    )

    fig.tight_layout()
    out_path = os.path.join(SETTINGS.out_fig_dir, filename)
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    print(f"[INFO] Saved -> {out_path}")


def plot_popularity_by_cluster(df: pd.DataFrame, filename: str) -> None:
    """
    Plot and save popularity distributions across clusters (if cluster labels exist).

    This function expects a 'cluster' column in df (e.g., created by a KMeans script).
    If not present, it skips gracefully.

    Args:
        df: Input dataset.
        filename: Output PNG filename.

    Output:
        Saves a PNG figure to outputs/figures/ if clusters are available.
    """
    if "cluster" not in df.columns:
        print("[INFO] No 'cluster' column found. Skip cluster plot.")
        return

    df["cluster"] = pd.to_numeric(df["cluster"], errors="coerce")
    df[SETTINGS.target_col] = pd.to_numeric(df[SETTINGS.target_col], errors="coerce")

    clusters = sorted([c for c in df["cluster"].dropna().unique()])
    if not clusters:
        print("[INFO] No valid clusters found. Skip cluster plot.")
        return

    data = []
    for c in clusters:
        vals = df.loc[df["cluster"] == c, SETTINGS.target_col].dropna().values
        data.append(vals)

    fig = plt.figure(figsize=(8, 5))
    ax = fig.add_subplot(111)
    ax.boxplot(data, labels=[str(int(c)) for c in clusters], showfliers=False)
    ax.set_xlabel("cluster")
    ax.set_ylabel("popularity")
    ax.set_title("Popularity by Cluster")
    fig.tight_layout()

    out_path = os.path.join(SETTINGS.out_fig_dir, filename)
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    print(f"[INFO] Saved -> {out_path}")


def main() -> None:
    """
    Main entry point for the visualization-only script.

    Workflow:
    - Load processed dataset
    - Identify available feature columns
    - Generate and save:
      1) correlation heatmap
      2) scatter grid (feature vs popularity)
      3) feature histograms grid
      4) boxplots for low vs high popularity groups
      5) cluster popularity boxplot (if 'cluster' column exists)
    """
    ensure_dirs()
    df = load_data(SETTINGS.input_path)
    feature_cols = get_feature_cols(df)

    if len(df) == 0:
        raise RuntimeError("Processed dataset is empty.")

    cols_for_corr = [SETTINGS.target_col] + feature_cols
    plot_corr_heatmap(df, cols_for_corr, "corr_heatmap_viz.png")

    plot_pair_scatter_grid(df, feature_cols, SETTINGS.target_col, "pair_scatter_grid.png")
    plot_feature_histograms_grid(df, feature_cols, "feature_histograms_grid.png")
    plot_boxplots_by_popularity_group(df, feature_cols, "feature_boxplots_by_pop_group.png")
    plot_popularity_by_cluster(df, "popularity_by_cluster_boxplot.png")

    print("[INFO] Visualization script completed successfully.")


if __name__ == "__main__":
    main()