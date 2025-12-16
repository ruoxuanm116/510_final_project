from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple, Optional

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import r2_score


@dataclass
class AnalysisSettings:
    """
    Configuration settings for analysis and visualization.

    Attributes:
        input_path: Path to the cleaned/merged dataset CSV.
        out_summary_dir: Directory to save summary tables (CSV).
        out_fig_dir: Directory to save figures (PNG).

        target_col: Name of the target variable column (Spotify popularity).
        id_col: Track ID column.
        track_name_col: Track name column.
        artist_col: Artist name(s) column.

        candidate_feature_cols: Candidate numeric feature columns to use in analysis.
        kmeans_k: Number of clusters for KMeans.
        random_state: Random seed for reproducibility.

        low_quantile: Quantile cutoff for defining "low popularity" group.
        high_quantile: Quantile cutoff for defining "high popularity" group.
    """
    input_path: str = "data/processed/spotify_tracks_cleaned.csv"
    out_summary_dir: str = "outputs/summary"
    out_fig_dir: str = "outputs/figures"

    # columns
    target_col: str = "popularity"
    id_col: str = "id"
    track_name_col: str = "track_name"
    artist_col: str = "artist_names"

    # numeric audio feature columns
    candidate_feature_cols: Tuple[str, ...] = (
        "danceability", "energy", "valence", "acousticness",
        "instrumentalness", "liveness", "speechiness",
        "loudness", "tempo", "duration_ms", "key", "mode", "time_signature",
        "weeks_on_chart", "streams",
    )

    # kmeans
    kmeans_k: int = 4
    random_state: int = 42

    # high vs low popularity cutoff
    low_quantile: float = 0.25
    high_quantile: float = 0.75


SETTINGS = AnalysisSettings()


def ensure_dirs() -> None:
    """
    Create output directories for summaries and figures if they do not exist.

    This ensures the pipeline can save CSV/PNG outputs without failing due to
    missing folders.
    """
    os.makedirs(SETTINGS.out_summary_dir, exist_ok=True)
    os.makedirs(SETTINGS.out_fig_dir, exist_ok=True)


def load_data(path: str) -> pd.DataFrame:
    """
    Load the processed dataset from CSV and validate required columns.

    Args:
        path: Path to the CSV file.

    Returns:
        The loaded dataset as a pandas DataFrame.

    Raises:
        ValueError: If the target column (popularity) is missing.
    """
    df = pd.read_csv(path)
    if SETTINGS.target_col not in df.columns:
        raise ValueError(f"Missing target column '{SETTINGS.target_col}' in {path}")
    return df


def get_feature_cols(df: pd.DataFrame) -> List[str]:
    """
    Determine available numeric feature columns from the candidate list.

    This function intersects SETTINGS.candidate_feature_cols with actual columns
    in the dataset, and coerces selected columns to numeric (invalid values -> NaN).

    Args:
        df: Input dataset.

    Returns:
        A list of feature column names present in the dataset.
    """
    cols = [c for c in SETTINGS.candidate_feature_cols if c in df.columns]
    for c in cols:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    return cols


def save_descriptive_stats(df: pd.DataFrame, feature_cols: List[str]) -> None:
    """
    Save descriptive statistics (count/mean/std/min/max/quantiles) to CSV.

    Args:
        df: Input dataset.
        feature_cols: Feature columns to include alongside the target column.

    Output:
        Writes outputs/summary/descriptive_stats.csv
    """
    cols = [SETTINGS.target_col] + feature_cols
    stats = df[cols].describe(include="all").T
    out_path = os.path.join(SETTINGS.out_summary_dir, "descriptive_stats.csv")
    stats.to_csv(out_path)
    print(f"[INFO] Saved descriptive stats -> {out_path}")


def plot_correlation_heatmap(df: pd.DataFrame, cols: List[str]) -> None:
    """
    Plot and save a correlation heatmap for selected columns.

    Also saves a separate CSV ranking correlations with popularity.

    Args:
        df: Input dataset.
        cols: Columns to include in the correlation matrix (should include popularity).

    Output:
        - outputs/figures/corr_heatmap.png
        - outputs/summary/correlation_with_popularity.csv (if popularity is included)
    """
    corr = df[cols].corr(numeric_only=True)

    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111)
    cax = ax.imshow(corr.values, aspect="auto")
    fig.colorbar(cax)

    ax.set_xticks(range(len(corr.columns)))
    ax.set_yticks(range(len(corr.columns)))
    ax.set_xticklabels(corr.columns, rotation=90)
    ax.set_yticklabels(corr.columns)

    ax.set_title("Correlation Heatmap (Audio Features + Popularity)")
    fig.tight_layout()

    out_path = os.path.join(SETTINGS.out_fig_dir, "corr_heatmap.png")
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    print(f"[INFO] Saved heatmap -> {out_path}")

    if SETTINGS.target_col in corr.columns:
        corr_pop = corr[SETTINGS.target_col].sort_values(ascending=False)
        out_csv = os.path.join(SETTINGS.out_summary_dir, "correlation_with_popularity.csv")
        corr_pop.to_csv(out_csv, header=["corr_with_popularity"])
        print(f"[INFO] Saved correlation table -> {out_csv}")


def plot_scatter(df: pd.DataFrame, x: str, y: str, filename: str) -> None:
    """
    Plot and save a scatter plot between two columns.

    Args:
        df: Input dataset.
        x: Column name for x-axis.
        y: Column name for y-axis.
        filename: Output PNG filename (saved under SETTINGS.out_fig_dir).

    Output:
        Saves a PNG figure to outputs/figures/.
    """
    fig = plt.figure(figsize=(7, 5))
    ax = fig.add_subplot(111)
    ax.scatter(df[x], df[y], alpha=0.6)
    ax.set_xlabel(x)
    ax.set_ylabel(y)
    ax.set_title(f"{x} vs {y}")
    fig.tight_layout()

    out_path = os.path.join(SETTINGS.out_fig_dir, filename)
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    print(f"[INFO] Saved scatter -> {out_path}")


def plot_popularity_distribution(df: pd.DataFrame) -> None:
    """
    Plot and save a histogram of Spotify popularity distribution.

    Args:
        df: Input dataset.

    Output:
        Saves outputs/figures/popularity_distribution.png
    """
    fig = plt.figure(figsize=(7, 5))
    ax = fig.add_subplot(111)
    ax.hist(df[SETTINGS.target_col].dropna(), bins=20)
    ax.set_xlabel("popularity")
    ax.set_ylabel("count")
    ax.set_title("Popularity Distribution")
    fig.tight_layout()

    out_path = os.path.join(SETTINGS.out_fig_dir, "popularity_distribution.png")
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    print(f"[INFO] Saved popularity distribution -> {out_path}")


def run_regression(df: pd.DataFrame, feature_cols: List[str]) -> None:
    """
    Fit a multiple linear regression model predicting popularity from audio features.

    Steps:
    1) Filter out sparse feature columns based on non-missing ratio.
    2) Drop rows missing target/features (with a fallback to a looser threshold if too few rows remain).
    3) Standardize features using StandardScaler.
    4) Fit LinearRegression and compute training R^2.
    5) Save coefficients table and a coefficient bar plot.

    Args:
        df: Input dataset (must include popularity and feature columns).
        feature_cols: Candidate feature columns to consider.

    Output:
        - outputs/summary/regression_coefficients.csv
        - outputs/figures/regression_coefficients_bar.png

    Raises:
        RuntimeError: If too few usable features or rows remain after filtering.
    """
    min_non_missing_ratio = 0.7
    n = len(df)
    keep_cols: List[str] = []
    for c in feature_cols:
        non_missing = df[c].notna().sum()
        if n > 0 and (non_missing / n) >= min_non_missing_ratio:
            keep_cols.append(c)

    if len(keep_cols) < 2:
        raise RuntimeError(
            "Too few usable feature columns for regression after filtering missing values. "
            "Try reducing min_non_missing_ratio or check your data."
        )

    use_cols = [SETTINGS.target_col] + keep_cols
    data = df[use_cols].dropna()

    if len(data) < 30:
        min_non_missing_ratio = 0.5
        keep_cols2: List[str] = []
        for c in feature_cols:
            non_missing = df[c].notna().sum()
            if n > 0 and (non_missing / n) >= min_non_missing_ratio:
                keep_cols2.append(c)

        use_cols2 = [SETTINGS.target_col] + keep_cols2
        data2 = df[use_cols2].dropna()

        if len(data2) < 30:
            raise RuntimeError(
                f"Not enough rows for regression after dropping missing values.\n"
                f"Rows with strict cols ({len(keep_cols)} features): {len(data)}\n"
                f"Rows with relaxed cols ({len(keep_cols2)} features): {len(data2)}\n"
                f"Tip: remove sparse columns like streams/weeks_on_chart from candidate_feature_cols "
                f"or improve merge coverage."
            )
        else:
            keep_cols = keep_cols2
            data = data2

    X = data[keep_cols].values
    y = data[SETTINGS.target_col].values

    scaler = StandardScaler()
    Xs = scaler.fit_transform(X)

    model = LinearRegression()
    model.fit(Xs, y)

    yhat = model.predict(Xs)
    r2 = r2_score(y, yhat)

    coef = pd.DataFrame({
        "feature": keep_cols,
        "standardized_coef": model.coef_,
    }).sort_values("standardized_coef", ascending=False)

    coef["abs_coef"] = coef["standardized_coef"].abs()
    coef["r2_train"] = r2
    coef["n_rows_used"] = len(data)

    out_csv = os.path.join(SETTINGS.out_summary_dir, "regression_coefficients.csv")
    coef.to_csv(out_csv, index=False)
    print(f"[INFO] Saved regression coefficients -> {out_csv}")
    print(f"[INFO] Regression train R^2 = {r2:.3f} (rows used={len(data)}, features={len(keep_cols)})")

    fig = plt.figure(figsize=(8, 6))
    ax = fig.add_subplot(111)
    x = np.arange(len(coef))
    ax.bar(x, coef["standardized_coef"])
    ax.set_xticks(x)
    ax.set_xticklabels(coef["feature"], rotation=90)
    ax.set_ylabel("standardized coefficient")
    ax.set_title("Regression Coefficients (Standardized X)")
    fig.tight_layout()

    out_fig = os.path.join(SETTINGS.out_fig_dir, "regression_coefficients_bar.png")
    fig.savefig(out_fig, dpi=200)
    plt.close(fig)
    print(f"[INFO] Saved regression coefficient bar -> {out_fig}")


def compare_high_low(df: pd.DataFrame, feature_cols: List[str]) -> None:
    """
    Compare mean feature values between low- and high-popularity groups.

    Groups are defined using popularity quantiles (e.g., bottom 25% vs top 25%).
    Saves a table of mean differences and a bar chart of differences.

    Args:
        df: Input dataset.
        feature_cols: Feature columns to compare.

    Output:
        - outputs/summary/high_vs_low_feature_means.csv
        - outputs/figures/feature_differences_high_vs_low.png
    """
    s = df[SETTINGS.target_col].dropna()
    low_cut = s.quantile(SETTINGS.low_quantile)
    high_cut = s.quantile(SETTINGS.high_quantile)

    low = df[df[SETTINGS.target_col] <= low_cut]
    high = df[df[SETTINGS.target_col] >= high_cut]

    summary = []
    for c in feature_cols:
        low_m = pd.to_numeric(low[c], errors="coerce").mean()
        high_m = pd.to_numeric(high[c], errors="coerce").mean()
        summary.append({
            "feature": c,
            "low_mean": low_m,
            "high_mean": high_m,
            "diff_high_minus_low": high_m - low_m
        })

    out = pd.DataFrame(summary).sort_values("diff_high_minus_low", ascending=False)
    out_csv = os.path.join(SETTINGS.out_summary_dir, "high_vs_low_feature_means.csv")
    out.to_csv(out_csv, index=False)
    print(f"[INFO] Saved high vs low summary -> {out_csv}")

    fig = plt.figure(figsize=(9, 6))
    ax = fig.add_subplot(111)
    x = np.arange(len(out))
    ax.bar(x, out["diff_high_minus_low"])
    ax.set_xticks(x)
    ax.set_xticklabels(out["feature"], rotation=90)
    ax.set_ylabel("mean(high) - mean(low)")
    ax.set_title("High vs Low Popularity: Feature Mean Differences")
    fig.tight_layout()

    out_fig = os.path.join(SETTINGS.out_fig_dir, "feature_differences_high_vs_low.png")
    fig.savefig(out_fig, dpi=200)
    plt.close(fig)
    print(f"[INFO] Saved high vs low plot -> {out_fig}")


def run_kmeans(df: pd.DataFrame, feature_cols: List[str]) -> None:
    """
    Run KMeans clustering on audio features and summarize cluster characteristics.

    Steps:
    1) Filter sparse feature columns (non-missing ratio threshold with fallback).
    2) Median-impute missing feature values.
    3) Standardize features.
    4) Fit KMeans and attach cluster labels.
    5) Save cluster mean summary table and a PCA 2D scatter plot.

    Args:
        df: Input dataset.
        feature_cols: Candidate feature columns for clustering.

    Output:
        - outputs/summary/clusters_summary.csv
        - outputs/figures/kmeans_clusters_2d_pca.png

    Raises:
        RuntimeError: If too few usable features or not enough rows for clustering.
    """
    min_non_missing_ratio = 0.7
    n = len(df)
    keep_cols: List[str] = []
    for c in feature_cols:
        non_missing = df[c].notna().sum()
        if n > 0 and (non_missing / n) >= min_non_missing_ratio:
            keep_cols.append(c)

    if len(keep_cols) < 2:
        min_non_missing_ratio = 0.5
        keep_cols = []
        for c in feature_cols:
            non_missing = df[c].notna().sum()
            if n > 0 and (non_missing / n) >= min_non_missing_ratio:
                keep_cols.append(c)

    if len(keep_cols) < 2:
        raise RuntimeError("Too few usable feature columns for clustering after filtering missing values.")

    Xdf = df[keep_cols].copy()
    for c in keep_cols:
        Xdf[c] = pd.to_numeric(Xdf[c], errors="coerce")
        med = Xdf[c].median()
        Xdf[c] = Xdf[c].fillna(med)

    if len(Xdf) < SETTINGS.kmeans_k * 5:
        raise RuntimeError("Not enough rows for clustering.")

    X = Xdf.values

    scaler = StandardScaler()
    Xs = scaler.fit_transform(X)

    km = KMeans(
        n_clusters=SETTINGS.kmeans_k,
        random_state=SETTINGS.random_state,
        n_init=10
    )
    labels = km.fit_predict(Xs)

    df_cluster = df.copy()
    df_cluster["cluster"] = labels

    summary_cols = keep_cols + [SETTINGS.target_col]
    summary = df_cluster.groupby("cluster")[summary_cols].mean(numeric_only=True)

    out_csv = os.path.join(SETTINGS.out_summary_dir, "clusters_summary.csv")
    summary.to_csv(out_csv)
    print(f"[INFO] Saved cluster summary -> {out_csv}")
    print(f"[INFO] KMeans used rows={len(df_cluster)}, features={len(keep_cols)}")

    pca = PCA(n_components=2, random_state=SETTINGS.random_state)
    X2 = pca.fit_transform(Xs)

    fig = plt.figure(figsize=(7, 6))
    ax = fig.add_subplot(111)
    ax.scatter(X2[:, 0], X2[:, 1], c=labels, alpha=0.7)
    ax.set_xlabel("PC1")
    ax.set_ylabel("PC2")
    ax.set_title(f"KMeans Clusters (k={SETTINGS.kmeans_k}) in PCA Space")
    fig.tight_layout()

    out_fig = os.path.join(SETTINGS.out_fig_dir, "kmeans_clusters_2d_pca.png")
    fig.savefig(out_fig, dpi=200)
    plt.close(fig)
    print(f"[INFO] Saved KMeans PCA plot -> {out_fig}")


def main() -> None:
    """
    Main entry point for the analysis pipeline.

    Runs the full workflow:
    - Load processed dataset
    - Identify usable feature columns
    - Save descriptive stats
    - Generate correlation + distribution + scatter plots
    - Run regression, high-vs-low comparison, and KMeans clustering
    """
    ensure_dirs()

    df = load_data(SETTINGS.input_path)

    feature_cols = get_feature_cols(df)
    if not feature_cols:
        raise RuntimeError("No feature columns found in processed dataset.")

    save_descriptive_stats(df, feature_cols)

    cols_for_corr = [SETTINGS.target_col] + feature_cols
    plot_correlation_heatmap(df, cols_for_corr)
    plot_popularity_distribution(df)

    if "energy" in df.columns:
        plot_scatter(df, "energy", SETTINGS.target_col, "scatter_energy_vs_popularity.png")
    if "valence" in df.columns:
        plot_scatter(df, "valence", SETTINGS.target_col, "scatter_valence_vs_popularity.png")
    if "danceability" in df.columns:
        plot_scatter(df, "danceability", SETTINGS.target_col, "scatter_danceability_vs_popularity.png")

    run_regression(df, feature_cols)
    compare_high_low(df, feature_cols)
    run_kmeans(df, feature_cols)

    print("[INFO] Analysis completed successfully.")


if __name__ == "__main__":
    main()