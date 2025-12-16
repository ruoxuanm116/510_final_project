from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple, Dict, Any
import pandas as pd


@dataclass
class CleanSettings:
    """
    Configuration settings for the data cleaning and merging pipeline.

    Attributes:
        external_audio_path: Path to the external audio-features CSV (raw input).
        spotify_lookup_path: Path to the Spotify lookup CSV containing popularity (raw input).
        output_path: Path to write the cleaned/merged CSV (processed output).
        keep_audio_cols: Optional list of audio-feature columns to retain from the external dataset.
        require_popularity: Whether to drop rows with missing popularity after merging.
    """
    external_audio_path: str = "data/raw/audio_features_external.csv"
    spotify_lookup_path: str = "data/raw/spotify_lookup_raw.csv"
    output_path: str = "data/processed/spotify_tracks_cleaned.csv"

    keep_audio_cols: Optional[List[str]] = None
    require_popularity: bool = True


SETTINGS = CleanSettings(
    keep_audio_cols=[
        "danceability", "energy", "speechiness", "acousticness",
        "instrumentalness", "liveness", "valence", "loudness",
        "tempo", "duration_ms", "key", "mode", "time_signature"
    ]
)


def ensure_columns(df: pd.DataFrame, required: List[str], df_name: str) -> None:
    """
    Validate that a DataFrame contains required columns.

    This is a defensive check to prevent downstream errors during
    cleaning/merging (e.g., missing 'id' or 'popularity').

    Args:
        df: Input DataFrame to validate.
        required: List of required column names.
        df_name: Human-readable name of the dataset for error messages.

    Raises:
        ValueError: If any required columns are missing.
    """
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(
            f"{df_name} missing required columns: {missing}. Got: {df.columns.tolist()}"
        )


def to_numeric_safe(df: pd.DataFrame, cols: List[str]) -> pd.DataFrame:
    """
    Convert selected columns to numeric dtype safely.

    Uses pandas.to_numeric(errors="coerce"), which will convert invalid
    values to NaN instead of raising errors.

    Args:
        df: DataFrame to modify.
        cols: Column names to attempt numeric conversion on.

    Returns:
        The same DataFrame with specified columns converted where possible.
    """
    for c in cols:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    return df


def merge_and_clean(
    df_audio: pd.DataFrame,
    df_spotify: pd.DataFrame,
    keep_audio_cols: Optional[List[str]] = None,
    require_popularity: bool = True
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Merge external audio-feature data with Spotify popularity data and clean the result.

    Cleaning steps include:
    - Validate required columns exist
    - Select relevant audio feature columns (optional)
    - Deduplicate both datasets by track ID
    - Inner-join on Spotify track ID ('id')
    - Convert numeric columns safely
    - Strip whitespace from text fields
    - Optionally drop rows with missing popularity
    - Final deduplication by (track_name, artist_names)

    Args:
        df_audio: External dataset containing audio features and track metadata.
        df_spotify: Spotify lookup dataset containing popularity and additional metadata.
        keep_audio_cols: If provided, keep only these audio feature columns from df_audio.
        require_popularity: If True, drop rows where popularity is missing.

    Returns:
        A tuple of:
        - df: Cleaned and merged DataFrame.
        - stats: Dictionary of row counts and merge diagnostics (e.g., match rate).

    Raises:
        ValueError: If required columns are missing in either dataset.
    """
    ensure_columns(df_audio, ["id", "track_name", "artist_names"], "External audio dataset")
    ensure_columns(df_spotify, ["id", "popularity"], "Spotify lookup dataset")

    if keep_audio_cols is not None:
        keep = ["id", "track_name", "artist_names"] + [c for c in keep_audio_cols if c in df_audio.columns]
        df_audio_use = df_audio[keep].copy()
    else:
        df_audio_use = df_audio.copy()

    df_audio_use = df_audio_use.drop_duplicates(subset=["id"])
    df_spotify_use = df_spotify.drop_duplicates(subset=["id"])

    stats: Dict[str, Any] = {
        "audio_rows": len(df_audio_use),
        "spotify_rows": len(df_spotify_use),
    }

    # Merge (intersection on Spotify track ID)
    df = df_audio_use.merge(df_spotify_use, on="id", how="inner")

    stats["merged_rows"] = len(df)
    stats["match_rate_vs_audio"] = (stats["merged_rows"] / stats["audio_rows"]) if stats["audio_rows"] else 0.0

    # Convert numeric columns
    numeric_cols = [
        "popularity",
        "danceability", "energy", "speechiness", "acousticness",
        "instrumentalness", "liveness", "valence", "loudness",
        "tempo", "duration_ms", "key", "mode", "time_signature",
        "weeks_on_chart", "streams"
    ]
    df = to_numeric_safe(df, numeric_cols)

    # Clean strings
    df["track_name"] = df["track_name"].astype(str).str.strip()
    df["artist_names"] = df["artist_names"].astype(str).str.strip()

    # Optionally require popularity
    if require_popularity:
        df = df.dropna(subset=["popularity"])

    # Final de-dupe (protect against residual metadata inconsistencies)
    df = df.drop_duplicates(subset=["track_name", "artist_names"])

    stats["final_rows"] = len(df)
    return df, stats


def main() -> None:
    """
    Entry point for the cleaning script.

    Workflow:
    1) Read raw CSV files (external audio features + Spotify lookup)
    2) Merge and clean them using merge_and_clean()
    3) Create output directory if missing
    4) Save cleaned dataset to CSV
    5) Print summary statistics for reproducibility/debugging
    """
    # Read raw files
    df_audio = pd.read_csv(SETTINGS.external_audio_path)
    df_spotify = pd.read_csv(SETTINGS.spotify_lookup_path)

    # Merge + clean
    df_clean, stats = merge_and_clean(
        df_audio=df_audio,
        df_spotify=df_spotify,
        keep_audio_cols=SETTINGS.keep_audio_cols,
        require_popularity=SETTINGS.require_popularity
    )

    # Ensure output folder exists
    import os
    os.makedirs("data/processed", exist_ok=True)

    # Save
    df_clean.to_csv(SETTINGS.output_path, index=False)

    # Print stats
    print("[INFO] Cleaning complete.")
    print(f"[INFO] Audio rows: {stats['audio_rows']}")
    print(f"[INFO] Spotify lookup rows: {stats['spotify_rows']}")
    print(f"[INFO] Merged rows (intersection): {stats['merged_rows']}")
    print(f"[INFO] Match rate vs audio: {stats['match_rate_vs_audio']:.2%}")
    print(f"[INFO] Final rows saved: {stats['final_rows']}")
    print(f"[INFO] Saved processed dataset to: {SETTINGS.output_path}")


if __name__ == "__main__":
    main()