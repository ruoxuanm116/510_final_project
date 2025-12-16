from typing import List, Dict, Any
import pandas as pd

from spotipy import Spotify
from spotipy.oauth2 import SpotifyClientCredentials
from spotipy.exceptions import SpotifyException

from config import SETTINGS


def make_client() -> Spotify:
    """
    Create and return an authenticated Spotify client using the
    Client Credentials authentication flow.

    Returns:
        An authenticated Spotipy Spotify client instance.
    """
    return Spotify(auth_manager=SpotifyClientCredentials())


def fetch_popularity_by_ids(
    sp: Spotify,
    ids: List[str],
    market: str = "US"
) -> pd.DataFrame:
    """
    Fetch Spotify popularity and metadata for a list of track IDs.

    Track IDs are queried in batches of 50 to comply with Spotify Web API
    rate limits. For each valid track, the function extracts popularity
    score and selected metadata fields.

    Args:
        sp: Authenticated Spotify client.
        ids: List of Spotify track IDs to query.
        market: Market code used for Spotify track availability (default: "US").

    Returns:
        A pandas DataFrame containing Spotify track metadata, including:
        - id
        - spotify_track_name
        - spotify_artist_name
        - popularity
        - release_year
        - duration_ms
        - explicit

    Notes:
        Failed API batches are skipped with a warning message, allowing
        the pipeline to continue running.
    """
    rows: List[Dict[str, Any]] = []
    batch_size = 50  # Spotify API limit

    for i in range(0, len(ids), batch_size):
        batch = ids[i:i + batch_size]

        try:
            response = sp.tracks(batch, market=market)
        except SpotifyException as e:
            print(f"[WARN] Failed batch {i}-{i + batch_size}: {e}")
            continue

        for item in response.get("tracks", []):
            if not item:
                continue

            album = item.get("album") or {}
            release_date = album.get("release_date", "")
            release_year = release_date[:4] if release_date else None

            artists = item.get("artists", [])
            artist_name = artists[0]["name"] if artists else None

            rows.append({
                "id": item.get("id"),
                "spotify_track_name": item.get("name"),
                "spotify_artist_name": artist_name,
                "popularity": item.get("popularity"),
                "release_year": release_year,
                "duration_ms": item.get("duration_ms"),
                "explicit": item.get("explicit"),
            })

        if i % 200 == 0:
            print(f"[INFO] Processed {i}/{len(ids)} track IDs")

    return pd.DataFrame(rows)


def main() -> None:
    """
    Main entry point for retrieving Spotify popularity data.

    Workflow:
    1) Create authenticated Spotify client
    2) Load external dataset containing Spotify track IDs
    3) Extract unique track IDs (optionally apply sampling)
    4) Query Spotify Web API for popularity and metadata
    5) Save raw Spotify lookup results to CSV
    """
    sp = make_client()

    # 1) Load external dataset
    df_ext = pd.read_csv(SETTINGS.external_audio_csv)

    if "id" not in df_ext.columns:
        raise ValueError(
            "External dataset must contain 'id' column (Spotify track ID)."
        )

    # 2) Extract unique track IDs
    track_ids = (
        df_ext["id"]
        .dropna()
        .astype(str)
        .unique()
        .tolist()
    )

    if SETTINGS.sample_size is not None:
        track_ids = track_ids[:SETTINGS.sample_size]

    print(f"[INFO] Total track IDs to query: {len(track_ids)}")

    if not track_ids:
        raise RuntimeError("No valid Spotify track IDs found.")

    # 3) Fetch popularity
    df_spotify = fetch_popularity_by_ids(
        sp,
        track_ids,
        market=SETTINGS.market
    )

    if df_spotify.empty:
        raise RuntimeError("Spotify API returned no track data.")

    # 4) Save raw Spotify lookup
    output_path = "data/raw/spotify_lookup_raw.csv"
    df_spotify.to_csv(output_path, index=False)

    print(f"[INFO] Saved Spotify popularity data to {output_path}")
    print(f"[INFO] Rows saved: {len(df_spotify)}")


if __name__ == "__main__":
    main()