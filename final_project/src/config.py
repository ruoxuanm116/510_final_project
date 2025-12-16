from dataclasses import dataclass
from typing import Optional


@dataclass
class Settings:
    external_audio_csv: str
    sample_size: Optional[int]
    market: str


SETTINGS = Settings(
    external_audio_csv="data/raw/audio_features_external.csv",
    sample_size=1000,
    market="US",
)