from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

PRODUCT_FAMILY = "SEDLA"
PRODUCT_MEMBER = "SEDLA"
PRODUCT_VERSION = "1.0"
DATASET_VERSION = "1.0"
RELEASE_ID = "001"
FILL_VALUE = 65535
AOD_MAX = 50000
IMS_MAX = 10000
GRID_SIZE = 1200
MOD44W_GRID_SIZE = 4800
MOD44W_TILE_COUNT = 318
EARTH_RADIUS = 6371007.181
CHUNKS = (1, 200, 200)
DEFLATE_LEVEL = 4
OCEAN_CLASSES = (0, 6, 7)
CF_STANDARD_NAME_TABLE = "CF Standard Name Table v92"
MOD44W_DOI = "10.5067/MODIS/MOD44W.061"
TITLE = (
    "SEDLA: swath-tile estimates by deep learning of land aerosol optical "
    "depth from Terra MODIS (1 km swath tile)"
)
SUMMARY = (
    "Monthly tile containers of retained per-overpass Terra MODIS 1 km land "
    "aerosol optical depth estimates and their prediction-centred interval-mass "
    "scores, with definite-ocean pixels removed using MOD44W.061."
)
IMS_COMMENT = (
    "Prediction-centred interval-mass score based on the expected-error envelope "
    "EE(tau) = +/-(0.05 + 0.15*tau), abbreviated EE5/15 after its 0.05 absolute "
    "and 0.15 relative terms. It is not an independently calibrated probability, "
    "physical uncertainty, or universal quality flag. Interpret IMS only where "
    "AOD is valid. Raw zero is a valid quantized score."
)


@dataclass(frozen=True, slots=True)
class ReleaseConfig:
    source_root: Path
    mod44w_root: Path
    output_root: Path
    release_time: datetime
    license_text: str

    def __post_init__(self) -> None:
        if self.release_time.tzinfo is None or self.release_time.utcoffset() is None:
            raise ValueError("release_time must be timezone-aware")
        if not self.license_text.strip():
            raise ValueError("license_text must not be empty")

    @property
    def release_time_utc(self) -> datetime:
        return self.release_time.astimezone(timezone.utc)

    @property
    def release_iso(self) -> str:
        return self.release_time_utc.strftime("%Y-%m-%dT%H:%M:%SZ")
