from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path


@dataclass(frozen=True, slots=True)
class SourceIdentity:
    path: Path
    relative_path: str
    year: int
    month: int
    doy: int
    tile_id: str
    nominal_time: datetime


@dataclass(frozen=True, slots=True)
class MaskInfo:
    path: Path
    tile_id: str
    sha256: str
    definite_ocean: object
    definite_ocean_count: int
    mixed_surface_count: int
    non_ocean_count: int
    unknown_count: int
    upper_left_x: float
    upper_left_y: float
    lower_right_x: float
    lower_right_y: float
