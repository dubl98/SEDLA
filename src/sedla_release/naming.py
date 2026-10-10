from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path
import re

from .config import RELEASE_ID
from .model import SourceIdentity

SOURCE_RE = re.compile(
    r"^(?P<year>\d{4})(?P<doy>\d{3})(?P<hour>\d{2})(?P<minute>\d{2})\."
    r"(?P<tile>H\d{2}V\d{2})\.nc$"
)
MOD44W_RE = re.compile(
    r"^MOD44W\.A(?P<year>\d{4})001\.(?P<tile>h\d{2}v\d{2})\.061\."
    r"(?P<production>\d+)\.hdf$",
    re.IGNORECASE,
)


def parse_source_path(path: Path, source_root: Path) -> SourceIdentity:
    match = SOURCE_RE.fullmatch(path.name)
    if match is None:
        raise ValueError(f"invalid source filename: {path}")
    year = int(match["year"])
    doy = int(match["doy"])
    hour = int(match["hour"])
    minute = int(match["minute"])
    if path.parent.name != f"{doy:03d}":
        raise ValueError(f"DOY directory mismatch: {path}")
    if hour > 23 or minute > 59:
        raise ValueError(f"invalid source time: {path}")
    first = datetime(year, 1, 1, tzinfo=timezone.utc)
    nominal_time = first + timedelta(days=doy - 1, hours=hour, minutes=minute)
    if doy < 1 or nominal_time.year != year:
        raise ValueError(f"invalid source DOY: {path}")
    return SourceIdentity(
        path=path,
        relative_path=path.relative_to(source_root).as_posix(),
        year=year,
        month=nominal_time.month,
        doy=doy,
        tile_id=match["tile"],
        nominal_time=nominal_time,
    )


def output_name(year: int, month: int, tile_id: str) -> str:
    return f"SEDLA.M{year:04d}{month:02d}.{tile_id}.{RELEASE_ID}.nc"


def output_relative_path(year: int, month: int, tile_id: str) -> str:
    return f"data/{year:04d}/{month:02d}/{output_name(year, month, tile_id)}"


def parse_mod44w_name(path: Path) -> tuple[int, str]:
    match = MOD44W_RE.fullmatch(path.name)
    if match is None:
        raise ValueError(f"invalid MOD44W filename: {path}")
    return int(match["year"]), match["tile"].upper()
