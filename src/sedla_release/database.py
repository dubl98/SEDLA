from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
import sqlite3
from typing import Iterator

SCHEMA = """
PRAGMA journal_mode=WAL;
PRAGMA synchronous=FULL;
PRAGMA foreign_keys=ON;
CREATE TABLE IF NOT EXISTS sources (
    relative_path TEXT PRIMARY KEY,
    source_filename TEXT NOT NULL,
    year INTEGER NOT NULL,
    month INTEGER NOT NULL,
    doy INTEGER NOT NULL,
    tile_id TEXT NOT NULL,
    nominal_time_epoch INTEGER NOT NULL,
    source_bytes INTEGER NOT NULL,
    source_mtime_ns INTEGER NOT NULL,
    inventory_generation TEXT NOT NULL DEFAULT '',
    source_sha256 TEXT,
    source_aod_valid_pixels INTEGER,
    masked_definite_ocean_pixels INTEGER,
    retained_valid_aod_pixels INTEGER,
    source_ims_zero_on_valid_pixels INTEGER,
    status TEXT NOT NULL DEFAULT 'pending',
    error_code TEXT,
    error_message TEXT,
    output_relative_path TEXT,
    output_time_index INTEGER,
    UNIQUE(tile_id, nominal_time_epoch)
);
CREATE INDEX IF NOT EXISTS sources_group_idx
ON sources(year, month, tile_id, nominal_time_epoch);
CREATE INDEX IF NOT EXISTS sources_status_idx ON sources(status);
CREATE TABLE IF NOT EXISTS mod44w (
    year INTEGER NOT NULL,
    tile_id TEXT NOT NULL,
    relative_path TEXT NOT NULL,
    filename TEXT NOT NULL,
    sha256 TEXT NOT NULL,
    upper_left_x REAL NOT NULL,
    upper_left_y REAL NOT NULL,
    lower_right_x REAL NOT NULL,
    lower_right_y REAL NOT NULL,
    definite_ocean_pixel_count INTEGER NOT NULL,
    mixed_surface_pixel_count INTEGER NOT NULL,
    non_ocean_pixel_count INTEGER NOT NULL,
    unknown_pixel_count INTEGER NOT NULL,
    grid_alignment_status TEXT NOT NULL,
    PRIMARY KEY(year, tile_id)
);
CREATE TABLE IF NOT EXISTS outputs (
    aggregate_path TEXT PRIMARY KEY,
    year INTEGER NOT NULL,
    month INTEGER NOT NULL,
    tile_id TEXT NOT NULL,
    retained_time_count INTEGER NOT NULL,
    source_time_count INTEGER NOT NULL,
    excluded_all_fill_time_count INTEGER NOT NULL,
    source_file_count INTEGER NOT NULL,
    source_bytes INTEGER NOT NULL,
    output_bytes INTEGER,
    time_coverage_start TEXT NOT NULL,
    time_coverage_end TEXT NOT NULL,
    source_valid_aod_pixels INTEGER NOT NULL,
    masked_definite_ocean_pixels INTEGER NOT NULL,
    retained_valid_aod_pixels INTEGER NOT NULL,
    sha256 TEXT,
    status TEXT NOT NULL DEFAULT 'planned',
    error_message TEXT,
    UNIQUE(year, month, tile_id)
);
CREATE TABLE IF NOT EXISTS metadata (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
"""


def connect(path: Path) -> sqlite3.Connection:
    path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(path, timeout=120)
    connection.row_factory = sqlite3.Row
    connection.executescript(SCHEMA)
    return connection


@contextmanager
def transaction(connection: sqlite3.Connection) -> Iterator[sqlite3.Connection]:
    try:
        connection.execute("BEGIN IMMEDIATE")
        yield connection
        connection.commit()
    except BaseException:
        connection.rollback()
        raise
