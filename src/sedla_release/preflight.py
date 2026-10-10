from __future__ import annotations

from pathlib import Path
import sqlite3
from uuid import uuid4

from .database import connect, transaction
from .mod44w import discover_mod44w, load_mask
from .naming import parse_source_path


def inventory_sources(
    source_root: Path,
    database_path: Path,
    *,
    tile: str | None = None,
    month: int | None = None,
) -> dict[str, int]:
    connection = connect(database_path)
    normalized_root = str(source_root.resolve())
    recorded_root = connection.execute(
        "SELECT value FROM metadata WHERE key = 'source_root'"
    ).fetchone()
    if recorded_root is not None and recorded_root[0] != normalized_root:
        raise ValueError(
            f"database source_root is {recorded_root[0]!r}, not {normalized_root!r}"
        )
    with transaction(connection):
        connection.execute(
            "INSERT OR REPLACE INTO metadata(key, value) VALUES ('source_root', ?)",
            (normalized_root,),
        )
    generation = uuid4().hex
    inserted = 0
    seen: set[tuple[str, int]] = set()
    rows: list[tuple[object, ...]] = []
    for day in sorted(source_root.iterdir()):
        if not day.is_dir():
            continue
        for path in sorted(day.glob("*.nc")):
            identity = parse_source_path(path, source_root)
            if tile is not None and identity.tile_id != tile:
                continue
            if month is not None and identity.month != month:
                continue
            epoch = int(identity.nominal_time.timestamp())
            key = identity.tile_id, epoch
            if key in seen:
                raise ValueError(f"duplicate tile/time: {key}")
            seen.add(key)
            stat = path.stat()
            rows.append(
                (
                    identity.relative_path,
                    path.name,
                    identity.year,
                    identity.month,
                    identity.doy,
                    identity.tile_id,
                    epoch,
                    stat.st_size,
                    stat.st_mtime_ns,
                    generation,
                )
            )
            if len(rows) >= 5000:
                _upsert_inventory_rows(connection, rows)
                inserted += len(rows)
                rows.clear()
                print(f"inventory {inserted:,}", flush=True)
    if rows:
        _upsert_inventory_rows(connection, rows)
        inserted += len(rows)
    clauses = ["inventory_generation != ?"]
    parameters: list[object] = [generation]
    if tile is not None:
        clauses.append("tile_id = ?")
        parameters.append(tile)
    if month is not None:
        clauses.append("month = ?")
        parameters.append(month)
    with transaction(connection):
        removed = connection.execute(
            f"DELETE FROM sources WHERE {' AND '.join(clauses)}", parameters
        ).rowcount
    connection.close()
    return {
        "source_files": inserted,
        "unique_tile_times": len(seen),
        "stale_rows_removed": removed,
    }


def _upsert_inventory_rows(
    connection: sqlite3.Connection, rows: list[tuple[object, ...]]
) -> None:
    changed = "sources.source_bytes != excluded.source_bytes OR sources.source_mtime_ns != excluded.source_mtime_ns"
    with transaction(connection):
        connection.executemany(
            f"""
            INSERT INTO sources(
                relative_path, source_filename, year, month, doy, tile_id,
                nominal_time_epoch, source_bytes, source_mtime_ns,
                inventory_generation
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(relative_path) DO UPDATE SET
                source_filename = excluded.source_filename,
                year = excluded.year,
                month = excluded.month,
                doy = excluded.doy,
                tile_id = excluded.tile_id,
                nominal_time_epoch = excluded.nominal_time_epoch,
                inventory_generation = excluded.inventory_generation,
                source_bytes = excluded.source_bytes,
                source_mtime_ns = excluded.source_mtime_ns,
                source_sha256 = CASE WHEN {changed} THEN NULL ELSE sources.source_sha256 END,
                source_aod_valid_pixels = CASE WHEN {changed} THEN NULL ELSE sources.source_aod_valid_pixels END,
                masked_definite_ocean_pixels = CASE WHEN {changed} THEN NULL ELSE sources.masked_definite_ocean_pixels END,
                retained_valid_aod_pixels = CASE WHEN {changed} THEN NULL ELSE sources.retained_valid_aod_pixels END,
                source_ims_zero_on_valid_pixels = CASE WHEN {changed} THEN NULL ELSE sources.source_ims_zero_on_valid_pixels END,
                status = CASE WHEN {changed} THEN 'pending' ELSE sources.status END,
                error_code = CASE WHEN {changed} THEN NULL ELSE sources.error_code END,
                error_message = CASE WHEN {changed} THEN NULL ELSE sources.error_message END,
                output_relative_path = CASE WHEN {changed} THEN NULL ELSE sources.output_relative_path END,
                output_time_index = CASE WHEN {changed} THEN NULL ELSE sources.output_time_index END
            """,
            rows,
        )


def inventory_masks(mod44w_root: Path, database_path: Path, year: int = 2020) -> dict[str, int]:
    connection = connect(database_path)
    paths = discover_mod44w(mod44w_root, year)
    rows = []
    for index, (tile_id, path) in enumerate(sorted(paths.items()), start=1):
        mask = load_mask(path, tile_id, year)
        rows.append(
            (
                year,
                tile_id,
                path.name,
                path.name,
                mask.sha256,
                mask.upper_left_x,
                mask.upper_left_y,
                mask.lower_right_x,
                mask.lower_right_y,
                mask.definite_ocean_count,
                mask.mixed_surface_count,
                mask.non_ocean_count,
                mask.unknown_count,
                "passed",
            )
        )
        if index % 25 == 0 or index == len(paths):
            print(f"MOD44W {index}/{len(paths)}", flush=True)
    with transaction(connection):
        connection.execute("DELETE FROM mod44w WHERE year = ?", (year,))
        connection.executemany(
            """
            INSERT INTO mod44w VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            rows,
        )
    connection.close()
    return {"mod44w_tiles": len(rows)}
