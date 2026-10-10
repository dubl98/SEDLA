from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
import time

from .config import FILL_VALUE, MOD44W_TILE_COUNT, ReleaseConfig
from .database import connect, transaction
from .mod44w import load_mask
from .naming import output_relative_path
from .source import read_source, validate_alignment
from .util import sha256_file
from .writer import build_output


def direct_normalize(
    config: ReleaseConfig,
    database_path: Path,
    *,
    year: int = 2020,
    shard_index: int = 0,
    shard_count: int = 1,
) -> dict[str, int]:
    if shard_count < 1 or not 0 <= shard_index < shard_count:
        raise ValueError("invalid shard index/count")
    connection = connect(database_path)
    mask_count = connection.execute(
        "SELECT COUNT(*) FROM mod44w WHERE year = ?", (year,)
    ).fetchone()[0]
    if mask_count != MOD44W_TILE_COUNT:
        connection.close()
        raise ValueError(
            f"MOD44W inventory must contain {MOD44W_TILE_COUNT} tiles before normalization; "
            "run inventory-masks first"
        )
    groups = connection.execute(
        """
        SELECT year, month, tile_id FROM sources
        WHERE year = ?
        GROUP BY year, month, tile_id
        ORDER BY tile_id, month
        """,
        (year,),
    ).fetchall()[shard_index::shard_count]
    connection.close()
    mask_cache = {}
    built = omitted = excluded_tiles = failed = 0
    started = time.perf_counter()
    for index, group in enumerate(groups, start=1):
        tile_id = group["tile_id"]
        month = group["month"]
        aggregate_path = output_relative_path(year, month, tile_id)
        state = connect(database_path)
        existing = state.execute(
            "SELECT status FROM outputs WHERE aggregate_path = ?", (aggregate_path,)
        ).fetchone()
        state.close()
        try:
            if existing is not None and existing["status"] == "complete":
                build_output(config, database_path, aggregate_path, mask_cache)
                status = "complete"
            else:
                status = _prepare_group(
                    config,
                    database_path,
                    year,
                    month,
                    tile_id,
                    mask_cache,
                )
            if status == "excluded_ocean_only_tile":
                excluded_tiles += 1
            elif status == "omitted_empty_month_tile":
                omitted += 1
            elif status != "complete":
                result = build_output(
                    config,
                    database_path,
                    aggregate_path,
                    mask_cache,
                )
                if not result.get("skipped"):
                    built += 1
        except Exception:
            failed += 1
            raise
        elapsed = time.perf_counter() - started
        print(
            f"group {index}/{len(groups)} {year}-{month:02d} {tile_id} "
            f"built={built} omitted={omitted} excluded_tiles={excluded_tiles} "
            f"failed={failed} rate={index / elapsed:.3f}/s",
            flush=True,
        )
    return {
        "groups": len(groups),
        "built": built,
        "omitted": omitted,
        "excluded_ocean_only_tile_groups": excluded_tiles,
        "failed": failed,
    }


def _prepare_group(
    config: ReleaseConfig,
    database_path: Path,
    year: int,
    month: int,
    tile_id: str,
    mask_cache: dict,
) -> str:
    connection = connect(database_path)
    mask_row = connection.execute(
        "SELECT * FROM mod44w WHERE year = ? AND tile_id = ?", (year, tile_id)
    ).fetchone()
    source_rows = connection.execute(
        """
        SELECT * FROM sources WHERE year = ? AND month = ? AND tile_id = ?
        ORDER BY nominal_time_epoch, relative_path
        """,
        (year, month, tile_id),
    ).fetchall()
    if not source_rows:
        connection.close()
        raise ValueError(f"empty source group {year}-{month:02d} {tile_id}")
    if mask_row is None:
        updates = []
        for row in source_rows:
            path = config.source_root / row["relative_path"]
            digest, source_valid, ims_zero = _inspect_source(
                path, row, compute_hash=True
            )
            updates.append(
                (
                    digest,
                    source_valid,
                    None,
                    None,
                    ims_zero,
                    "excluded_ocean_only_tile",
                    None,
                    None,
                    None,
                    None,
                    row["relative_path"],
                )
            )
        _apply_group_updates(connection, updates)
        connection.close()
        return "excluded_ocean_only_tile"
    if tile_id not in mask_cache:
        mask_cache[tile_id] = load_mask(
            config.mod44w_root / mask_row["filename"], tile_id, year
        )
    mask = mask_cache[tile_id]
    if mask.sha256 != mask_row["sha256"]:
        connection.close()
        raise ValueError(f"MOD44W changed after inventory: {tile_id}")
    updates = []
    retained_rows = []
    projection_wkt = projection_para = None
    for row in source_rows:
        path = config.source_root / row["relative_path"]
        digest, source_valid, ims_zero, data = _inspect_source(
            path,
            row,
            with_data=True,
            compute_hash=row["source_sha256"] is None,
        )
        if projection_wkt is None:
            projection_wkt = data.projection_wkt
            projection_para = data.projection_para
        elif data.projection_wkt != projection_wkt or data.projection_para != projection_para:
            connection.close()
            raise ValueError(f"projection differs in {year}-{month:02d} {tile_id}")
        validate_alignment(
            data.geotransform,
            mask.upper_left_x,
            mask.upper_left_y,
            mask.lower_right_x,
            mask.lower_right_y,
        )
        valid = data.aod_raw != FILL_VALUE
        release_valid = valid & ~mask.definite_ocean
        retained_pixels = int(release_valid.sum())
        masked_pixels = int((valid & mask.definite_ocean).sum())
        status = "retained" if retained_pixels else "excluded_all_fill_after_mask"
        updates.append(
            (
                digest,
                source_valid,
                masked_pixels,
                retained_pixels,
                ims_zero,
                status,
                None,
                None,
                None,
                None,
                row["relative_path"],
            )
        )
        if status == "retained":
            retained_rows.append(row)
    _apply_group_updates(connection, updates)
    with transaction(connection):
        connection.execute(
            "UPDATE mod44w SET grid_alignment_status = 'passed' WHERE year = ? AND tile_id = ?",
            (year, tile_id),
        )
        aggregate_path = output_relative_path(year, month, tile_id)
        connection.execute(
            "DELETE FROM outputs WHERE year = ? AND month = ? AND tile_id = ?",
            (year, month, tile_id),
        )
        if retained_rows:
            retained_count = len(retained_rows)
            excluded_count = len(source_rows) - retained_count
            first_epoch = retained_rows[0]["nominal_time_epoch"]
            last_epoch = retained_rows[-1]["nominal_time_epoch"]
            connection.execute(
                """
                INSERT INTO outputs(
                    aggregate_path, year, month, tile_id, retained_time_count,
                    source_time_count, excluded_all_fill_time_count,
                    source_file_count, source_bytes, time_coverage_start,
                    time_coverage_end, source_valid_aod_pixels,
                    masked_definite_ocean_pixels, retained_valid_aod_pixels,
                    status
                ) SELECT ?, ?, ?, ?, ?, ?, ?, ?, SUM(source_bytes), ?, ?,
                         SUM(source_aod_valid_pixels),
                         SUM(masked_definite_ocean_pixels),
                         SUM(retained_valid_aod_pixels), 'planned'
                  FROM sources WHERE year = ? AND month = ? AND tile_id = ?
                """,
                (
                    aggregate_path,
                    year,
                    month,
                    tile_id,
                    retained_count,
                    len(source_rows),
                    excluded_count,
                    len(source_rows),
                    _iso(first_epoch),
                    _iso(last_epoch),
                    year,
                    month,
                    tile_id,
                ),
            )
            connection.executemany(
                """
                UPDATE sources SET output_relative_path = ?, output_time_index = ?
                WHERE relative_path = ?
                """,
                [
                    (aggregate_path, output_index, row["relative_path"])
                    for output_index, row in enumerate(retained_rows)
                ],
            )
    connection.close()
    return "planned" if retained_rows else "omitted_empty_month_tile"


def _inspect_source(
    path: Path, row, with_data: bool = False, compute_hash: bool = False
):
    stat = path.stat()
    if stat.st_size != row["source_bytes"] or stat.st_mtime_ns != row["source_mtime_ns"]:
        raise ValueError(f"source changed after inventory: {path}")
    digest = row["source_sha256"]
    if compute_hash:
        digest = sha256_file(path)
        if row["source_sha256"] is not None and digest != row["source_sha256"]:
            raise ValueError(f"source hash changed after preflight: {path}")
    data = read_source(path)
    valid = data.aod_raw != FILL_VALUE
    result = (digest, int(valid.sum()), int((valid & (data.ims_raw == 0)).sum()))
    return (*result, data) if with_data else result


def _apply_group_updates(connection, updates) -> None:
    with transaction(connection):
        connection.executemany(
            """
            UPDATE sources SET
                source_sha256 = ?, source_aod_valid_pixels = ?,
                masked_definite_ocean_pixels = ?, retained_valid_aod_pixels = ?,
                source_ims_zero_on_valid_pixels = ?, status = ?, error_code = ?,
                error_message = ?, output_relative_path = ?, output_time_index = ?
            WHERE relative_path = ?
            """,
            updates,
        )


def _iso(epoch: int) -> str:
    return datetime.fromtimestamp(epoch, timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
