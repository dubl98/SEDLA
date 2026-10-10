from __future__ import annotations

import csv
from contextlib import closing
from pathlib import Path
import sqlite3
import subprocess

import pyarrow as pa
import pyarrow.parquet as pq

from . import __version__
from .config import DATASET_VERSION, PRODUCT_VERSION, RELEASE_ID, ReleaseConfig
from .database import connect
from .util import atomic_path, atomic_write_json, sha256_file
from .writer import validate_completed_inventory

SOURCE_SCHEMA = pa.schema(
    [
        ("year", pa.uint16()),
        ("month", pa.uint8()),
        ("tile_id", pa.string()),
        ("nominal_time_utc", pa.timestamp("ms", tz="UTC")),
        ("source_relative_path", pa.string()),
        ("source_filename", pa.string()),
        ("source_sha256", pa.string()),
        ("source_bytes", pa.uint64()),
        ("source_aod_valid_pixels", pa.uint64()),
        ("masked_definite_ocean_pixels", pa.uint64()),
        ("retained_valid_aod_pixels", pa.uint64()),
        ("source_ims_zero_on_valid_pixels", pa.uint64()),
        ("status", pa.string()),
        ("output_relative_path", pa.string()),
        ("output_time_index", pa.int32()),
    ]
)
OUTPUT_SCHEMA = pa.schema(
    [
        ("aggregate_path", pa.string()),
        ("year", pa.uint16()),
        ("month", pa.uint8()),
        ("tile_id", pa.string()),
        ("retained_time_count", pa.uint32()),
        ("source_time_count", pa.uint32()),
        ("excluded_all_fill_time_count", pa.uint32()),
        ("source_file_count", pa.uint32()),
        ("source_bytes", pa.uint64()),
        ("output_bytes", pa.uint64()),
        ("time_coverage_start", pa.timestamp("ms", tz="UTC")),
        ("time_coverage_end", pa.timestamp("ms", tz="UTC")),
        ("source_valid_aod_pixels", pa.uint64()),
        ("masked_definite_ocean_pixels", pa.uint64()),
        ("retained_valid_aod_pixels", pa.uint64()),
        ("sha256", pa.string()),
        ("schema_version", pa.string()),
        ("normalizer_version", pa.string()),
    ]
)
CHECKSUM_SCHEMA = pa.schema(
    [
        ("relative_path", pa.string()),
        ("bytes", pa.uint64()),
        ("sha256", pa.string()),
        ("object_type", pa.string()),
    ]
)
MOD44W_SCHEMA = pa.schema(
    [
        ("year", pa.uint16()),
        ("tile_id", pa.string()),
        ("mod44w_filename", pa.string()),
        ("mod44w_sha256", pa.string()),
        ("seven_class_shape", pa.string()),
        ("upper_left_x", pa.float64()),
        ("upper_left_y", pa.float64()),
        ("lower_right_x", pa.float64()),
        ("lower_right_y", pa.float64()),
        ("definite_ocean_pixel_count", pa.uint64()),
        ("mixed_surface_pixel_count", pa.uint64()),
        ("unknown_pixel_count", pa.uint64()),
        ("grid_alignment_status", pa.string()),
    ]
)


def _write_table(path: Path, schema: pa.Schema, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = atomic_path(path)
    try:
        table = pa.Table.from_pylist(rows, schema=schema)
        pq.write_table(
            table,
            temporary,
            compression="zstd",
            version="2.6",
            use_dictionary=True,
            write_statistics=True,
            row_group_size=65536,
        )
        temporary.replace(path)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise


def _timestamp(epoch: int | None):
    if epoch is None:
        return None
    from datetime import datetime, timezone

    return datetime.fromtimestamp(epoch, timezone.utc)


def build_manifests(config: ReleaseConfig, database_path: Path) -> dict[str, int]:
    with closing(connect(database_path)) as connection:
        return _build_manifests(config, connection)


def _build_manifests(config: ReleaseConfig, connection: sqlite3.Connection) -> dict[str, int]:
    if not connection.execute("SELECT COUNT(*) FROM sources").fetchone()[0]:
        raise ValueError("cannot finalize manifests: source inventory is empty")
    failures = connection.execute(
        "SELECT COUNT(*) FROM sources WHERE status IN ('pending', 'normalization_failure')"
    ).fetchone()[0]
    incomplete = connection.execute(
        "SELECT COUNT(*) FROM outputs WHERE status != 'complete'"
    ).fetchone()[0]
    if failures or incomplete:
        raise ValueError(f"cannot finalize manifests: source_issues={failures}, incomplete_outputs={incomplete}")
    unverified_masks = connection.execute(
        """
        SELECT COUNT(*) FROM mod44w
        WHERE tile_id IN (SELECT DISTINCT tile_id FROM sources)
          AND grid_alignment_status != 'passed'
        """
    ).fetchone()[0]
    if unverified_masks:
        raise ValueError(f"cannot finalize manifests: unverified_masks={unverified_masks}")
    # Validate before replacing any existing manifests. Reuse these hashes below
    # so the monthly products are read only once during finalization.
    data_checksums = {}
    for row in connection.execute("SELECT * FROM outputs"):
        path = config.output_root / row["aggregate_path"]
        if not path.is_file():
            raise ValueError(f"completed output is missing: {path}")
        validate_completed_inventory(config, connection, row, path)
        size, digest = path.stat().st_size, sha256_file(path)
        if size != row["output_bytes"] or digest != row["sha256"]:
            raise ValueError(f"completed output hash or size mismatch: {path}")
        data_checksums[row["aggregate_path"]] = {
            "relative_path": row["aggregate_path"], "bytes": size,
            "sha256": digest, "object_type": "data",
        }
    actual_data = {p.relative_to(config.output_root).as_posix()
                   for p in config.output_root.rglob("*.nc")}
    if actual_data != set(data_checksums):
        raise ValueError("data files differ from the completed output inventory")
    manifests = config.output_root / "manifests"
    source_rows = []
    for row in connection.execute(
        "SELECT * FROM sources ORDER BY year, month, tile_id, nominal_time_epoch, relative_path"
    ):
        source_rows.append(
            {
                "year": row["year"],
                "month": row["month"],
                "tile_id": row["tile_id"],
                "nominal_time_utc": _timestamp(row["nominal_time_epoch"]),
                "source_relative_path": row["relative_path"],
                "source_filename": row["source_filename"],
                "source_sha256": row["source_sha256"],
                "source_bytes": row["source_bytes"],
                "source_aod_valid_pixels": row["source_aod_valid_pixels"],
                "masked_definite_ocean_pixels": row["masked_definite_ocean_pixels"],
                "retained_valid_aod_pixels": row["retained_valid_aod_pixels"],
                "source_ims_zero_on_valid_pixels": row["source_ims_zero_on_valid_pixels"],
                "status": row["status"],
                "output_relative_path": row["output_relative_path"],
                "output_time_index": row["output_time_index"],
            }
        )
    _write_table(manifests / "source_time_inventory.parquet", SOURCE_SCHEMA, source_rows)
    output_rows = []
    for row in connection.execute("SELECT * FROM outputs ORDER BY year, month, tile_id"):
        output_rows.append(
            {
                "aggregate_path": row["aggregate_path"],
                "year": row["year"],
                "month": row["month"],
                "tile_id": row["tile_id"],
                "retained_time_count": row["retained_time_count"],
                "source_time_count": row["source_time_count"],
                "excluded_all_fill_time_count": row["excluded_all_fill_time_count"],
                "source_file_count": row["source_file_count"],
                "source_bytes": row["source_bytes"],
                "output_bytes": row["output_bytes"],
                "time_coverage_start": _timestamp(
                    connection.execute(
                        "SELECT MIN(nominal_time_epoch) FROM sources WHERE output_relative_path = ?",
                        (row["aggregate_path"],),
                    ).fetchone()[0]
                ),
                "time_coverage_end": _timestamp(
                    connection.execute(
                        "SELECT MAX(nominal_time_epoch) FROM sources WHERE output_relative_path = ?",
                        (row["aggregate_path"],),
                    ).fetchone()[0]
                ),
                "source_valid_aod_pixels": row["source_valid_aod_pixels"],
                "masked_definite_ocean_pixels": row["masked_definite_ocean_pixels"],
                "retained_valid_aod_pixels": row["retained_valid_aod_pixels"],
                "sha256": row["sha256"],
                "schema_version": "1.0",
                "normalizer_version": __version__,
            }
        )
    _write_table(manifests / "aggregate_inventory.parquet", OUTPUT_SCHEMA, output_rows)
    mod44w_rows = [
        {
            "year": row["year"],
            "tile_id": row["tile_id"],
            "mod44w_filename": row["filename"],
            "mod44w_sha256": row["sha256"],
            "seven_class_shape": "4800x4800",
            "upper_left_x": row["upper_left_x"],
            "upper_left_y": row["upper_left_y"],
            "lower_right_x": row["lower_right_x"],
            "lower_right_y": row["lower_right_y"],
            "definite_ocean_pixel_count": row["definite_ocean_pixel_count"],
            "mixed_surface_pixel_count": row["mixed_surface_pixel_count"],
            "unknown_pixel_count": row["unknown_pixel_count"],
            "grid_alignment_status": row["grid_alignment_status"],
        }
        for row in connection.execute("SELECT * FROM mod44w ORDER BY year, tile_id")
    ]
    mod44w_manifest = manifests / "mod44w_manifest.parquet"
    source_manifest = manifests / "source_time_inventory.parquet"
    _write_table(mod44w_manifest, MOD44W_SCHEMA, mod44w_rows)
    _write_summary_csvs(connection, manifests)
    project_root = Path(__file__).resolve().parents[2]
    uv_lock = project_root / "uv.lock"
    release_manifest = manifests / "release_manifest.json"
    atomic_write_json(
        release_manifest,
        {
            "product_member": "SEDLA",
            "product_version": PRODUCT_VERSION,
            "dataset_version": DATASET_VERSION,
            "release_id": RELEASE_ID,
            "schema_version": "1.0",
            "normalizer_version": __version__,
            "normalizer_commit": _git_commit(project_root),
            "release_time_utc": config.release_iso,
            "license": config.license_text,
            "source_file_count": len(source_rows),
            "output_file_count": len(output_rows),
            "mod44w_file_count": len(mod44w_rows),
            "uv_lock_sha256": sha256_file(uv_lock),
            "source_time_inventory_sha256": sha256_file(source_manifest),
            "mod44w_manifest_sha256": sha256_file(mod44w_manifest),
        },
    )
    checksum_rows = []
    for path in sorted(config.output_root.rglob("*")):
        if not path.is_file() or path.name == "sha256sums.parquet":
            continue
        relative = path.relative_to(config.output_root).as_posix()
        if relative in data_checksums:
            checksum_rows.append(data_checksums[relative])
            continue
        checksum_rows.append(
            {
                "relative_path": relative,
                "bytes": path.stat().st_size,
                "sha256": sha256_file(path),
                "object_type": "data" if path.suffix == ".nc" else "manifest",
            }
        )
    _write_table(manifests / "sha256sums.parquet", CHECKSUM_SCHEMA, checksum_rows)
    return {
        "source_rows": len(source_rows),
        "output_rows": len(output_rows),
        "mod44w_rows": len(mod44w_rows),
    }


def _git_commit(project_root: Path) -> str:
    try:
        result = subprocess.run(
            ["git", "-C", str(project_root), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=False,
        )
    except FileNotFoundError:
        return "unknown"
    if result.returncode != 0:
        return "unknown"
    commit = result.stdout.strip()
    dirty = subprocess.run(
        ["git", "-C", str(project_root), "status", "--porcelain"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    return f"{commit}-dirty" if dirty else commit


def _write_summary_csvs(connection: sqlite3.Connection, root: Path) -> None:
    exclusions = connection.execute(
        """
        SELECT year, tile_id, COUNT(*) AS source_file_count, SUM(source_bytes) AS source_bytes
        FROM sources WHERE status = 'excluded_ocean_only_tile'
        GROUP BY year, tile_id ORDER BY year, tile_id
        """
    ).fetchall()
    _write_csv(
        root / "excluded_ocean_only_tiles.csv",
        exclusions,
        ["year", "tile_id", "source_file_count", "source_bytes"],
    )
    empty = connection.execute(
        """
        SELECT year, month, tile_id, COUNT(*) AS source_time_count
        FROM sources
        WHERE tile_id IN (SELECT tile_id FROM mod44w WHERE mod44w.year = sources.year)
        GROUP BY year, month, tile_id
        HAVING SUM(CASE WHEN status = 'retained' THEN 1 ELSE 0 END) = 0
        ORDER BY year, month, tile_id
        """
    ).fetchall()
    _write_csv(
        root / "omitted_empty_month_tiles.csv",
        empty,
        ["year", "month", "tile_id", "source_time_count"],
    )
    failures = connection.execute(
        """
        SELECT relative_path, error_code, error_message FROM sources
        WHERE status = 'normalization_failure' ORDER BY relative_path
        """
    ).fetchall()
    _write_csv(
        root / "normalization_failures.csv",
        failures,
        ["relative_path", "error_code", "error_message"],
    )
    _write_csv(
        root / "known_archive_gaps.csv",
        [],
        ["year", "relative_path", "reason"],
    )


def _write_csv(
    path: Path, rows: list[sqlite3.Row], fieldnames: list[str]
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = atomic_path(path)
    try:
        with temporary.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=fieldnames, lineterminator="\n")
            writer.writeheader()
            for row in rows:
                writer.writerow(dict(row))
        temporary.replace(path)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise
