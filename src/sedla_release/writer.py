from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import os
from pathlib import Path

import h5py
import netCDF4
import numpy as np

from .config import (
    AOD_MAX,
    CF_STANDARD_NAME_TABLE,
    CHUNKS,
    DATASET_VERSION,
    DEFLATE_LEVEL,
    EARTH_RADIUS,
    FILL_VALUE,
    GRID_SIZE,
    IMS_COMMENT,
    IMS_MAX,
    MOD44W_DOI,
    PRODUCT_FAMILY,
    PRODUCT_MEMBER,
    PRODUCT_VERSION,
    RELEASE_ID,
    SUMMARY,
    TITLE,
    ReleaseConfig,
)
from .database import connect, transaction
from .model import MaskInfo
from .mod44w import load_mask
from .source import read_source, validate_alignment
from .util import atomic_path, fsync_file, sha256_file


def _digest_arrays(aod: np.ndarray, ims: np.ndarray) -> str:
    digest = hashlib.sha256()
    digest.update(memoryview(np.ascontiguousarray(aod)).cast("B"))
    digest.update(memoryview(np.ascontiguousarray(ims)).cast("B"))
    return digest.hexdigest()


def _iso(epoch: int) -> str:
    return datetime.fromtimestamp(epoch, timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _create_dataset(
    path: Path,
    count: int,
    tile_id: str,
    first_epoch: int,
    last_epoch: int,
    projection_wkt: str,
    projection_para: str,
    geotransform: tuple[float, float, float, float, float, float],
    mod44w_name: str,
    mod44w_sha256: str,
    config: ReleaseConfig,
) -> netCDF4.Dataset:
    dataset = netCDF4.Dataset(path, "w", format="NETCDF4")
    dataset.createDimension("time", count)
    dataset.createDimension("y", GRID_SIZE)
    dataset.createDimension("x", GRID_SIZE)
    dataset.setncatts(
        {
            "Conventions": "CF-1.13, ACDD-1.3",
            "product_family": PRODUCT_FAMILY,
            "product_member": PRODUCT_MEMBER,
            "title": TITLE,
            "summary": SUMMARY,
            "product_version": PRODUCT_VERSION,
            "dataset_version": DATASET_VERSION,
            "release_id": RELEASE_ID,
            "platform": "Terra",
            "instrument": "MODIS",
            "source": (
                "Deep-learning inference from MOD021KM, MOD03, MOD35_L2 and "
                "MOD09A1 Collection 6.1 inputs; ocean masking from MOD44W.061 "
                "seven_class"
            ),
            "spatial_resolution": "926.625433 m nominal MODIS sinusoidal grid spacing",
            "tile_id": tile_id,
            "time_coverage_start": _iso(first_epoch),
            "time_coverage_end": _iso(last_epoch),
            "time_coverage_comment": (
                "Times are nominal MOD021KM range-beginning identities rather "
                "than per-pixel observation times."
            ),
            "standard_name_vocabulary": CF_STANDARD_NAME_TABLE,
            "license": config.license_text,
            "date_created": config.release_iso,
            "history": (
                f"{config.release_iso} SEDLA v1 public-schema aggregation and "
                "definite-ocean masking; retained-domain packed values preserved."
            ),
            "references": f"SEDLA data documentation; MOD44W DOI {MOD44W_DOI}",
            "mod44w_doi": MOD44W_DOI,
            "mod44w_source_file": mod44w_name,
            "mod44w_source_sha256": mod44w_sha256,
            "ocean_mask_rule": (
                "After ignoring seven_class values 250 and 253, at least one "
                "aligned 250 m subpixel is valid and all valid subpixels are in "
                "ocean classes {0,6,7}."
            ),
            "ProjectionStr": projection_wkt,
            "ProjectionPara": projection_para,
        }
    )
    time_var = dataset.createVariable("time", "i8", ("time",))
    time_var.setncatts(
        {
            "standard_name": "time",
            "long_name": "nominal MOD021KM range-beginning time inherited from source identity",
            "units": "seconds since 1970-01-01 00:00:00Z",
            "calendar": "standard",
            "axis": "T",
        }
    )
    x_var = dataset.createVariable("x", "f8", ("x",))
    x_var.setncatts(
        {
            "standard_name": "projection_x_coordinate",
            "long_name": "x coordinate of projection (pixel centre)",
            "units": "m",
            "axis": "X",
        }
    )
    y_var = dataset.createVariable("y", "f8", ("y",))
    y_var.setncatts(
        {
            "standard_name": "projection_y_coordinate",
            "long_name": "y coordinate of projection (pixel centre)",
            "units": "m",
            "axis": "Y",
        }
    )
    crs = dataset.createVariable("crs", "i4")
    crs.setncatts(
        {
            "grid_mapping_name": "sinusoidal",
            "longitude_of_projection_origin": np.float64(0),
            "false_easting": np.float64(0),
            "false_northing": np.float64(0),
            "earth_radius": np.float64(EARTH_RADIUS),
            "crs_wkt": projection_wkt,
            "spatial_ref": projection_wkt,
            "GeoTransform": " ".join(format(value, ".15g") for value in geotransform),
        }
    )
    crs.assignValue(np.int32(0))
    options = {
        "compression": "zlib",
        "complevel": DEFLATE_LEVEL,
        "shuffle": True,
        "fletcher32": False,
        "chunksizes": CHUNKS,
        "fill_value": np.uint16(FILL_VALUE),
    }
    aod = dataset.createVariable("AOD", "u2", ("time", "y", "x"), **options)
    ims = dataset.createVariable("IMS", "u2", ("time", "y", "x"), **options)
    for variable in (aod, ims):
        variable.setncatts(
            {
                "scale_factor": np.float64(0.0001),
                "add_offset": np.float64(0),
                "units": "1",
                "grid_mapping": "crs",
            }
        )
        variable.set_auto_maskandscale(False)
    aod.setncatts(
        {
            "long_name": "Aerosol optical depth at 550 nm",
            "standard_name": "atmosphere_optical_thickness_due_to_ambient_aerosol_particles",
            "valid_range": np.array([0, AOD_MAX], dtype=np.uint16),
            "ancillary_variables": "IMS",
        }
    )
    ims.setncatts(
        {
            "long_name": "Interval-mass score",
            "valid_range": np.array([0, IMS_MAX], dtype=np.uint16),
            "comment": IMS_COMMENT,
        }
    )
    gt0, gt1, _, gt3, _, gt5 = geotransform
    x_var[:] = gt0 + (np.arange(GRID_SIZE, dtype=np.float64) + 0.5) * gt1
    y_var[:] = gt3 + (np.arange(GRID_SIZE, dtype=np.float64) + 0.5) * gt5
    return dataset


def validate_output(path: Path, expected_digests: list[str] | None = None) -> None:
    with netCDF4.Dataset(path, "r") as dataset:
        if dataset.data_model != "NETCDF4":
            raise ValueError("output is not NETCDF4")
        if list(dataset.dimensions) != ["time", "y", "x"]:
            raise ValueError("unexpected output dimension order")
        if list(dataset.variables) != ["time", "x", "y", "crs", "AOD", "IMS"]:
            raise ValueError("unexpected output variable order")
        if expected_digests is not None and len(dataset.dimensions["time"]) != len(expected_digests):
            raise ValueError("unexpected time dimension length")
        times = np.asarray(dataset["time"][:], dtype=np.int64)
        if len(times) and (len(np.unique(times)) != len(times) or np.any(np.diff(times) <= 0)):
            raise ValueError("time is not unique and strictly increasing")
        if int(dataset["crs"].getValue()) != 0:
            raise ValueError("crs scalar is not initialized to zero")
        for name, maximum in (("AOD", AOD_MAX), ("IMS", IMS_MAX)):
            variable = dataset[name]
            variable.set_auto_maskandscale(False)
            if variable.dtype != np.dtype("uint16") or variable.dimensions != ("time", "y", "x"):
                raise ValueError(f"unexpected {name} schema")
            if variable.chunking() != list(CHUNKS):
                raise ValueError(f"unexpected {name} chunking")
            filters = variable.filters()
            if not filters["zlib"] or filters["complevel"] != DEFLATE_LEVEL or not filters["shuffle"] or filters["fletcher32"]:
                raise ValueError(f"unexpected {name} filters")
            if variable.getncattr("_FillValue") != np.uint16(FILL_VALUE):
                raise ValueError(f"unexpected {name} fill value")
            if variable.getncattr("valid_range").dtype != np.dtype("uint16"):
                raise ValueError(f"unexpected {name} valid_range type")
            if not isinstance(variable.getncattr("scale_factor"), np.float64) or not isinstance(variable.getncattr("add_offset"), np.float64):
                raise ValueError(f"unexpected {name} scale/offset type")
        aod = dataset["AOD"]
        ims = dataset["IMS"]
        aod.set_auto_maskandscale(False)
        ims.set_auto_maskandscale(False)
        if expected_digests is not None:
            for index, expected in enumerate(expected_digests):
                observed = _digest_arrays(np.asarray(aod[index]), np.asarray(ims[index]))
                if observed != expected:
                    raise ValueError(f"payload digest mismatch at time index {index}")
    with h5py.File(path, "r") as dataset:
        for name in ("AOD", "IMS"):
            item = dataset[name]
            if item.chunks != CHUNKS or item.compression != "gzip" or item.compression_opts != DEFLATE_LEVEL or not item.shuffle or item.fletcher32:
                raise ValueError(f"unexpected HDF5 storage for {name}")


def validate_completed_inventory(config, connection, output, destination: Path):
    """Check that a completed product still describes the current inventory."""
    sources = connection.execute(
        "SELECT * FROM sources WHERE year = ? AND month = ? AND tile_id = ?",
        (output["year"], output["month"], output["tile_id"]),
    ).fetchall()
    if len(sources) != output["source_file_count"] or any(
        row["status"] not in ("retained", "excluded_all_fill_after_mask") for row in sources
    ):
        raise ValueError("Source inventory changed; use a new database and output directory")
    mask = connection.execute(
        "SELECT * FROM mod44w WHERE year = ? AND tile_id = ?",
        (output["year"], output["tile_id"]),
    ).fetchone()
    with netCDF4.Dataset(destination) as dataset:
        if (mask is None or dataset.mod44w_source_sha256 != mask["sha256"]
                or sha256_file(config.mod44w_root / mask["filename"]) != mask["sha256"]):
            raise ValueError("MOD44W changed; use a new database and output directory")
        if dataset.date_created != config.release_iso or dataset.license != config.license_text:
            raise ValueError("Release metadata differs from the existing output")
    return sources


def build_output(
    config: ReleaseConfig,
    database_path: Path,
    aggregate_path: str,
    mask_cache: dict[str, MaskInfo] | None = None,
) -> dict[str, object]:
    connection = connect(database_path)
    output = connection.execute(
        "SELECT * FROM outputs WHERE aggregate_path = ?", (aggregate_path,)
    ).fetchone()
    if output is None:
        raise ValueError(f"unknown output: {aggregate_path}")
    if output["status"] == "blocked":
        raise ValueError(f"output blocked by source preflight failure: {aggregate_path}")
    destination = config.output_root / aggregate_path
    if output["status"] == "complete":
        try:
            if not destination.is_file() or not output["sha256"]:
                raise ValueError(f"completed output is missing: {destination}")
            observed_sha256 = sha256_file(destination)
            if observed_sha256 != output["sha256"]:
                raise ValueError(f"completed output hash mismatch: {destination}")
            sources = validate_completed_inventory(config, connection, output, destination)
            for row in sources:
                path = config.source_root / row["relative_path"]
                stat = path.stat()
                if (stat.st_size != row["source_bytes"] or stat.st_mtime_ns != row["source_mtime_ns"]
                        or sha256_file(path) != row["source_sha256"]):
                    raise ValueError(f"Source changed; use a new database and output directory: {path}")
            validate_output(destination)
        finally:
            connection.close()
        return {
            "aggregate_path": aggregate_path,
            "output_bytes": destination.stat().st_size,
            "sha256": observed_sha256,
            "retained_time_count": output["retained_time_count"],
            "skipped": True,
        }
    destination.parent.mkdir(parents=True, exist_ok=True)
    rows = connection.execute(
        """
        SELECT * FROM sources
        WHERE output_relative_path = ? AND status = 'retained'
        ORDER BY output_time_index
        """,
        (aggregate_path,),
    ).fetchall()
    if len(rows) != output["retained_time_count"]:
        raise ValueError("planned retained count mismatch")
    mask_row = connection.execute(
        "SELECT * FROM mod44w WHERE year = ? AND tile_id = ?",
        (output["year"], output["tile_id"]),
    ).fetchone()
    if mask_row is None:
        raise ValueError("missing planned MOD44W row")
    if mask_cache is not None and output["tile_id"] in mask_cache:
        mask = mask_cache[output["tile_id"]]
    else:
        mask = load_mask(
            config.mod44w_root / mask_row["filename"],
            output["tile_id"],
            output["year"],
        )
        if mask_cache is not None:
            mask_cache[output["tile_id"]] = mask
    expected_mask = (
        mask_row["sha256"],
        mask_row["upper_left_x"],
        mask_row["upper_left_y"],
        mask_row["lower_right_x"],
        mask_row["lower_right_y"],
        mask_row["definite_ocean_pixel_count"],
        mask_row["mixed_surface_pixel_count"],
        mask_row["non_ocean_pixel_count"],
        mask_row["unknown_pixel_count"],
    )
    observed_mask = (
        mask.sha256,
        mask.upper_left_x,
        mask.upper_left_y,
        mask.lower_right_x,
        mask.lower_right_y,
        mask.definite_ocean_count,
        mask.mixed_surface_count,
        mask.non_ocean_count,
        mask.unknown_count,
    )
    if observed_mask != expected_mask:
        raise ValueError("MOD44W changed after preflight")
    first_path = config.source_root / rows[0]["relative_path"]
    if sha256_file(first_path) != rows[0]["source_sha256"]:
        raise ValueError(f"source hash changed after preflight: {first_path}")
    first_data = read_source(first_path)
    validate_alignment(
        first_data.geotransform,
        mask.upper_left_x,
        mask.upper_left_y,
        mask.lower_right_x,
        mask.lower_right_y,
    )
    temporary = atomic_path(destination)
    expected_digests: list[str] = []
    try:
        dataset = _create_dataset(
            temporary,
            len(rows),
            output["tile_id"],
            rows[0]["nominal_time_epoch"],
            rows[-1]["nominal_time_epoch"],
            first_data.projection_wkt,
            first_data.projection_para,
            first_data.geotransform,
            mask.path.name,
            mask.sha256,
            config,
        )
        try:
            times = dataset["time"]
            aod = dataset["AOD"]
            ims = dataset["IMS"]
            for index, row in enumerate(rows):
                path = config.source_root / row["relative_path"]
                stat = path.stat()
                if stat.st_size != row["source_bytes"] or stat.st_mtime_ns != row["source_mtime_ns"]:
                    raise ValueError(f"source changed after preflight: {path}")
                if index and sha256_file(path) != row["source_sha256"]:
                    raise ValueError(f"source hash changed after preflight: {path}")
                data = first_data if index == 0 else read_source(path)
                if data.projection_wkt != first_data.projection_wkt or data.projection_para != first_data.projection_para:
                    raise ValueError(f"source projection changed after preflight: {path}")
                valid = data.aod_raw != FILL_VALUE
                release_valid = valid & ~mask.definite_ocean
                if not release_valid.any():
                    raise ValueError(f"planned retained source became empty: {path}")
                aod_out = data.aod_raw.copy()
                ims_out = data.ims_raw.copy()
                aod_out[~release_valid] = FILL_VALUE
                ims_out[~release_valid] = FILL_VALUE
                times[index] = np.int64(row["nominal_time_epoch"])
                aod[index] = aod_out
                ims[index] = ims_out
                expected_digests.append(_digest_arrays(aod_out, ims_out))
        finally:
            dataset.close()
        validate_output(temporary, expected_digests)
        fsync_file(temporary)
        digest = sha256_file(temporary)
        output_bytes = temporary.stat().st_size
        if destination.exists():
            existing_digest = sha256_file(destination)
            if existing_digest == digest:
                temporary.unlink()
            else:
                raise FileExistsError(f"existing output differs: {destination}")
        else:
            os.replace(temporary, destination)
        with transaction(connection):
            connection.execute(
                """
                UPDATE outputs SET output_bytes = ?, sha256 = ?, status = 'complete',
                                   error_message = NULL
                WHERE aggregate_path = ?
                """,
                (output_bytes, digest, aggregate_path),
            )
        return {
            "aggregate_path": aggregate_path,
            "output_bytes": output_bytes,
            "sha256": digest,
            "retained_time_count": len(rows),
        }
    except BaseException as exc:
        temporary.unlink(missing_ok=True)
        with transaction(connection):
            connection.execute(
                "UPDATE outputs SET status = 'failed', error_message = ? WHERE aggregate_path = ?",
                (str(exc)[:2000], aggregate_path),
            )
        raise
    finally:
        connection.close()
