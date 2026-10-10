from __future__ import annotations

from pathlib import Path
import re

import h5py
import netCDF4
import numpy as np
import pyarrow.parquet as pq

from .config import AOD_MAX, CHUNKS, FILL_VALUE, IMS_MAX, RELEASE_ID
from .util import sha256_file

OUTPUT_RE = re.compile(
    r"^SEDLA\.M(?P<year>\d{4})(?P<month>\d{2})\."
    r"(?P<tile>H\d{2}V\d{2})\.(?P<release>\d{3})\.nc$"
)


def validate_release(root: Path, expected_source_count: int | None = None) -> dict[str, int]:
    manifests = root / "manifests"
    aggregate = pq.read_table(manifests / "aggregate_inventory.parquet").to_pylist()
    source = pq.read_table(manifests / "source_time_inventory.parquet")
    checksums = pq.read_table(manifests / "sha256sums.parquet").to_pylist()
    if len({row["aggregate_path"] for row in aggregate}) != len(aggregate):
        raise ValueError("duplicate aggregate_path")
    if expected_source_count is not None and source.num_rows != expected_source_count:
        raise ValueError(f"unexpected source row count: {source.num_rows}")
    if len({row["relative_path"] for row in checksums}) != len(checksums):
        raise ValueError("duplicate checksum relative_path")
    checksum_index = {row["relative_path"]: row for row in checksums}
    actual_paths = {path.relative_to(root).as_posix() for path in root.rglob("*")
                    if path.is_file() and path != manifests / "sha256sums.parquet"}
    if actual_paths != set(checksum_index):
        raise ValueError("checksum inventory differs from release files")
    # NetCDF checksums are verified together with the aggregate inventory below.
    for relative, checksum in checksum_index.items():
        path = root / relative
        if path.suffix != ".nc" and (
            path.stat().st_size != checksum["bytes"] or sha256_file(path) != checksum["sha256"]
        ):
            raise ValueError(f"manifest checksum mismatch: {relative}")
    files = sorted(root.rglob("*.nc"))
    if len(files) != len(aggregate):
        raise ValueError(f"file/manifest count mismatch: {len(files)} != {len(aggregate)}")
    aggregate_index = {row["aggregate_path"]: row for row in aggregate}
    total_bytes = 0
    for index, path in enumerate(files, start=1):
        relative = path.relative_to(root).as_posix()
        row = aggregate_index.get(relative)
        if row is None:
            raise ValueError(f"unmanifested output: {relative}")
        match = OUTPUT_RE.fullmatch(path.name)
        if match is None:
            raise ValueError(f"invalid output name: {relative}")
        year = int(match["year"])
        month = int(match["month"])
        tile = match["tile"]
        if (
            year != 2020
            or year != row["year"]
            or month != row["month"]
            or tile != row["tile_id"]
            or match["release"] != RELEASE_ID
            or path.parent.name != f"{month:02d}"
            or path.parent.parent.name != f"{year:04d}"
        ):
            raise ValueError(f"output identity mismatch: {relative}")
        size = path.stat().st_size
        if size != row["output_bytes"]:
            raise ValueError(f"output size mismatch: {relative}")
        checksum = checksum_index.get(relative)
        if checksum is None or checksum["bytes"] != size:
            raise ValueError(f"checksum inventory mismatch: {relative}")
        digest = sha256_file(path)
        if digest != row["sha256"] or digest != checksum["sha256"]:
            raise ValueError(f"output hash mismatch: {relative}")
        _validate_netcdf(path, row)
        total_bytes += size
        if index % 100 == 0 or index == len(files):
            print(f"validated {index}/{len(files)}", flush=True)
    part_files = list(root.rglob("*.part.*"))
    if part_files:
        raise ValueError(f"temporary files remain: {part_files[:10]}")
    return {"files": len(files), "bytes": total_bytes, "source_rows": source.num_rows}


def _validate_netcdf(path: Path, row: dict[str, object]) -> None:
    with netCDF4.Dataset(path, "r") as dataset:
        if dataset.data_model != "NETCDF4":
            raise ValueError(f"not NETCDF4: {path}")
        if list(dataset.dimensions) != ["time", "y", "x"]:
            raise ValueError(f"dimension mismatch: {path}")
        if list(dataset.variables) != ["time", "x", "y", "crs", "AOD", "IMS"]:
            raise ValueError(f"variable mismatch: {path}")
        if len(dataset.dimensions["time"]) != row["retained_time_count"]:
            raise ValueError(f"time count mismatch: {path}")
        if len(dataset.dimensions["x"]) != 1200 or len(dataset.dimensions["y"]) != 1200:
            raise ValueError(f"grid shape mismatch: {path}")
        if dataset.tile_id != row["tile_id"] or dataset.release_id != RELEASE_ID:
            raise ValueError(f"global identity mismatch: {path}")
        if dataset.time_coverage_start != row["time_coverage_start"].strftime("%Y-%m-%dT%H:%M:%SZ"):
            raise ValueError(f"time coverage start mismatch: {path}")
        if dataset.time_coverage_end != row["time_coverage_end"].strftime("%Y-%m-%dT%H:%M:%SZ"):
            raise ValueError(f"time coverage end mismatch: {path}")
        times = np.asarray(dataset["time"][:], dtype=np.int64)
        if len(np.unique(times)) != len(times) or np.any(np.diff(times) <= 0):
            raise ValueError(f"non-monotonic time: {path}")
        x = np.asarray(dataset["x"][:], dtype=np.float64)
        y = np.asarray(dataset["y"][:], dtype=np.float64)
        if not np.isfinite(x).all() or not np.isfinite(y).all() or np.any(np.diff(x) <= 0) or np.any(np.diff(y) >= 0):
            raise ValueError(f"invalid projected coordinates: {path}")
        if int(dataset["crs"].getValue()) != 0:
            raise ValueError(f"invalid crs scalar: {path}")
        crs = dataset["crs"]
        if crs.grid_mapping_name != "sinusoidal" or not hasattr(crs, "longitude_of_projection_origin"):
            raise ValueError(f"invalid CF grid mapping: {path}")
        if not np.isclose(crs.earth_radius, 6371007.181, atol=1e-9, rtol=0):
            raise ValueError(f"invalid earth radius: {path}")
        for name, maximum in (("AOD", AOD_MAX), ("IMS", IMS_MAX)):
            variable = dataset[name]
            if variable.dtype != np.dtype("uint16") or variable.dimensions != ("time", "y", "x"):
                raise ValueError(f"invalid {name} schema: {path}")
            if variable.chunking() != list(CHUNKS):
                raise ValueError(f"invalid {name} chunking: {path}")
            filters = variable.filters()
            if not filters["zlib"] or filters["complevel"] != 4 or not filters["shuffle"] or filters["fletcher32"]:
                raise ValueError(f"invalid {name} filters: {path}")
            if variable.getncattr("_FillValue") != np.uint16(FILL_VALUE):
                raise ValueError(f"invalid {name} fill: {path}")
            if variable.getncattr("valid_range").dtype != np.dtype("uint16"):
                raise ValueError(f"invalid {name} range type: {path}")
            if not np.array_equal(variable.getncattr("valid_range"), [0, maximum]):
                raise ValueError(f"invalid {name} valid range: {path}")
            if not isinstance(variable.getncattr("scale_factor"), np.float64) or not isinstance(variable.getncattr("add_offset"), np.float64):
                raise ValueError(f"invalid {name} scale type: {path}")
            if variable.scale_factor != 0.0001 or variable.add_offset != 0.0:
                raise ValueError(f"invalid {name} packing values: {path}")
    with h5py.File(path, "r") as dataset:
        for name in ("AOD", "IMS"):
            item = dataset[name]
            if item.chunks != CHUNKS or item.compression != "gzip" or item.compression_opts != 4 or not item.shuffle or item.fletcher32:
                raise ValueError(f"invalid HDF5 storage for {name}: {path}")
