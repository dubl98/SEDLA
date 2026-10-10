from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

import h5py
import netCDF4
import numpy as np
import pyarrow.parquet as pq

FILL_VALUE = np.uint16(65535)
GRID_SIZE = 1200
BLOCK_SIZE = 12
REDUCED_TILE_SIZE = GRID_SIZE // BLOCK_SIZE
CACHE_VERSION = 2
EARTH_RADIUS = 6371007.181
GLOBAL_LEFT = -20015109.354
GLOBAL_TOP = 10007554.677
NATIVE_SPACING = 926.625433055833


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def tile_indices(tile_id: str) -> tuple[int, int]:
    return int(tile_id[1:3]), int(tile_id[4:6])


def finish_day(
    daily_sum: np.ndarray,
    daily_count: np.ndarray,
    monthly_sum: np.ndarray,
    monthly_count: np.ndarray,
) -> int:
    valid = daily_count > 0
    monthly_sum[valid] += daily_sum[valid] / daily_count[valid]
    monthly_count[valid] += 1
    contributions = int(valid.sum())
    daily_sum.fill(0)
    daily_count.fill(0)
    return contributions


def finish_month(
    monthly_sum: np.ndarray,
    monthly_count: np.ndarray,
    annual_sum: np.ndarray,
    annual_count: np.ndarray,
) -> int:
    valid = monthly_count > 0
    annual_sum[valid] += monthly_sum[valid] / monthly_count[valid]
    annual_count[valid] += 1
    contributions = int(valid.sum())
    return contributions


def block_mean(values: np.ndarray) -> np.ndarray:
    valid = np.isfinite(values)
    sums = np.where(valid, values, 0).reshape(
        REDUCED_TILE_SIZE,
        BLOCK_SIZE,
        REDUCED_TILE_SIZE,
        BLOCK_SIZE,
    ).sum(axis=(1, 3), dtype=np.float64)
    counts = valid.reshape(
        REDUCED_TILE_SIZE,
        BLOCK_SIZE,
        REDUCED_TILE_SIZE,
        BLOCK_SIZE,
    ).sum(axis=(1, 3), dtype=np.uint16)
    result = np.full(
        (REDUCED_TILE_SIZE, REDUCED_TILE_SIZE), np.nan, dtype=np.float32
    )
    np.divide(sums, counts, out=result, where=counts > 0)
    return result


def block_sum(values: np.ndarray) -> np.ndarray:
    return values.reshape(
        REDUCED_TILE_SIZE,
        BLOCK_SIZE,
        REDUCED_TILE_SIZE,
        BLOCK_SIZE,
    ).sum(axis=(1, 3), dtype=np.uint16)


def source_signature(release_root: Path, relative_paths: list[str]) -> str:
    """Bind cached results to the source location, file list and file metadata."""
    files = []
    for relative_path in relative_paths:
        stat = (release_root / relative_path).stat()
        files.append((relative_path, stat.st_size, stat.st_mtime_ns))
    identity = json.dumps([str(release_root.resolve()), files], separators=(",", ":"))
    return hashlib.sha256(identity.encode("utf-8")).hexdigest()


def read_cached_result(cache_path: Path, tile_id: str, signature: str) -> dict[str, object] | None:
    if not cache_path.is_file():
        return None
    with np.load(cache_path) as cached:
        required = {
            "cache_version",
            "source_signature",
            "native_annual_mean",
            "native_valid_month_count",
            "annual_mean",
            "native_valid_pixel_count",
            "valid_month_count_sum",
            "time_slices",
            "eligible_pixel_observations",
            "daily_pixel_contributions",
            "monthly_pixel_contributions",
            "native_annual_valid_pixels",
        }
        if not required.issubset(cached.files):
            return None
        if int(cached["cache_version"]) != CACHE_VERSION:
            return None
        if str(cached["source_signature"]) != signature:
            return None
        if cached["native_annual_mean"].shape != (GRID_SIZE, GRID_SIZE):
            return None
        return {
            "tile_id": tile_id,
            "cache_path": str(cache_path),
            "time_slices": int(cached["time_slices"]),
            "eligible_pixel_observations": int(cached["eligible_pixel_observations"]),
            "daily_pixel_contributions": int(cached["daily_pixel_contributions"]),
            "monthly_pixel_contributions": int(cached["monthly_pixel_contributions"]),
            "native_annual_valid_pixels": int(cached["native_annual_valid_pixels"]),
            "skipped": True,
        }


def process_tile(
    tile_id: str,
    relative_paths: list[str],
    release_root: str,
    cache_root: str,
) -> dict[str, object]:
    cache_path = Path(cache_root) / f"{tile_id}.npz"
    signature = source_signature(Path(release_root), relative_paths)
    cached_result = read_cached_result(cache_path, tile_id, signature)
    if cached_result is not None:
        return cached_result

    annual_sum = np.zeros((GRID_SIZE, GRID_SIZE), dtype=np.float64)
    annual_count = np.zeros((GRID_SIZE, GRID_SIZE), dtype=np.uint8)
    time_slices = 0
    eligible_pixel_observations = 0
    daily_pixel_contributions = 0
    monthly_pixel_contributions = 0

    for relative_path in relative_paths:
        monthly_sum = np.zeros((GRID_SIZE, GRID_SIZE), dtype=np.float64)
        monthly_count = np.zeros((GRID_SIZE, GRID_SIZE), dtype=np.uint8)
        daily_sum = np.zeros((GRID_SIZE, GRID_SIZE), dtype=np.uint32)
        daily_count = np.zeros((GRID_SIZE, GRID_SIZE), dtype=np.uint16)
        current_day: int | None = None
        path = Path(release_root) / relative_path
        with netCDF4.Dataset(path, "r") as dataset:
            aod_variable = dataset["AOD"]
            aod_variable.set_auto_maskandscale(False)
            times = np.asarray(dataset["time"][:], dtype=np.int64)
            for index, epoch in enumerate(times):
                day = int(epoch // 86400)
                if current_day is not None and day != current_day:
                    daily_pixel_contributions += finish_day(
                        daily_sum,
                        daily_count,
                        monthly_sum,
                        monthly_count,
                    )
                current_day = day
                aod = np.asarray(aod_variable[index], dtype=np.uint16)
                eligible = aod != FILL_VALUE
                daily_sum[eligible] += aod[eligible]
                daily_count[eligible] += 1
                eligible_pixel_observations += int(eligible.sum())
                time_slices += 1
        if current_day is not None:
            daily_pixel_contributions += finish_day(
                daily_sum,
                daily_count,
                monthly_sum,
                monthly_count,
            )
        monthly_pixel_contributions += finish_month(
            monthly_sum,
            monthly_count,
            annual_sum,
            annual_count,
        )

    annual = np.full((GRID_SIZE, GRID_SIZE), np.nan, dtype=np.float32)
    valid = annual_count > 0
    np.divide(annual_sum, annual_count, out=annual, where=valid)
    annual *= np.float32(0.0001)
    reduced = block_mean(annual)
    reduced_native_count = block_sum(valid.astype(np.uint8))
    reduced_month_sum = annual_count.reshape(
        REDUCED_TILE_SIZE,
        BLOCK_SIZE,
        REDUCED_TILE_SIZE,
        BLOCK_SIZE,
    ).sum(axis=(1, 3), dtype=np.uint16)

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    if source_signature(Path(release_root), relative_paths) != signature:
        raise ValueError(f"source files changed while processing {tile_id}")
    temporary = cache_path.with_suffix(".npz.part")
    with temporary.open("wb") as stream:
        np.savez_compressed(
            stream,
            cache_version=np.int16(CACHE_VERSION),
            source_signature=np.array(signature),
            eligibility_rule=np.array("AOD raw != 65535; IMS not used"),
            native_annual_mean=annual,
            native_valid_month_count=annual_count,
            annual_mean=reduced,
            native_valid_pixel_count=reduced_native_count,
            valid_month_count_sum=reduced_month_sum,
            time_slices=np.int64(time_slices),
            eligible_pixel_observations=np.int64(eligible_pixel_observations),
            daily_pixel_contributions=np.int64(daily_pixel_contributions),
            monthly_pixel_contributions=np.int64(monthly_pixel_contributions),
            native_annual_valid_pixels=np.int64(valid.sum()),
        )
    temporary.replace(cache_path)
    return {
        "tile_id": tile_id,
        "cache_path": str(cache_path),
        "time_slices": time_slices,
        "eligible_pixel_observations": eligible_pixel_observations,
        "daily_pixel_contributions": daily_pixel_contributions,
        "monthly_pixel_contributions": monthly_pixel_contributions,
        "native_annual_valid_pixels": int(valid.sum()),
        "skipped": False,
    }


def build_netcdf(cache_root: Path, output_path: Path) -> dict[str, object]:
    rows = 18 * REDUCED_TILE_SIZE
    columns = 36 * REDUCED_TILE_SIZE
    annual = np.full((rows, columns), np.nan, dtype=np.float32)
    native_count = np.zeros((rows, columns), dtype=np.uint16)
    month_sum = np.zeros((rows, columns), dtype=np.uint16)
    cache_paths = sorted(cache_root.glob("H??V??.npz"))
    if len(cache_paths) != 310:
        raise ValueError(f"expected 310 tile caches, found {len(cache_paths)}")
    for cache_path in cache_paths:
        horizontal, vertical = tile_indices(cache_path.stem)
        row_slice = slice(
            vertical * REDUCED_TILE_SIZE,
            (vertical + 1) * REDUCED_TILE_SIZE,
        )
        column_slice = slice(
            horizontal * REDUCED_TILE_SIZE,
            (horizontal + 1) * REDUCED_TILE_SIZE,
        )
        with np.load(cache_path) as cached:
            annual[row_slice, column_slice] = cached["annual_mean"]
            native_count[row_slice, column_slice] = cached["native_valid_pixel_count"]
            month_sum[row_slice, column_slice] = cached["valid_month_count_sum"]

    mean_month_count = np.full((rows, columns), np.nan, dtype=np.float32)
    np.divide(month_sum, native_count, out=mean_month_count, where=native_count > 0)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = output_path.with_suffix(".nc.part")
    fill = np.float32(-9999.0)
    with netCDF4.Dataset(temporary, "w", format="NETCDF4") as dataset:
        dataset.createDimension("y", rows)
        dataset.createDimension("x", columns)
        dataset.setncatts(
            {
                "Conventions": "CF-1.13",
                "title": "SEDLA 2020 all-valid annual mean AOD visualization derivative",
                "summary": (
                    "A reduced-resolution visualization derivative computed from "
                    "SEDLA v1. All release-valid AOD retrievals are included; "
                    "IMS is not used for screening. Daily means are averaged into "
                    "monthly means, and available monthly means are averaged into "
                    "the 2020 annual mean."
                ),
                "product_member": "SEDLA",
                "dataset_version": "1.0",
                "release_id": "001",
                "derivative_type": "visualization comparison",
                "source_product": "SEDLA v1 monthly tile NetCDF files for 2020",
                "time_coverage_start": "2020-01-01T00:35:00Z",
                "time_coverage_end": "2020-12-31T23:35:00Z",
                "aggregation_method": (
                    "mean over eligible overpasses within each UTC day; mean over "
                    "available daily means within each calendar month; mean over "
                    "available monthly means within 2020; missing periods omitted"
                ),
                "eligibility_rule": "AOD raw != 65535; IMS is not used",
                "spatial_reduction": (
                    "arithmetic mean of available native annual means in each "
                    "non-overlapping 12 by 12 source-pixel block"
                ),
                "native_source_grid_spacing_m": np.float64(NATIVE_SPACING),
                "grid_spacing_m": np.float64(NATIVE_SPACING * BLOCK_SIZE),
                "warning": (
                    "This reduced-resolution derivative is intended for visualization "
                    "comparison; use the 1 km monthly tile files for scientific analysis."
                ),
            }
        )
        x = dataset.createVariable("x", "f8", ("x",))
        y = dataset.createVariable("y", "f8", ("y",))
        crs = dataset.createVariable("crs", "i4")
        options = {
            "compression": "zlib",
            "complevel": 4,
            "shuffle": True,
            "fletcher32": False,
            "chunksizes": (100, 200),
        }
        aod = dataset.createVariable(
            "annual_mean_AOD",
            "f4",
            ("y", "x"),
            fill_value=fill,
            **options,
        )
        count = dataset.createVariable(
            "contributing_native_pixel_count",
            "u2",
            ("y", "x"),
            fill_value=np.uint16(65535),
            **options,
        )
        months = dataset.createVariable(
            "mean_valid_month_count",
            "f4",
            ("y", "x"),
            fill_value=fill,
            **options,
        )
        x.setncatts(
            {
                "standard_name": "projection_x_coordinate",
                "long_name": "x coordinate of projection (cell centre)",
                "units": "m",
                "axis": "X",
            }
        )
        y.setncatts(
            {
                "standard_name": "projection_y_coordinate",
                "long_name": "y coordinate of projection (cell centre)",
                "units": "m",
                "axis": "Y",
            }
        )
        crs.setncatts(
            {
                "grid_mapping_name": "sinusoidal",
                "longitude_of_projection_origin": np.float64(0),
                "false_easting": np.float64(0),
                "false_northing": np.float64(0),
                "earth_radius": np.float64(EARTH_RADIUS),
            }
        )
        crs.assignValue(np.int32(0))
        spacing = NATIVE_SPACING * BLOCK_SIZE
        x[:] = GLOBAL_LEFT + (np.arange(columns, dtype=np.float64) + 0.5) * spacing
        y[:] = GLOBAL_TOP - (np.arange(rows, dtype=np.float64) + 0.5) * spacing
        aod.setncatts(
            {
                "long_name": "all-valid annual mean aerosol optical depth at 550 nm",
                "standard_name": "atmosphere_optical_thickness_due_to_ambient_aerosol_particles",
                "units": "1",
                "grid_mapping": "crs",
                "valid_min": np.float32(0),
            }
        )
        count.setncatts(
            {
                "long_name": "number of native 1 km pixels contributing to the reduced cell",
                "units": "1",
                "grid_mapping": "crs",
                "valid_range": np.array([0, BLOCK_SIZE * BLOCK_SIZE], dtype=np.uint16),
            }
        )
        months.setncatts(
            {
                "long_name": "mean number of calendar months contributing per native pixel",
                "units": "1",
                "grid_mapping": "crs",
                "valid_min": np.float32(0),
                "valid_max": np.float32(12),
            }
        )
        aod[:, :] = np.where(np.isfinite(annual), annual, fill)
        count[:, :] = native_count
        months[:, :] = np.where(np.isfinite(mean_month_count), mean_month_count, fill)
    temporary.replace(output_path)

    with netCDF4.Dataset(output_path) as dataset:
        values = dataset["annual_mean_AOD"][:]
        if dataset.dimensions["y"].size != rows or dataset.dimensions["x"].size != columns:
            raise ValueError("unexpected output dimensions")
        if int(values.count()) != int(np.isfinite(annual).sum()):
            raise ValueError("valid-cell count mismatch")
    with h5py.File(output_path) as dataset:
        if dataset["annual_mean_AOD"].compression != "gzip":
            raise ValueError("annual_mean_AOD is not DEFLATE compressed")
    finite = annual[np.isfinite(annual)]
    return {
        "path": str(output_path),
        "bytes": output_path.stat().st_size,
        "sha256": sha256(output_path),
        "rows": rows,
        "columns": columns,
        "valid_cells": int(finite.size),
        "aod_min": float(finite.min()),
        "aod_max": float(finite.max()),
        "aod_percentiles": {
            str(value): float(np.percentile(finite, value))
            for value in (1, 5, 50, 95, 99)
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--release-root", type=Path, required=True)
    parser.add_argument("--work-root", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    release_root = args.release_root.resolve()
    work_root = args.work_root.resolve()
    cache_root = work_root / "cache"
    output_path = work_root / "SEDLA.2020.AllValid.AnnualMeanAOD.001.nc"

    aggregate = pq.read_table(
        release_root / "manifests" / "aggregate_inventory.parquet"
    ).to_pylist()
    grouped: dict[str, list[str]] = defaultdict(list)
    for row in aggregate:
        grouped[row["tile_id"]].append(row["aggregate_path"])
    for paths in grouped.values():
        paths.sort()
    if len(grouped) != 310:
        raise ValueError(f"expected 310 tiles, found {len(grouped)}")

    results: list[dict[str, object]] = []
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        futures = {
            executor.submit(
                process_tile,
                tile_id,
                paths,
                str(release_root),
                str(cache_root),
            ): tile_id
            for tile_id, paths in sorted(grouped.items())
        }
        for index, future in enumerate(as_completed(futures), start=1):
            result = future.result()
            results.append(result)
            print(
                f"all-valid tile {index}/310 {result['tile_id']} "
                f"slices={result['time_slices']} skipped={result['skipped']}",
                flush=True,
            )

    results.sort(key=lambda item: str(item["tile_id"]))
    summary = {
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "algorithm": (
            "mean over eligible overpasses within UTC day; mean over available "
            "daily means within calendar month; mean over available monthly means "
            "within 2020"
        ),
        "eligibility": "AOD raw != 65535; IMS is not used",
        "missing_period_rule": "missing days and months are omitted, not treated as zero",
        "spatial_reduction": (
            "12x12 native-pixel arithmetic mean after native-resolution annual means"
        ),
        "tiles_processed": len(results),
        "time_slices": sum(int(item["time_slices"]) for item in results),
        "eligible_pixel_observations": sum(
            int(item["eligible_pixel_observations"]) for item in results
        ),
        "daily_pixel_contributions": sum(
            int(item["daily_pixel_contributions"]) for item in results
        ),
        "monthly_pixel_contributions": sum(
            int(item["monthly_pixel_contributions"]) for item in results
        ),
        "native_annual_valid_pixels": sum(
            int(item["native_annual_valid_pixels"]) for item in results
        ),
        "cache_objects": len(list(cache_root.glob("H??V??.npz"))),
        "cache_bytes": sum(
            path.stat().st_size for path in cache_root.glob("H??V??.npz")
        ),
        "output": build_netcdf(cache_root, output_path),
    }
    summary_path = work_root / "all_valid_annual_mean_summary.json"
    summary_path.write_text(
        json.dumps(summary, indent=2, ensure_ascii=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
