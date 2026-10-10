from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import netCDF4
import numpy as np

from .config import AOD_MAX, FILL_VALUE, GRID_SIZE, IMS_MAX


@dataclass(frozen=True, slots=True)
class SourceData:
    aod_raw: np.ndarray
    ims_raw: np.ndarray
    projection_wkt: str
    projection_para: str
    geotransform: tuple[float, float, float, float, float, float]


def parse_geotransform(value: str) -> tuple[float, float, float, float, float, float]:
    parts = value.split(",")
    if len(parts) != 6:
        raise ValueError(f"ProjectionPara must contain six values: {value!r}")
    result = tuple(float(part) for part in parts)
    if not np.isfinite(result).all():
        raise ValueError("ProjectionPara contains a non-finite value")
    if result[1] <= 0 or result[5] >= 0 or result[2] != 0 or result[4] != 0:
        raise ValueError(f"invalid source affine transform: {value!r}")
    return result


def read_source(path: Path) -> SourceData:
    with netCDF4.Dataset(path, "r") as dataset:
        if dataset.data_model != "NETCDF4":
            raise ValueError(f"source is not NETCDF4: {path}")
        if set(dataset.dimensions) != {"height", "width"}:
            raise ValueError(f"unexpected source dimensions: {path}")
        if len(dataset.dimensions["height"]) != GRID_SIZE or len(dataset.dimensions["width"]) != GRID_SIZE:
            raise ValueError(f"unexpected source shape: {path}")
        if "AOD" not in dataset.variables or "PROB_EE" not in dataset.variables:
            raise ValueError(f"source variables missing: {path}")
        aod_var = dataset["AOD"]
        ims_var = dataset["PROB_EE"]
        for name, variable in (("AOD", aod_var), ("PROB_EE", ims_var)):
            if variable.dtype != np.dtype("uint16"):
                raise ValueError(f"{name} is not uint16: {path}")
            if variable.dimensions != ("height", "width"):
                raise ValueError(f"unexpected {name} dimensions: {path}")
            variable.set_auto_maskandscale(False)
        aod_raw = np.asarray(aod_var[:])
        ims_raw = np.asarray(ims_var[:])
        projection_wkt = str(dataset.getncattr("ProjectionStr"))
        projection_para = str(dataset.getncattr("ProjectionPara"))
    if aod_raw.dtype != np.dtype("uint16") or ims_raw.dtype != np.dtype("uint16"):
        raise ValueError(f"raw dtype conversion detected: {path}")
    valid = aod_raw != FILL_VALUE
    invalid_aod_range = valid & (aod_raw > AOD_MAX)
    if invalid_aod_range.any():
        values = np.unique(aod_raw[invalid_aod_range])[:16].tolist()
        raise ValueError(f"valid AOD raw outside 0-{AOD_MAX}: {values}")
    invalid_ims_range = valid & (ims_raw > IMS_MAX)
    if invalid_ims_range.any():
        values = np.unique(ims_raw[invalid_ims_range])[:16].tolist()
        raise ValueError(f"valid-domain IMS raw outside 0-{IMS_MAX}: {values}")
    return SourceData(
        aod_raw=aod_raw,
        ims_raw=ims_raw,
        projection_wkt=projection_wkt,
        projection_para=projection_para,
        geotransform=parse_geotransform(projection_para),
    )


def validate_alignment(
    geotransform: tuple[float, float, float, float, float, float],
    upper_left_x: float,
    upper_left_y: float,
    lower_right_x: float,
    lower_right_y: float,
) -> None:
    gt0, gt1, gt2, gt3, gt4, gt5 = geotransform
    observed = np.array(
        [gt0, gt3, gt0 + GRID_SIZE * gt1, gt3 + GRID_SIZE * gt5],
        dtype=np.float64,
    )
    expected = np.array(
        [upper_left_x, upper_left_y, lower_right_x, lower_right_y],
        dtype=np.float64,
    )
    if gt2 != 0 or gt4 != 0 or not np.allclose(observed, expected, atol=2e-6, rtol=0):
        raise ValueError(
            f"source/MOD44W grid mismatch: observed={observed.tolist()} "
            f"expected={expected.tolist()}"
        )
