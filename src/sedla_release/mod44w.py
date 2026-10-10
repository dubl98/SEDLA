from __future__ import annotations

from pathlib import Path
import re

from pyhdf.SD import SD, SDC
import numpy as np

from .config import EARTH_RADIUS, GRID_SIZE, MOD44W_GRID_SIZE, MOD44W_TILE_COUNT, OCEAN_CLASSES
from .model import MaskInfo
from .naming import parse_mod44w_name
from .util import sha256_file

HDF4_MAGIC = bytes.fromhex("0e031301")
STRUCT_RE = re.compile(
    r"XDim=(?P<xdim>\d+).*?YDim=(?P<ydim>\d+).*?"
    r"UpperLeftPointMtrs=\((?P<ulx>[-+0-9.eE]+),(?P<uly>[-+0-9.eE]+)\).*?"
    r"LowerRightMtrs=\((?P<lrx>[-+0-9.eE]+),(?P<lry>[-+0-9.eE]+)\).*?"
    r"Projection=GCTP_SNSOID.*?ProjParams=\((?P<radius>[-+0-9.eE]+),",
    re.DOTALL,
)


def discover_mod44w(root: Path, year: int) -> dict[str, Path]:
    result: dict[str, Path] = {}
    for path in sorted(root.glob("*.hdf")):
        file_year, tile_id = parse_mod44w_name(path)
        if file_year != year:
            continue
        if tile_id in result:
            raise ValueError(f"duplicate MOD44W tile {tile_id}")
        result[tile_id] = path
    if len(result) != MOD44W_TILE_COUNT:
        raise ValueError(f"expected {MOD44W_TILE_COUNT} MOD44W tiles for {year}, found {len(result)}")
    return result


def _struct_metadata(reader: SD) -> tuple[float, float, float, float]:
    metadata = reader.attributes().get("StructMetadata.0")
    if not isinstance(metadata, str):
        raise ValueError("MOD44W StructMetadata.0 is missing")
    match = STRUCT_RE.search(metadata)
    if match is None:
        raise ValueError("cannot parse MOD44W grid metadata")
    if int(match["xdim"]) != MOD44W_GRID_SIZE or int(match["ydim"]) != MOD44W_GRID_SIZE:
        raise ValueError("unexpected MOD44W metadata dimensions")
    if not np.isclose(float(match["radius"]), EARTH_RADIUS, atol=1e-6, rtol=0):
        raise ValueError("unexpected MOD44W earth radius")
    return tuple(float(match[name]) for name in ("ulx", "uly", "lrx", "lry"))


def theoretical_bounds(tile_id: str) -> tuple[float, float, float, float]:
    horizontal = int(tile_id[1:3])
    vertical = int(tile_id[4:6])
    tile_size = 1_111_950.519666667
    global_left = -20_015_109.354
    global_top = 10_007_554.677
    ulx = global_left + horizontal * tile_size
    uly = global_top - vertical * tile_size
    return ulx, uly, ulx + tile_size, uly - tile_size


def load_mask(path: Path, expected_tile: str, expected_year: int = 2020) -> MaskInfo:
    with path.open("rb") as stream:
        if stream.read(4) != HDF4_MAGIC:
            raise ValueError(f"not an HDF4 file: {path}")
    year, tile_id = parse_mod44w_name(path)
    if year != expected_year or tile_id != expected_tile:
        raise ValueError(f"MOD44W identity mismatch: {path}")
    reader = SD(str(path), SDC.READ)
    sds = None
    try:
        datasets = reader.datasets()
        if "seven_class" not in datasets:
            raise ValueError(f"seven_class missing: {path}")
        sds = reader.select("seven_class")
        name, rank, dimensions, data_type, _ = sds.info()
        if name != "seven_class" or rank != 2 or dimensions != [4800, 4800] or data_type != 21:
            raise ValueError(f"unexpected seven_class schema: {path}")
        classes = np.array(sds[:], copy=True)
        ulx, uly, lrx, lry = _struct_metadata(reader)
    finally:
        if sds is not None:
            sds.endaccess()
        reader.end()
    if classes.dtype != np.dtype("uint8") or classes.shape != (4800, 4800):
        raise ValueError(f"unexpected seven_class payload: {path}")
    observed = np.unique(classes)
    if not np.isin(observed, np.array([*range(8), 250, 253], dtype=np.uint8)).all():
        raise ValueError(f"unexpected seven_class values {observed.tolist()}: {path}")
    expected_bounds = theoretical_bounds(tile_id)
    if not np.allclose((ulx, uly, lrx, lry), expected_bounds, atol=2e-6, rtol=0):
        raise ValueError(
            f"MOD44W bounds do not match tile identity: observed={(ulx, uly, lrx, lry)} "
            f"expected={expected_bounds}"
        )
    valid = np.isin(classes, np.arange(8, dtype=np.uint8))
    ocean = np.isin(classes, np.array(OCEAN_CLASSES, dtype=np.uint8))
    valid_blocks = valid.reshape(GRID_SIZE, 4, GRID_SIZE, 4)
    ocean_blocks = ocean.reshape(GRID_SIZE, 4, GRID_SIZE, 4)
    valid_count = valid_blocks.sum(axis=(1, 3))
    ocean_count = ocean_blocks.sum(axis=(1, 3))
    definite_ocean = (valid_count > 0) & (ocean_count == valid_count)
    mixed = (valid_count > 0) & (ocean_count > 0) & (ocean_count < valid_count)
    non_ocean = (valid_count > 0) & (ocean_count == 0)
    unknown = valid_count == 0
    total = sum(int(mask.sum()) for mask in (definite_ocean, mixed, non_ocean, unknown))
    if total != GRID_SIZE * GRID_SIZE:
        raise ValueError(f"MOD44W classes are not exhaustive: {path}")
    return MaskInfo(
        path=path,
        tile_id=tile_id,
        sha256=sha256_file(path),
        definite_ocean=definite_ocean,
        definite_ocean_count=int(definite_ocean.sum()),
        mixed_surface_count=int(mixed.sum()),
        non_ocean_count=int(non_ocean.sum()),
        unknown_count=int(unknown.sum()),
        upper_left_x=ulx,
        upper_left_y=uly,
        lower_right_x=lrx,
        lower_right_y=lry,
    )
