"""Screen a monthly SEDLA tile with the cloud and snow/ice flags of MCD19A2.061.

Each SEDLA overpass is paired with the nearest Terra layer of the same tile
within 10 minutes. Pixels are retained where AOD_QA reports a clear cloud mask
(bits 0-2 = 001) over land (bits 3-4 = 00). All other pixels, and overpasses
without a matching Terra layer, are set to the fill value.
"""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import re

import netCDF4
import numpy as np
from pyhdf.SD import SD, SDC

GRID_SIZE = 1200
MAX_OFFSET = 600  # seconds
SEDLA_NAME = re.compile(r"SEDLA\.M\d{6}\.(H\d{2}V\d{2})\.\d{3}\.nc")
MAIAC_NAME = re.compile(r"MCD19A2\.A(\d{7})\.(h\d{2}v\d{2})\.061\.\d+\.hdf")
ORBIT = re.compile(r"(\d{11})([TA])")
UPPER_LEFT = re.compile(r'GridName="grid1km".*?UpperLeftPointMtrs=\(([^,]+),([^)]+)\)', re.S)


def qa_keep_mask(qa, include_possibly_cloudy=False):
    """Return True where AOD_QA indicates clear (or possibly cloudy) land."""
    cloud = qa & 0b111
    land = (qa >> 3) & 0b11 == 0
    return land & ((cloud == 1) | (include_possibly_cloudy & (cloud == 2)))


def find_maiac_files(paths, tile):
    """Map YYYYDDD to the most recently processed MCD19A2 file of the tile."""
    files = {}
    for path in map(Path, paths):
        for item in path.rglob("MCD19A2.*.hdf") if path.is_dir() else [path]:
            match = MAIAC_NAME.fullmatch(item.name)
            if match is None:
                raise ValueError(f"Not an MCD19A2.061 file name: {item.name}")
            day, name = match[1], match[2].upper()
            if name == tile and (day not in files or item.name > files[day].name):
                files[day] = item
    if not files:
        raise FileNotFoundError(f"No MCD19A2.061 file for tile {tile}")
    return files


def terra_layers(path, corner):
    """Return (epoch seconds, path, layer index) of each Terra layer."""
    reader = SD(str(path), SDC.READ)
    try:
        attributes = reader.attributes()
        count = reader.datasets()["AOD_QA"][1][0]
    finally:
        reader.end()
    position = UPPER_LEFT.search(attributes["StructMetadata.0"])
    if position is None or not np.allclose([float(v) for v in position.groups()], corner, rtol=0, atol=1):
        raise ValueError(f"Grid position differs from SEDLA: {path}")
    orbits = ORBIT.findall(attributes["Orbit_time_stamp"])
    if len(orbits) != count:
        raise ValueError(f"Orbit_time_stamp does not match AOD_QA: {path}")
    return [(int(datetime.strptime(stamp + "+0000", "%Y%j%H%M%z").timestamp()), path, index)
            for index, (stamp, satellite) in enumerate(orbits) if satellite == "T"]


def read_qa(path, layer):
    reader = SD(str(path), SDC.READ)
    try:
        values = reader.select("AOD_QA").get(start=(layer, 0, 0), count=(1, GRID_SIZE, GRID_SIZE))
    finally:
        reader.end()
    return np.asarray(values, dtype=np.uint16).reshape(GRID_SIZE, GRID_SIZE)


def _copy_structure(source, target):
    target.setncatts(source.__dict__)
    for name, dimension in source.dimensions.items():
        target.createDimension(name, len(dimension))
    for name, variable in source.variables.items():
        attributes = dict(variable.__dict__)
        fill = attributes.pop("_FillValue", None)
        packed = name in ("AOD", "IMS")
        options = {"zlib": True, "chunksizes": variable.chunking()} if packed else {}
        output = target.createVariable(name, variable.dtype, variable.dimensions, fill_value=fill, **options)
        output.setncatts(attributes)
        output.set_auto_maskandscale(False)
        if not packed:
            output[...] = variable[...]


def _screen(source, target, files, include_possibly_cloudy):
    times = source["time"][:].astype(np.int64)
    x, y = source["x"][:2], source["y"][:2]
    corner = (1.5 * x[0] - 0.5 * x[1], 1.5 * y[0] - 0.5 * y[1])
    # Overpasses near 00 UTC may match a layer stored under the adjacent day.
    days = {datetime.fromtimestamp(int(t) + s, timezone.utc).strftime("%Y%j")
            for t in times for s in (-MAX_OFFSET, 0, MAX_OFFSET)}
    layers = sorted(layer for day in days & files.keys() for layer in terra_layers(files[day], corner))

    _copy_structure(source, target)
    fill = source["AOD"]._FillValue
    matched = valid_pixels = retained_pixels = 0
    for i, time in enumerate(times):
        aod = source["AOD"][i]
        valid = aod != fill
        keep = np.zeros_like(valid)
        nearest = min(layers, key=lambda layer: abs(layer[0] - time), default=None)
        if nearest and abs(nearest[0] - time) <= MAX_OFFSET:
            keep = valid & qa_keep_mask(read_qa(*nearest[1:]), include_possibly_cloudy)
            matched += 1
            valid_pixels += int(valid.sum())
            retained_pixels += int(keep.sum())
        target["AOD"][i] = np.where(keep, aod, fill)
        target["IMS"][i] = np.where(keep, source["IMS"][i], source["IMS"]._FillValue)
    return {
        "overpasses": len(times), "matched_overpasses": matched,
        "valid_pixels_in_matched_overpasses": valid_pixels, "retained_pixels": retained_pixels,
        "retained_fraction": retained_pixels / valid_pixels if valid_pixels else None,
    }


def filter_month(sedla, maiac, output, include_possibly_cloudy=False):
    """Write a screened copy of one SEDLA monthly file and return summary counts."""
    sedla, output = Path(sedla), Path(output)
    name = SEDLA_NAME.fullmatch(sedla.name)
    if name is None:
        raise ValueError(f"Not a SEDLA monthly file name: {sedla.name}")
    if output.exists():
        raise FileExistsError(f"Output already exists: {output}")
    files = find_maiac_files(maiac, name[1])
    rule = "clear or possibly cloudy land" if include_possibly_cloudy else "clear land"

    output.parent.mkdir(parents=True, exist_ok=True)
    partial = output.with_name(output.name + ".partial")
    try:
        with netCDF4.Dataset(sedla) as source, netCDF4.Dataset(partial, "w") as target:
            source.set_auto_maskandscale(False)
            summary = _screen(source, target, files, include_possibly_cloudy)
            now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
            note = f"{now} Screened with MCD19A2.061 AOD_QA; retained {rule}."
            target.history = f"{note}\n{getattr(source, 'history', '')}".rstrip()
        partial.replace(output)
    finally:
        partial.unlink(missing_ok=True)
    return {"output": str(output), "retained": rule, **summary}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("sedla", type=Path, help="SEDLA monthly NetCDF file")
    parser.add_argument("--mcd19a2", type=Path, nargs="+", required=True,
                        help="MCD19A2.061 HDF files or directories")
    parser.add_argument("--output", type=Path, required=True, help="new NetCDF file")
    parser.add_argument("--include-possibly-cloudy", action="store_true",
                        help="also retain land pixels flagged as possibly cloudy")
    args = parser.parse_args(argv)
    print(json.dumps(filter_month(args.sedla, args.mcd19a2, args.output, args.include_possibly_cloudy), indent=2))
    return 0
