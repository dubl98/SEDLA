"""Read an existing monthly SEDLA product without changing the source file."""
from pathlib import Path

import h5py
import numpy as np


def _scalar(attrs, key, default=None):
    value = attrs.get(key, default)
    return np.asarray(value).reshape(-1)[0].item() if value is not None else None


def _decode(variable, index):
    raw = variable[index]
    fill = _scalar(variable.attrs, "_FillValue", _scalar(variable.attrs, "fill_value"))
    valid = np.isfinite(raw)
    if fill is not None:
        valid &= raw != fill
    limits = np.asarray(variable.attrs.get("valid_range", [])).ravel()
    if len(limits) == 2:
        valid &= (raw >= limits[0]) & (raw <= limits[1])
    scale = _scalar(variable.attrs, "scale_factor", 1.0)
    offset = _scalar(variable.attrs, "add_offset", 0.0)
    result = raw.astype(np.float64) * scale + offset
    result[~valid] = np.nan
    return result


def read_overpass(path: str | Path, time_index: int = 0, ims_threshold: float | None = None):
    """Decode AOD/IMS once. IMS=0 is valid; optional screening uses strict >."""
    if ims_threshold is not None and not 0 <= ims_threshold <= 1:
        raise ValueError("IMS threshold must be finite and within [0, 1]")
    with h5py.File(path, "r") as ds:
        for name in ("AOD", "IMS", "time", "x", "y", "crs"):
            if name not in ds:
                raise ValueError(f"Missing monthly-product variable: {name}")
        shape = ds["AOD"].shape
        if len(shape) != 3 or ds["IMS"].shape != shape:
            raise ValueError("Expected AOD and IMS with matching (time, y, x) shape")
        if not 0 <= time_index < shape[0]:
            raise ValueError(f"time_index must be in [0, {shape[0]})")
        if ds['x'].shape != (shape[2],) or ds['y'].shape != (shape[1],):
            raise ValueError('Coordinate dimensions do not match AOD')
        aod = _decode(ds["AOD"], time_index)
        ims = _decode(ds["IMS"], time_index)
        ims[~np.isfinite(aod)] = np.nan
        if ims_threshold is not None:
            aod[~(ims > ims_threshold)] = np.nan
        return {
            "aod": aod, "ims": ims,
            "x": ds["x"][:], "y": ds["y"][:],
            "time": ds["time"][time_index].item(),
            "time_units": _scalar(ds["time"].attrs, "units"),
            "time_count": shape[0],
            "ims_comment": _scalar(ds["IMS"].attrs, "comment"),
        }


def inspect_product(path, time_index=0, ims_threshold=None):
    data = read_overpass(path, time_index, ims_threshold)
    valid = np.isfinite(data['aod'])
    values = data['aod'][valid]
    return {
        'file': str(Path(path).resolve()), 'time_index': time_index,
        'time_count': data['time_count'], 'time_value': data['time'],
        'time_units': data['time_units'], 'shape_yx': list(data['aod'].shape),
        'ims_threshold': ims_threshold, 'valid_aod_pixels': int(valid.sum()),
        'valid_ims_zero_pixels': int(((data['ims'] == 0) & valid).sum()),
        'aod_min': float(values.min()) if values.size else None,
        'aod_max': float(values.max()) if values.size else None,
        'aod_mean': float(values.mean()) if values.size else None,
        'ims_comment_from_file': data['ims_comment'],
        'note': 'Existing IMS is decoded only; no model-based IMS recomputation is performed.',
    }
