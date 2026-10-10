"""Preprocessing of existing, co-registered MODIS sinusoidal NetCDF tiles.

This is not a raw HDF swath reprojection utility. Band ordering and cloud-bit
selection follow the archived production reader. Only requested halo strips
are loaded from neighbouring tiles.
"""
import re

import netCDF4
import numpy as np

GRID = 1200
HALO = 10
TOA_BANDS = [f'/GeometricCorrection/DataSet_1000_{b}' for b in (1, 2, 3, 4, 5, 7, 8)]
ANGLE_BANDS = [f'/AngleData/{b}Angle' for b in ('SolarZenith', 'SolarAzimuth', 'ViewZenith', 'ViewAzimuth')]
SURFACE_BANDS = [f'sur_refl_b{b:02d}' for b in (1, 2, 3, 4, 5, 7)]
CLOUD_BAND = '/GeometricCorrection/Cloud_Mask_b0'


def tile_indices(tile):
    match = re.fullmatch(r'H(\d{2})V(\d{2})', tile)
    if not match or not (0 <= int(match[1]) < 36 and 0 <= int(match[2]) < 18):
        raise ValueError(f'Invalid MODIS tile: {tile}')
    return int(match[1]), int(match[2])


def _read(dataset, name, rows, columns):
    variable = dataset[name]
    if variable.shape != (GRID, GRID):
        raise ValueError(f'{name}: expected pre-gridded {GRID} x {GRID} input')
    # Let netCDF4 perform CF mask/scale exactly once.
    return np.ma.asarray(variable[rows, columns])


def features(record, rows=slice(None), columns=slice(None)):
    with netCDF4.Dataset(record['mod02'], 'r') as ds:
        toa = np.ma.stack([_read(ds, b, rows, columns) for b in TOA_BANDS]).astype('float64').filled(np.nan)
        angles = np.ma.stack([_read(ds, b, rows, columns) for b in ANGLE_BANDS]).astype('float64').filled(np.nan)
    finite_angles = angles[np.isfinite(angles)]
    if finite_angles.size and ((finite_angles < -180).any() or (finite_angles > 180).any()):
        raise ValueError('Decoded angles must be in degrees within [-180, 180]')
    with np.errstate(divide='ignore', invalid='ignore'):
        toa /= np.cos(np.deg2rad(angles[[0]]))
    with netCDF4.Dataset(record['mod09'], 'r') as ds:
        surface = np.ma.stack([_read(ds, b, rows, columns) for b in SURFACE_BANDS]).astype('float64').filled(np.nan)
    with netCDF4.Dataset(record['mod35'], 'r') as ds:
        cloud = _read(ds, CLOUD_BAND, rows, columns)
        # Signed int8 storage is decoded as a byte before bit tests.
        clear = ((cloud.filled(0).astype('uint8') & 7) == 7) & ~np.ma.getmaskarray(cloud)
    radians = np.deg2rad(angles)
    result = np.concatenate([toa, surface, np.sin(radians), np.cos(radians), clear[None]])
    return result.astype(np.float32)


def padded_features(tile, records):
    """Assemble one 22 x 1220 x 1220 tile using explicit same-time neighbours."""
    h, v = tile_indices(tile)
    if tile not in records:
        raise ValueError(f'Central tile is missing from this overpass: {tile}')
    padded = np.full((22, GRID+2*HALO, GRID+2*HALO), np.nan, dtype=np.float32)
    for dv in (-1, 0, 1):
        for dh in (-1, 0, 1):
            neighbour = f'H{h+dh:02d}V{v+dv:02d}'
            if neighbour not in records:
                continue
            source_rows = slice(GRID-HALO, GRID) if dv == -1 else slice(0, HALO) if dv == 1 else slice(0, GRID)
            source_cols = slice(GRID-HALO, GRID) if dh == -1 else slice(0, HALO) if dh == 1 else slice(0, GRID)
            dest_rows = slice(0, HALO) if dv == -1 else slice(GRID+HALO, GRID+2*HALO) if dv == 1 else slice(HALO, GRID+HALO)
            dest_cols = slice(0, HALO) if dh == -1 else slice(GRID+HALO, GRID+2*HALO) if dh == 1 else slice(HALO, GRID+HALO)
            padded[:, dest_rows, dest_cols] = features(records[neighbour], source_rows, source_cols)
    return padded
