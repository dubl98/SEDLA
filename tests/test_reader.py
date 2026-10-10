"""Synthetic HDF5 fixtures exercise decoding; these are not scientific samples."""
import h5py
import numpy as np
import pytest

from sedla_code.reader import read_overpass


@pytest.fixture
def tile(tmp_path):
    path = tmp_path/'test.nc'
    with h5py.File(path, 'w') as f:
        for name, raw in [('AOD', [1000, 0, 65535, 50000]), ('IMS', [0, 5000, 9999, 65535])]:
            v = f.create_dataset(name, data=np.array(raw, dtype='uint16').reshape(1, 2, 2))
            v.attrs['_FillValue'] = np.uint16(65535)
            v.attrs['scale_factor'] = .0001
            v.attrs['add_offset'] = 0.
        f.create_dataset('time', data=[0]).attrs['units'] = 'seconds since 1970-01-01'
        f.create_dataset('x', data=[.5, 1.5])
        f.create_dataset('y', data=[1.5, .5])
        f.create_dataset('crs', data=0)
    return path


def test_zero_ims_and_fill_are_distinct(tile):
    d = read_overpass(tile)
    np.testing.assert_allclose(d['aod'], [[.1, 0], [np.nan, 5]], equal_nan=True)
    np.testing.assert_allclose(d['ims'], [[0, .5], [np.nan, np.nan]], equal_nan=True)


def test_optional_threshold_is_strict_and_requires_valid_ims(tile):
    assert np.isfinite(read_overpass(tile, ims_threshold=0)['aod']).sum() == 1
    assert not np.isfinite(read_overpass(tile, ims_threshold=.5)['aod']).any()


@pytest.mark.parametrize('threshold', [-.1, 1.1, float('nan')])
def test_invalid_threshold(tile, threshold):
    with pytest.raises(ValueError):
        read_overpass(tile, ims_threshold=threshold)


def test_invalid_time_index(tile):
    with pytest.raises(ValueError):
        read_overpass(tile, time_index=1)
