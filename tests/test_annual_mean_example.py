"""Hand-calculated aggregation and cache checks for the product-use example."""
from datetime import datetime, timezone
import importlib.util
import os
from pathlib import Path
import shutil

import netCDF4
import numpy as np
import pytest


@pytest.fixture
def annual_case(tmp_path, monkeypatch):
    script = Path(__file__).resolve().parents[1]/'examples/build_all_valid_annual_mean.py'
    spec = importlib.util.spec_from_file_location('annual_mean_example', script)
    annual = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(annual)
    monkeypatch.setattr(annual, 'GRID_SIZE', 12)
    monkeypatch.setattr(annual, 'REDUCED_TILE_SIZE', 1)
    root = tmp_path/'release'
    root.mkdir()
    for month, days, values in [(1, [1, 1, 2], [1000, 3000, 8000]), (2, [1], [9000])]:
        with netCDF4.Dataset(root/f'{month:02d}.nc', 'w') as ds:
            ds.createDimension('time', len(days))
            ds.createDimension('y', 12)
            ds.createDimension('x', 12)
            times = ds.createVariable('time', 'i8', ('time',))
            times[:] = [int(datetime(2020, month, day, hour, tzinfo=timezone.utc).timestamp())
                        for hour, day in enumerate(days)]
            aod = ds.createVariable('AOD', 'u2', ('time', 'y', 'x'), fill_value=65535)
            aod[:, 0, 0] = values
            if month == 1:
                aod[1, 0, 1] = 6000  # This pixel has only one valid month.
    paths = ['01.nc', '02.nc']
    cache = tmp_path/'cache'
    return annual, root, paths, cache


def test_daily_monthly_annual_weighting_and_missing_pixels(annual_case):
    annual, root, paths, cache = annual_case
    first = annual.process_tile('H21V02', paths, str(root), str(cache))
    assert first['skipped'] is False
    assert first['time_slices'] == 4
    assert first['eligible_pixel_observations'] == 5
    assert first['daily_pixel_contributions'] == 4
    assert first['monthly_pixel_contributions'] == 3
    with np.load(cache/'H21V02.npz') as result:
        # Jan = mean(mean(.1, .3), .8) = .5; annual = mean(.5, .9) = .7.
        assert result['native_annual_mean'][0, 0] == pytest.approx(.7)
        assert result['native_annual_mean'][0, 1] == pytest.approx(.6)
        assert np.isnan(result['native_annual_mean'][1, 1])
        assert result['annual_mean'][0, 0] == pytest.approx(.65)
        assert result['native_valid_pixel_count'][0, 0] == 2
        assert result['valid_month_count_sum'][0, 0] == 3
    assert annual.process_tile('H21V02', paths, str(root), str(cache))['skipped'] is True


@pytest.mark.parametrize('change', ['changed_file', 'different_root', 'removed_month'])
def test_changed_inputs_do_not_reuse_annual_cache(annual_case, change):
    annual, root, paths, cache = annual_case
    annual.process_tile('H21V02', paths, str(root), str(cache))
    expected = .55
    if change == 'changed_file':
        path = root/'02.nc'
        previous = path.stat()
        with netCDF4.Dataset(path, 'r+') as ds:
            ds['AOD'][0, 0, 0] = 5000
        os.utime(path, ns=(previous.st_atime_ns, previous.st_mtime_ns + 1_000_000_000))
    elif change == 'different_root':
        destination = root.with_name('other-release')
        shutil.copytree(root, destination)
        root = destination
        expected = .65
    else:
        paths = ['01.nc']
    assert annual.process_tile('H21V02', paths, str(root), str(cache))['skipped'] is False
    with np.load(cache/'H21V02.npz') as result:
        assert result['annual_mean'][0, 0] == pytest.approx(expected)


def test_missing_source_is_not_hidden_by_annual_cache(annual_case):
    annual, root, paths, cache = annual_case
    annual.process_tile('H21V02', paths, str(root), str(cache))
    (root/'02.nc').unlink()
    with pytest.raises(FileNotFoundError):
        annual.process_tile('H21V02', paths, str(root), str(cache))
