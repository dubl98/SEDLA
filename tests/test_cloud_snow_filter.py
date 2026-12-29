"""Test MCD19A2 screening with synthetic HDF4 and NetCDF files."""
import json

import netCDF4
import numpy as np
import pytest

pytest.importorskip('pyhdf')
from pyhdf.SD import SD, SDC  # noqa: E402

from sedla_code.cloud_snow_filter import filter_month, main, qa_keep_mask  # noqa: E402

CELL = 926.625433055833
FILL = 65535
CLEAR_LAND, POSSIBLY_CLOUDY_LAND, CLOUDY_LAND = 0b00001, 0b00010, 0b00011
CLEAR_WATER, CLEAR_SNOW, CLEAR_ICE = 0b01001, 0b10001, 0b11001


def write_maiac(folder, day, orbits, layers, left=0.0):
    path = folder/f'MCD19A2.A{day}.h21v02.061.2023000000000.hdf'
    file = SD(str(path), SDC.WRITE | SDC.CREATE)
    file.attr('Orbit_time_stamp').set(SDC.CHAR, '  '.join(orbits))
    file.attr('StructMetadata.0').set(SDC.CHAR, f'GridName="grid1km"\nUpperLeftPointMtrs=({left:.6f},0.000000)')
    sds = file.create('AOD_QA', SDC.UINT16, (len(layers), 1200, 1200))
    sds[:] = np.stack(layers).astype(np.uint16)
    sds.endaccess()
    file.end()
    return path


@pytest.fixture
def product(tmp_path):
    path = tmp_path/'SEDLA.M202006.H21V02.001.nc'
    with netCDF4.Dataset(path, 'w') as ds:
        for name, size in (('time', 3), ('y', 1200), ('x', 1200)):
            ds.createDimension(name, size)
        # 2020-06-01 06:55, 2020-06-01 23:55 and 2020-06-05 07:00 UTC
        ds.createVariable('time', 'i8', ('time',))[:] = [1590994500, 1591055700, 1591340400]
        ds.createVariable('x', 'f8', ('x',))[:] = (np.arange(1200) + .5) * CELL
        ds.createVariable('y', 'f8', ('y',))[:] = -(np.arange(1200) + .5) * CELL
        for name, value in (('AOD', 2000), ('IMS', 0)):
            variable = ds.createVariable(name, 'u2', ('time', 'y', 'x'), fill_value=FILL, chunksizes=(1, 200, 200))
            variable.set_auto_maskandscale(False)
            variable.scale_factor = 0.0001
            variable[:] = value
            variable[:, 0, 0] = FILL
    return path


def test_qa_bits():
    qa = np.array([CLEAR_LAND, CLEAR_LAND | 0b1111 << 8, POSSIBLY_CLOUDY_LAND, CLOUDY_LAND,
                   CLEAR_WATER, CLEAR_SNOW, CLEAR_ICE, 0], dtype=np.uint16)
    assert qa_keep_mask(qa).tolist() == [True, True] + [False] * 6
    assert qa_keep_mask(qa, True).tolist() == [True, True, True] + [False] * 5


def test_terra_matching_and_values(tmp_path, product):
    qa = np.full((1200, 1200), CLEAR_LAND)
    qa[1, :4] = [CLOUDY_LAND, CLEAR_SNOW, CLEAR_WATER, POSSIBLY_CLOUDY_LAND]
    # The nearer Aqua layer is ignored; the 23:55 overpass matches the following day.
    write_maiac(tmp_path, 2020153, ['20201530655A', '20201530700T'], [np.full_like(qa, CLOUDY_LAND), qa])
    write_maiac(tmp_path, 2020154, ['20201540000T'], [qa])
    before = product.read_bytes()
    output = tmp_path/'out/filtered.nc'
    summary = filter_month(product, [tmp_path], output)

    assert product.read_bytes() == before
    assert (summary['overpasses'], summary['matched_overpasses']) == (3, 2)
    assert summary['retained_pixels'] == 2 * (1200 * 1200 - 5)
    with netCDF4.Dataset(output) as ds:
        ds.set_auto_maskandscale(False)
        assert ds['AOD'].scale_factor == 0.0001
        assert ds['AOD'][0, 1, :5].tolist() == [FILL] * 4 + [2000]
        assert ds['IMS'][0, 1, :5].tolist() == [FILL] * 4 + [0]
        assert ds['AOD'][0, 0, 0] == FILL
        assert (ds['AOD'][2] == FILL).all()
    with pytest.raises(FileExistsError):
        filter_month(product, [tmp_path], output)


def test_time_limit_and_grid_position(tmp_path, product):
    qa = np.full((1200, 1200), CLEAR_LAND)
    write_maiac(tmp_path, 2020153, ['20201530710T'], [qa])
    assert filter_month(product, [tmp_path], tmp_path/'late.nc')['matched_overpasses'] == 0
    write_maiac(tmp_path, 2020153, ['20201530655T'], [qa], left=CELL)
    with pytest.raises(ValueError, match='Grid position'):
        filter_month(product, [tmp_path], tmp_path/'shifted.nc')
    assert not list(tmp_path.glob('shifted.nc*'))


def test_command_line(tmp_path, product, capsys):
    path = write_maiac(tmp_path, 2020153, ['20201530655T'], [np.full((1200, 1200), POSSIBLY_CLOUDY_LAND)])
    assert main([str(product), '--mcd19a2', str(path), '--output', str(tmp_path/'out.nc'),
                 '--include-possibly-cloudy']) == 0
    assert json.loads(capsys.readouterr().out)['retained_pixels'] == 1200 * 1200 - 1
