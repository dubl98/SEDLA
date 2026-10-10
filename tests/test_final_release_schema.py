from datetime import datetime, timezone

import netCDF4
import numpy as np

from sedla_release.config import ReleaseConfig
from sedla_release.naming import output_name, output_relative_path
from sedla_release.writer import _create_dataset


def test_final_name_and_metadata_are_created_directly(tmp_path):
    assert output_name(2020, 6, 'H21V02') == 'SEDLA.M202006.H21V02.001.nc'
    assert output_relative_path(2020, 6, 'H21V02') == 'data/2020/06/SEDLA.M202006.H21V02.001.nc'
    config = ReleaseConfig(tmp_path/'source', tmp_path/'masks', tmp_path/'output',
                           datetime(2026, 10, 10, tzinfo=timezone.utc), 'CC BY 4.0')
    path = tmp_path/output_name(2020, 6, 'H21V02')
    gt = (3335851.559, 926.625433055833, 0., 7783653.637666667, 0., -926.625433055833)
    ds = _create_dataset(path, 1, 'H21V02', 1590994500, 1590994500,
                         'test-wkt', ','.join(map(str, gt)), gt, 'mask.hdf', 'fixture', config)
    ds['time'][:] = [1590994500]
    ds.close()
    with netCDF4.Dataset(path) as ds:
        assert ds.product_member == ds.product_family == 'SEDLA'
        assert list(ds.variables) == ['time', 'x', 'y', 'crs', 'AOD', 'IMS']
        assert ds['AOD'].dtype == np.dtype('uint16')
        assert ds['AOD'].scale_factor == .0001
        assert ds['IMS']._FillValue == 65535
        assert 'SEDLA-MT' not in str(ds.__dict__)
