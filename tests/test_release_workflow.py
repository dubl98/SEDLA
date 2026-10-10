"""Exercise the documented release path using synthetic overpasses and a mask."""
from datetime import datetime, timezone
import json

import netCDF4
import numpy as np
import pyarrow.parquet as pq
import pytest

from sedla_code.production import write_overpass
from sedla_release import direct, manifests, preflight
from sedla_release.cli import main
from sedla_release.config import ReleaseConfig
from sedla_release.model import MaskInfo
from sedla_release.source import read_source
from sedla_release.util import sha256_file
from sedla_release.validate_release import _validate_netcdf, validate_release


@pytest.fixture
def monthly_release(tmp_path, monkeypatch):
    source = tmp_path/'source'
    masks = tmp_path/'masks'
    output = tmp_path/'release'
    database = tmp_path/'state.sqlite'
    masks.mkdir()
    mask_file = masks/'synthetic-mask.hdf'
    mask_file.write_bytes(b'synthetic classification fixture')
    tile = 'H21V02'
    # Two retained overpasses plus one all-fill overpass, supplied out of order.
    for minute, aod in [('0700', .3), ('0655', .2), ('0710', None)]:
        values = np.full((2, 1200, 1200), np.nan, dtype=np.float32)
        if aod is not None:
            values[:, 0, 0] = [.8, .9]  # ocean: must be removed
            values[:, 1, 1] = [aod, 0]  # land: IMS zero remains valid
        write_overpass(source/'153'/f'2020153{minute}.{tile}.nc', tile, values, 'synthetic')
    data = read_source(source/'153'/f'20201530655.{tile}.nc')
    ulx, dx, _, uly, _, dy = data.geotransform
    ocean = np.zeros((1200, 1200), dtype=bool)
    ocean[0, 0] = True
    mask = MaskInfo(mask_file, tile, sha256_file(mask_file), ocean,
                    1, 0, 1200*1200-1, 0, ulx, uly, ulx+1200*dx, uly+1200*dy)
    monkeypatch.setattr(preflight, 'discover_mod44w', lambda root, year: {tile: mask_file})
    monkeypatch.setattr(preflight, 'load_mask', lambda *args: mask)
    monkeypatch.setattr(direct, 'load_mask', lambda *args: mask)
    monkeypatch.setattr(direct, 'MOD44W_TILE_COUNT', 1)

    assert main(['inventory', '--source', str(source), '--database', str(database)]) == 0
    assert main(['inventory-masks', '--mod44w', str(masks), '--database', str(database)]) == 0
    options = ['--source', str(source), '--mod44w', str(masks), '--database', str(database),
               '--output', str(output), '--release-time', '2026-10-10T00:00:00Z', '--license', 'CC BY 4.0']
    assert main(['direct-normalize', *options]) == 0
    product = output/'data/2020/06/SEDLA.M202006.H21V02.001.nc'
    digest = sha256_file(product)
    assert main(['direct-normalize', *options]) == 0  # resume leaves the product unchanged
    assert sha256_file(product) == digest

    def no_git(*args, **kwargs):
        raise FileNotFoundError('git unavailable in an extracted code archive')

    monkeypatch.setattr(manifests.subprocess, 'run', no_git)
    assert main(['build-manifests', *options]) == 0
    checked = validate_release(output, expected_source_count=3)
    assert checked['files'] == 1
    with netCDF4.Dataset(product) as ds:
        ds.set_auto_maskandscale(False)
        assert list(ds['AOD'][:, 1, 1]) == [2000, 3000]
        assert list(ds['IMS'][:, 1, 1]) == [0, 0]
        assert np.all(ds['AOD'][:, 0, 0] == 65535)
        assert np.all(np.diff(ds['time'][:]) > 0)
        assert ds.product_family == ds.product_member == 'SEDLA'
    manifest = json.loads((output/'manifests/release_manifest.json').read_text())
    assert manifest['normalizer_commit'] == 'unknown'
    assert manifest['source_file_count'] == 3 and manifest['output_file_count'] == 1
    return source, output, database, options, product, digest


def test_inventory_to_validated_monthly_release_without_git(monthly_release):
    source, output, database, options, product, digest = monthly_release

    # Re-inventorying changed inputs must not silently reuse the old product.
    with netCDF4.Dataset(source/'153/20201530655.H21V02.nc', 'r+') as ds:
        ds.set_auto_maskandscale(False)
        ds['AOD'][1, 1] = 4000
    assert main(['inventory', '--source', str(source), '--database', str(database)]) == 0
    with pytest.raises(ValueError, match='Source inventory changed'):
        main(['direct-normalize', *options])
    assert sha256_file(product) == digest


@pytest.mark.parametrize('change', [
    'remove_source', 'remove_group', 'release_metadata', 'modified_output', 'unmanifested_output',
])
def test_manifests_reject_stale_release(monthly_release, change):
    source, output, database, options, product, digest = monthly_release
    original = (output/'manifests/release_manifest.json').read_bytes()
    if change in ('remove_source', 'remove_group'):
        # Removing the omitted overpass leaves retained data unchanged, but
        # invalidates the source counts and provenance in the existing product.
        paths = [source/'153/20201530710.H21V02.nc'] if change == 'remove_source' else list(source.rglob('*.nc'))
        for path in paths:
            path.unlink()
        assert main(['inventory', '--source', str(source), '--database', str(database)]) == 0
    elif change == 'release_metadata':
        options = [*options[:-1], 'different data license']
    elif change == 'modified_output':
        with netCDF4.Dataset(product, 'r+') as ds:
            ds.set_auto_maskandscale(False)
            ds['AOD'][0, 1, 1] = 4000
        digest = sha256_file(product)
    else:
        (product.parent/'unmanifested.nc').write_bytes(b'unlisted product')
    with pytest.raises(ValueError):
        main(['build-manifests', *options])
    assert (output/'manifests/release_manifest.json').read_bytes() == original
    assert sha256_file(product) == digest


@pytest.mark.parametrize('change', ['modified', 'missing', 'unmanifested'])
def test_validation_checks_manifest_integrity(monthly_release, change):
    _, output, _, _, _, _ = monthly_release
    path = output/'manifests/release_manifest.json'
    if change == 'modified':
        path.write_bytes(path.read_bytes() + b'\n')
    elif change == 'missing':
        path.unlink()
    else:
        (output/'unmanifested.txt').write_text('not in the checksums')
    with pytest.raises(ValueError, match='checksum'):
        validate_release(output)


@pytest.mark.parametrize('attribute,value', [
    ('scale_factor', np.float64(.001)),
    ('add_offset', np.float64(1)),
    ('valid_range', np.array([0, 40000], dtype=np.uint16)),
])
def test_validation_checks_packing_values(monthly_release, attribute, value):
    _, output, _, _, product, _ = monthly_release
    row = pq.read_table(output/'manifests/aggregate_inventory.parquet').to_pylist()[0]
    with netCDF4.Dataset(product, 'r+') as ds:
        ds['AOD'].setncattr(attribute, value)
    with pytest.raises(ValueError, match='AOD'):
        _validate_netcdf(product, row)


def test_normalization_requires_mask_inventory(tmp_path):
    config = ReleaseConfig(tmp_path/'source', tmp_path/'masks', tmp_path/'output',
                           datetime(2026, 10, 10, tzinfo=timezone.utc), 'CC BY 4.0')
    with pytest.raises(ValueError, match='inventory-masks'):
        direct.direct_normalize(config, tmp_path/'state.sqlite')
