import netCDF4
import numpy as np
import pytest

from sedla_code import production_inputs as p
from sedla_code.production import load_manifest, pack_outputs, write_overpass
from sedla_release.source import read_source


def test_all_eight_neighbour_regions(monkeypatch):
    monkeypatch.setattr(p, 'GRID', 4)
    monkeypatch.setattr(p, 'HALO', 1)
    records = {}
    values = {}
    for dv in (-1, 0, 1):
        for dh in (-1, 0, 1):
            tile = f'H{10+dh:02d}V{4+dv:02d}'
            value = (dv+1)*3+dh+2
            records[tile] = {'value': value}
            values[(dv, dh)] = value
    def read(record, rows, cols):
        return np.full((22, 4, 4), record['value'], np.float32)[:, rows, cols]
    monkeypatch.setattr(p, 'features', read)
    padded = p.padded_features('H10V04', records)
    assert padded.shape == (22, 6, 6)
    for dv, rr in [(-1, 0), (0, 2), (1, 5)]:
        for dh, cc in [(-1, 0), (0, 2), (1, 5)]:
            assert (padded[:, rr, cc] == values[(dv, dh)]).all()
    del records['H09V03']
    assert np.isnan(p.padded_features('H10V04', records)[:, 0, 0]).all()


def test_channel_order_angle_encoding_and_cloud_bits(tmp_path, monkeypatch):
    monkeypatch.setattr(p, 'GRID', 4)
    record = {}
    for key in ['mod02', 'mod09', 'mod35']:
        record[key] = tmp_path/(key+'.nc')
        with netCDF4.Dataset(record[key], 'w') as ds:
            ds.createDimension('y', 4)
            ds.createDimension('x', 4)
            names = p.TOA_BANDS+p.ANGLE_BANDS if key == 'mod02' else p.SURFACE_BANDS if key == 'mod09' else [p.CLOUD_BAND]
            for i, name in enumerate(names):
                parts = name.strip('/').split('/')
                group = ds
                for part in parts[:-1]:
                    group = group.groups[part] if part in group.groups else group.createGroup(part)
                variable = group.createVariable(parts[-1], 'i2', ('y', 'x'), fill_value=-999)
                variable.scale_factor = .01 if key != 'mod35' else 1.
                variable[:] = (60. if 'SolarZenith' in name else 0.) if 'Angle' in name else .2 if key != 'mod35' else 7
                if key == 'mod35':
                    variable[0, 0] = 6
    values = p.features(record)
    assert values.shape == (22, 4, 4)
    np.testing.assert_allclose(values[:7], .4, atol=1e-6)
    np.testing.assert_allclose(values[7:13], .2, atol=1e-6)
    np.testing.assert_allclose(values[13], np.sin(np.pi/3), atol=1e-6)
    np.testing.assert_allclose(values[17], .5, atol=1e-6)
    assert values[21, 0, 0] == 0 and values[21, 1, 1] == 1


def test_intermediate_writer_is_readable_by_release_converter(tmp_path):
    values = np.empty((2, 1200, 1200), np.float32)
    values[0] = .2
    values[1] = .0
    values[:, 0, 0] = np.nan
    path = tmp_path/'20201530655.H21V02.nc'
    write_overpass(path, 'H21V02', values, 'fixture-no-trained-model')
    loaded = read_source(path)
    assert loaded.aod_raw[1, 1] == 2000
    assert loaded.ims_raw[1, 1] == 0
    assert loaded.aod_raw[0, 0] == loaded.ims_raw[0, 0] == 65535
    with pytest.raises(FileExistsError):
        write_overpass(path, 'H21V02', values, 'fixture')


def test_pack_rejects_invalid_model_output():
    with pytest.raises(ValueError):
        pack_outputs(np.array([[[.2]], [[1.1]]]))
    with pytest.raises(ValueError):
        pack_outputs(np.array([[[.2]], [[np.nan]]]))


def test_manifest_relative_paths_and_duplicate_detection(tmp_path):
    for name in ['a.nc', 'b.nc', 'c.nc']:
        (tmp_path/name).touch()
    manifest = tmp_path/'input.csv'
    row = '2020-06-01T06:55:00Z,H21V02,a.nc,b.nc,c.nc\n'
    manifest.write_text('time,tile,mod02,mod09,mod35\n'+row)
    group = next(iter(load_manifest(manifest).values()))
    assert group['H21V02']['mod02'] == tmp_path/'a.nc'
    manifest.write_text('time,tile,mod02,mod09,mod35\n'+row+row)
    with pytest.raises(ValueError, match='Duplicate'):
        load_manifest(manifest)
