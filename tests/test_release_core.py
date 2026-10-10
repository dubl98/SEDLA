from __future__ import annotations

from datetime import timezone
from pathlib import Path

import numpy as np
import pytest
from pyhdf.SD import SD, SDC

from sedla_release.mod44w import load_mask, theoretical_bounds
from sedla_release.naming import output_name, parse_source_path
from sedla_release.source import parse_geotransform


def test_parse_source_identity() -> None:
    root = Path("E:/2020")
    identity = parse_source_path(root / "060" / "20200601235.H21V02.nc", root)
    assert identity.year == 2020
    assert identity.month == 2
    assert identity.doy == 60
    assert identity.tile_id == "H21V02"
    assert identity.nominal_time.tzinfo == timezone.utc
    assert identity.nominal_time.isoformat() == "2020-02-29T12:35:00+00:00"


@pytest.mark.parametrize(
    "path",
    [
        "000/20200001235.H21V02.nc",
        "367/20203671235.H21V02.nc",
        "001/20200012400.H21V02.nc",
        "002/20200011235.H21V02.nc",
    ],
)
def test_reject_invalid_source_identity(path: str) -> None:
    root = Path("E:/2020")
    with pytest.raises(ValueError):
        parse_source_path(root / path, root)


def test_output_name() -> None:
    assert output_name(2020, 6, "H21V02") == "SEDLA.M202006.H21V02.001.nc"


def test_geotransform() -> None:
    value = "2223901.039333,926.625433055833,0.0,7783653.637667,0.0,-926.625433055833"
    transform = parse_geotransform(value)
    assert transform[1] > 0
    assert transform[5] < 0
    assert transform[2] == transform[4] == 0


@pytest.mark.parametrize(
    "value",
    [
        "1,2,3",
        "1,-2,0,3,0,-4",
        "1,2,1,3,0,-4",
        "1,2,0,3,0,4",
        "nan,2,0,3,0,-4",
    ],
)
def test_reject_bad_geotransform(value: str) -> None:
    with pytest.raises(ValueError):
        parse_geotransform(value)


def test_mask_semantics(tmp_path) -> None:
    classes = np.full((4800, 4800), 250, dtype=np.uint8)
    blocks = [[0]*15+[250], [7]+[250]*15, [0]*15+[1],
              [250]*16, [253]*16, [1, 2, 3, 4, 5]+[250]*11]
    for column, block in enumerate(blocks):
        classes[:4, column*4:(column+1)*4] = np.array(block, dtype=np.uint8).reshape(4, 4)
    path = tmp_path/'MOD44W.A2020001.h21v02.061.2024008062711.hdf'
    ulx, uly, lrx, lry = theoretical_bounds('H21V02')
    metadata = (f'XDim=4800 YDim=4800 UpperLeftPointMtrs=({ulx},{uly}) '
                f'LowerRightMtrs=({lrx},{lry}) Projection=GCTP_SNSOID '
                'ProjParams=(6371007.181,0)')
    hdf = SD(str(path), SDC.WRITE | SDC.CREATE)
    try:
        hdf.attr('StructMetadata.0').set(SDC.CHAR8, metadata)
        sds = hdf.create('seven_class', SDC.UINT8, classes.shape)
        sds[:] = classes
        sds.endaccess()
    finally:
        hdf.end()
    result = load_mask(path, 'H21V02')
    assert result.definite_ocean[0, :6].tolist() == [True, True, False, False, False, False]
    assert result.definite_ocean_count == 2
    assert result.mixed_surface_count == 1
    assert result.non_ocean_count == 1
    assert result.unknown_count == 1200*1200-4
