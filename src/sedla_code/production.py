"""Run an externally supplied ONNX on co-registered MODIS tile inputs."""
import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import uuid

import netCDF4
import numpy as np
from pyproj import CRS

from .onnx_inference import predict_padded
from .production_inputs import GRID, padded_features, tile_indices


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024*1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def load_manifest(path):
    path = Path(path).resolve()
    with path.open(encoding='utf-8-sig', newline='') as stream:
        reader = csv.DictReader(stream)
        if not {'time', 'tile', 'mod02', 'mod09', 'mod35'} <= set(reader.fieldnames or []):
            raise ValueError('Input CSV requires time,tile,mod02,mod09,mod35')
        rows = list(reader)
    if not rows:
        raise ValueError('Input CSV contains no tiles')
    groups = {}
    for row in rows:
        stamp = datetime.fromisoformat(row['time'].replace('Z', '+00:00'))
        if stamp.utcoffset() is None:
            raise ValueError('Input timestamps must have a UTC offset')
        stamp = stamp.astimezone(timezone.utc)
        if stamp.second or stamp.microsecond:
            raise ValueError('Nominal overpass times must use whole minutes')
        tile = row['tile'].upper()
        tile_indices(tile)
        if tile in groups.setdefault(stamp, {}):
            raise ValueError(f'Duplicate time/tile: {stamp}, {tile}')
        resolved = {}
        for key in ('mod02', 'mod09', 'mod35'):
            file = Path(row[key])
            file = file if file.is_absolute() else path.parent/file
            file = file.resolve()
            if not file.is_file():
                raise FileNotFoundError(f'Missing {key} input: {file}')
            resolved[key] = file
        groups[stamp][tile] = resolved
    return groups


def pack_outputs(values):
    """Quantize AOD and IMS to 0.0001 using nearest-integer, ties-to-even rounding."""
    if values.ndim != 3 or values.shape[0] != 2:
        raise ValueError('Expected [AOD, IMS] output bands')
    valid = np.isfinite(values[0])
    if np.isinf(values).any():
        raise ValueError('ONNX output contains infinity')
    if not np.isfinite(values[1][valid]).all():
        raise ValueError('IMS must be finite wherever AOD is valid')
    for channel, maximum in [(0, 5), (1, 1)]:
        if ((values[channel][valid] < 0) | (values[channel][valid] > maximum)).any():
            raise ValueError(f'Output channel {channel} is outside [0, {maximum}]')
    packed = np.full(values.shape, 65535, np.uint16)
    packed[:, valid] = np.rint(values[:, valid].astype(np.float64)*10000).astype(np.uint16)
    return packed


def write_overpass(path, tile, values, model_sha256):
    """Write private intermediate tiles consumed by sedla-release.

    These per-overpass tiles are not the monthly public product. The release
    stage masks definite ocean and produces the final SEDLA filenames.
    """
    path = Path(path)
    if path.exists():
        raise FileExistsError(f'Refusing to overwrite: {path}')
    if values.shape != (2, GRID, GRID):
        raise ValueError(f'Expected inference output (2, {GRID}, {GRID})')
    packed = pack_outputs(values)
    h, v = tile_indices(tile)
    tile_size = 1111950.519666667
    gt = (-20015109.354+h*tile_size, tile_size/GRID, 0.,
          10007554.677-v*tile_size, 0., -tile_size/GRID)
    crs = CRS.from_proj4('+proj=sinu +lon_0=0 +R=6371007.181 +units=m +no_defs')
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name+'.'+uuid.uuid4().hex+'.tmp')
    try:
        with netCDF4.Dataset(temporary, 'w', format='NETCDF4') as ds:
            ds.createDimension('height', GRID)
            ds.createDimension('width', GRID)
            ds.setncatts({'product_family': 'SEDLA', 'tile_id': tile,
                         'ProjectionStr': crs.to_wkt(),
                         'ProjectionPara': ','.join(format(x, '.15g') for x in gt),
                         'model_sha256': model_sha256,
                         'packing_rule': 'nearest integer (ties to even), scale_factor=0.0001',
                         'processing_stage': 'ONNX overpass inference; definite-ocean mask not yet applied'})
            for index, name in enumerate(['AOD', 'PROB_EE']):
                variable = ds.createVariable(name, 'u2', ('height', 'width'),
                                             fill_value=np.uint16(65535), zlib=True, complevel=4)
                variable.setncatts({'scale_factor': .0001, 'add_offset': 0., 'units': '1'})
                variable.set_auto_maskandscale(False)
                variable[:] = packed[index]
        # Windows rename refuses an existing target; no replacement of existing data.
        if path.exists():
            raise FileExistsError(f'Output appeared while writing: {path}')
        temporary.rename(path)
    finally:
        if temporary.exists():
            temporary.unlink()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inputs', type=Path, required=True, help='CSV with time,tile,mod02,mod09,mod35')
    parser.add_argument('--model', type=Path, required=True, help='Local ONNX file supplied separately; never downloaded')
    parser.add_argument('--output', type=Path, required=True, help='New intermediate-output directory')
    parser.add_argument('--provider', choices=['cpu', 'cuda'], default='cpu')
    parser.add_argument('--device-id', type=int, default=0)
    parser.add_argument('--batch-size', type=int, default=8)
    args = parser.parse_args(argv)
    if not args.model.is_file():
        parser.error('--model must point to an existing local ONNX file')
    if args.batch_size < 1 or args.device_id < 0:
        parser.error('batch-size must be positive and device-id nonnegative')
    if args.output.exists():
        parser.error('--output must be a new directory; use a separate folder for each run')
    groups = load_manifest(args.inputs)
    import onnxruntime as ort
    if args.provider == 'cuda':
        if 'CUDAExecutionProvider' not in ort.get_available_providers():
            parser.error('CUDA provider unavailable; install the appropriate onnxruntime-gpu environment')
        providers = [('CUDAExecutionProvider', {'device_id': args.device_id}), 'CPUExecutionProvider']
    else:
        providers = ['CPUExecutionProvider']
    # Loading bytes requires a self-contained ONNX: no implicit weight sidecars.
    session = ort.InferenceSession(args.model.read_bytes(), providers=providers)
    if args.provider == 'cuda' and 'CUDAExecutionProvider' not in session.get_providers():
        parser.error('ONNX Runtime could not initialize the requested CUDA provider')
    model_hash = sha256(args.model)
    report = {'status': 'running', 'model_sha256': model_hash,
              'inputs_manifest_sha256': sha256(args.inputs), 'providers': session.get_providers(),
              'quantization': 'nearest integer, ties to even', 'outputs': []}
    args.output.mkdir(parents=True)
    report_path = args.output/'production_run.json'
    try:
        for stamp, records in sorted(groups.items()):
            for tile in sorted(records):
                values = predict_padded(padded_features(tile, records), session, args.batch_size)
                relative = f'{stamp:%Y}/{stamp:%j}/{stamp:%Y%j%H%M}.{tile}.nc'
                write_overpass(args.output/relative, tile, values, model_hash)
                report['outputs'].append({'path': relative, 'valid_pixels': int(np.isfinite(values[0]).sum()),
                                          'sha256': sha256(args.output/relative)})
                report_path.write_text(json.dumps(report, indent=2)+'\n', encoding='utf-8')
                print(relative, flush=True)
        report['status'] = 'complete'
    except Exception as exc:
        report.update(status='failed', error=str(exc))
        raise
    finally:
        report_path.write_text(json.dumps(report, indent=2)+'\n', encoding='utf-8')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
