"""Accuracy metrics for independent 2020 site-overpass events.

One row is one site-overpass event, not one satellite granule.
Error is satellite minus AERONET; EE is reference-centred.
"""
from pathlib import Path
import hashlib
import json

import numpy as np
import pandas as pd

PRODUCTS = {'SEDLA': 'sedla_aod', 'MAIAC': 'maiac_aod', 'Deep Blue': 'db_aod'}
GROUPS = {
    7: 'All three', 6: 'SEDLA and MAIAC', 5: 'SEDLA and Deep Blue',
    4: 'SEDLA only', 3: 'MAIAC and Deep Blue', 2: 'MAIAC only',
    1: 'Deep Blue only', 0: 'None',
}


def load_events(path: str | Path) -> pd.DataFrame:
    frame = pd.read_csv(path, dtype={'site': str, 'utctime': str})
    required = {'pass_id', 'site', 'aeronet_aod550', *PRODUCTS.values()}
    missing = required - set(frame)
    if missing:
        raise ValueError(f'Missing columns: {sorted(missing)}')
    if frame.empty:
        raise ValueError('Event table is empty')
    if frame.pass_id.isna().any() or frame.pass_id.duplicated().any():
        raise ValueError('pass_id must be nonmissing and globally unique')
    if frame.site.isna().any() or frame.site.str.strip().eq('').any():
        raise ValueError('site must be nonmissing')
    for column in ['aeronet_aod550', *PRODUCTS.values()]:
        frame[column] = pd.to_numeric(frame[column], errors='raise')
        if np.isinf(frame[column]).any():
            raise ValueError(f'{column} contains infinite values')
    if frame.aeronet_aod550.isna().any():
        raise ValueError('All events must have finite AERONET reference values')
    if (0.05 + 0.15 * frame.aeronet_aod550 < 0).any():
        raise ValueError('AERONET reference produces a negative EE half-width')
    if 'aeronet_n_obs' in frame and not frame.aeronet_n_obs.ge(2).all():
        raise ValueError('Included events require at least two AERONET observations')
    code = (frame.sedla_aod.notna().astype(int) * 4
            + frame.maiac_aod.notna().astype(int) * 2
            + frame.db_aod.notna().astype(int))
    if 'validity_code' in frame and not frame.validity_code.eq(code).all():
        raise ValueError('validity_code disagrees with product availability')
    frame['validity_code'] = code
    return frame


def calculate(frame: pd.DataFrame, column: str) -> dict:
    subset = frame.loc[frame[column].notna()]
    n = len(subset)
    result = {'N': n, 'sites': int(subset.site.nunique())}
    names = ('RMSE', 'MAE', 'Bias', 'R', 'EE_count', 'EE_pct', 'above_EE', 'below_EE', 'mean_aeronet')
    if not n:
        return {**result, **dict.fromkeys(names), 'EE_count': 0}
    x = subset.aeronet_aod550.to_numpy(dtype=float)
    y = subset[column].to_numpy(dtype=float)
    error = y - x
    ee = 0.05 + 0.15 * x
    within = int(np.count_nonzero(np.abs(error) <= ee))
    result.update({
        'RMSE': float(np.sqrt(np.mean(error**2))),
        'MAE': float(np.mean(np.abs(error))), 'Bias': float(np.mean(error)),
        'R': float(np.corrcoef(x, y)[0, 1]) if n > 1 and np.ptp(x) > 0 and np.ptp(y) > 0 else None,
        'EE_count': within, 'EE_pct': 100.0 * within / n,
        'above_EE': float(np.mean(error > ee) * 100),
        'below_EE': float(np.mean(error < -ee) * 100),
        'mean_aeronet': float(x.mean()),
    })
    return result


def summarize(frame: pd.DataFrame) -> dict:
    common = frame.loc[frame.validity_code == 7]
    combinations = []
    for code, label in GROUPS.items():
        group = frame.loc[frame.validity_code == code]
        row = {'code': code, 'group': label, 'N': len(group), 'sites': int(group.site.nunique())}
        for name, column in PRODUCTS.items():
            row.update({f'{name}_{k}': v for k, v in calculate(group, column).items()})
        combinations.append(row)
    sedla = frame.loc[frame.sedla_aod.notna()]
    strata = []
    bounds = [(0, .1), (.1, .2), (.2, .4), (.4, .6), (.6, 1), (1, np.inf)]
    for lo, hi in bounds:
        group = sedla.loc[sedla.aeronet_aod550.ge(lo) & sedla.aeronet_aod550.lt(hi)]
        strata.append({'lower': lo, 'upper': hi if np.isfinite(hi) else None,
                       **calculate(group, 'sedla_aod')})
    high = sedla.loc[sedla.aeronet_aod550.ge(1)]
    total_sse = float(np.sum((sedla.sedla_aod - sedla.aeronet_aod550)**2))
    high_sse = float(np.sum((high.sedla_aod - high.aeronet_aod550)**2))
    return {
        'event_count': len(frame), 'site_count': int(frame.site.nunique()),
        'ee_definition': 'abs(product - AERONET) <= 0.05 + 0.15 * AERONET',
        'ims_screening': False,
        'overall': {name: calculate(frame, column) for name, column in PRODUCTS.items()},
        'common': {name: calculate(common, column) for name, column in PRODUCTS.items()},
        'combinations': combinations, 'sedla_aod_strata': strata,
        'sedla_negative_reference_events': int(sedla.aeronet_aod550.lt(0).sum()),
        'high_aod': {**calculate(high, 'sedla_aod'),
                     'fraction_pct': 100 * len(high) / len(sedla) if len(sedla) else None,
                     'squared_error_share_pct': 100 * high_sse / total_sse if total_sse else None},
    }


def write_report(input_path: Path, output_dir: Path):
    frame = load_events(input_path)
    result = summarize(frame)
    result['source_filename'] = input_path.name
    result['source_sha256'] = hashlib.sha256(input_path.read_bytes()).hexdigest()
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir/'metrics.json').write_text(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False)+'\n', encoding='utf-8')
    pd.DataFrame(result['combinations']).to_csv(output_dir/'combinations.csv', index=False)
    pd.DataFrame(result['sedla_aod_strata']).to_csv(output_dir/'aod_strata.csv', index=False)
    return result
