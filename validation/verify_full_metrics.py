"""Check the supplied full event table against pre-existing archived results."""
import argparse
import json
import math
from pathlib import Path

import pandas as pd

from sedla_code.metrics import load_events, summarize


def main():
    p = argparse.ArgumentParser()
    p.add_argument('input', type=Path)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    reference = Path(__file__).resolve().parent/'reference'
    expected = json.loads((reference/'expected_full_metrics.json').read_text(encoding='utf-8'))
    groups = pd.read_csv(reference/'expected_full_combinations.csv')
    actual = summarize(load_events(args.input))
    checks = 0

    def equal(a, b, name):
        nonlocal checks
        if pd.isna(b):
            if a is not None:
                raise AssertionError((name, a, b))
        elif not math.isclose(a, b, abs_tol=1e-12, rel_tol=1e-12):
            raise AssertionError((name, a, b))
        checks += 1

    equal(actual['event_count'], 97062, 'event_count')
    equal(actual['site_count'], 479, 'site_count')
    for name, values in [('SEDLA', expected['overall'])]:
        for metric, value in values.items():
            equal(actual['overall'][name][metric], value, f'overall.{name}.{metric}')
    for name, metrics in expected['common'].items():
        for metric, value in metrics.items():
            equal(actual['common'][name][metric], value, f'common.{name}.{metric}')
    for row in actual['combinations']:
        prior = groups.loc[groups.code.eq(row['code'])].iloc[0]
        for column in groups.columns.difference(['group', 'code']):
            equal(row[column], prior[column], f'group.{row["code"]}.{column}')
    for row, prior in zip(actual['sedla_aod_strata'], expected['aod_strata']):
        for metric in expected['overall']:
            equal(row[metric], prior[metric], f'strata.{row["lower"]}.{metric}')
    for key in ('fraction_pct', 'squared_error_share_pct'):
        equal(actual['high_aod'][key], expected['high_aod'][key], f'high.{key}')
    result = {'passed': True, 'numerical_comparisons': checks,
              'events': actual['event_count'], 'sites': actual['site_count'],
              'sedla_valid': actual['overall']['SEDLA']['N'],
              'common_valid': actual['common']['SEDLA']['N'],
              'sedla_RMSE': actual['overall']['SEDLA']['RMSE'],
              'sedla_EE_pct': actual['overall']['SEDLA']['EE_pct'],
              'scope': 'Recomputed from archived event records, not raw satellite matching.'}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2)+'\n', encoding='utf-8')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
