import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from sedla_code.metrics import calculate, load_events, summarize

DATA = Path(__file__).resolve().parent/'data'


def test_reference_centred_ee_inclusive_boundary_and_bias_direction():
    # At reference zero the exact stored half-width is .05. The second row is
    # outside EE; the third is inside. Hand calculation gives 2/3 within EE.
    f = pd.DataFrame({'site': ['a', 'a', 'b'], 'aeronet_aod550': [0, 1, 2],
                      'sedla_aod': [.05, 1.3, 1.75]})
    m = calculate(f, 'sedla_aod')
    assert m['EE_count'] == 2
    assert m['EE_pct'] == pytest.approx(200/3)
    assert m['Bias'] == pytest.approx(.1/3)
    assert m['RMSE'] == pytest.approx(np.sqrt((.05**2+.3**2+.25**2)/3))
    assert m['sites'] == 2


def test_empty_groups_are_not_reported_as_zero_percent():
    f = pd.DataFrame({'site': [], 'aeronet_aod550': [], 'sedla_aod': []})
    m = calculate(f, 'sedla_aod')
    assert m['N'] == m['EE_count'] == 0
    assert m['EE_pct'] is None and m['R'] is None


def test_constant_series_has_no_defined_correlation():
    f = pd.DataFrame({'site': ['a', 'a'], 'aeronet_aod550': [1., 1.], 'sedla_aod': [1., 2.]})
    assert calculate(f, 'sedla_aod')['R'] is None


@pytest.mark.parametrize('problem', ['duplicate', 'wrong_code', 'missing_ground', 'infinity'])
def test_reject_invalid_event_inputs(tmp_path, problem):
    f = pd.read_csv(DATA/'matchups_sample.csv')
    if problem == 'duplicate':
        f = pd.concat([f, f.iloc[[0]]], ignore_index=True)
    elif problem == 'wrong_code':
        f.loc[0, 'validity_code'] = (f.loc[0, 'validity_code']+1) % 8
    elif problem == 'missing_ground':
        f.loc[0, 'aeronet_aod550'] = np.nan
    else:
        f.loc[0, 'sedla_aod'] = np.inf
    path = tmp_path/'invalid.csv'
    f.to_csv(path, index=False)
    with pytest.raises(ValueError):
        load_events(path)


def test_real_sample_against_independent_scalar_reference():
    expected = json.loads((DATA/'expected_sample_metrics.json').read_text())
    result = summarize(load_events(DATA/'matchups_sample.csv'))
    assert result['event_count'] == expected['event_count']
    assert sum(row['N'] for row in result['combinations']) == result['event_count']
    for name, metrics in expected['overall'].items():
        for metric, value in metrics.items():
            assert result['overall'][name][metric] == pytest.approx(value, abs=1e-12)
