"""FIBE 2 must reproduce the validated development version (dev branch of November 2026, the code behind the HIE paper
results). tests/reference_dev_results.json holds that version's outputs on two small synthetic tables
(tests/reference_*.csv): final features, stability ranking, k, per-fold metric and every out-of-fold prediction.

Run:  python -m pytest tests -q    (or: python tests/test_reference.py)
"""
import json
import os
import sys
import warnings

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import fibe as F  # noqa: E402

warnings.filterwarnings('ignore')
REF = json.load(open(os.path.join(HERE, 'reference_dev_results.json')))


def _check(task):
    ref = REF[task]
    df = pd.read_csv(os.path.join(HERE, f'reference_{task}.csv'))
    X, y = df.drop(columns='y'), df['y']
    s = dict(ref['settings'])
    r = F.fibe(X, y, verbose=0, preprocess={'max_missing': 0.4, 'max_imbalance_ratio': 10}, **s)
    assert r.ranking['feature'].tolist() == ref['ranking']
    assert r.k == ref['k']
    assert r.features == ref['features']
    assert np.allclose(r.fold_scores['fibe_metric'], ref['fold_metric'])
    assert np.allclose(np.round(r.predictions['predicted'].to_numpy(float), 2), ref['predictions'])


def test_reproduces_dev_classification():
    _check('classification')


def test_reproduces_dev_regression():
    _check('regression')


if __name__ == '__main__':
    for t in ('classification', 'regression'):
        _check(t)
        print(f'ok    {t}: identical to the validated dev version')
