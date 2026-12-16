"""Run outputs added in 2.0.1: fibe_console.log, new-partition performance with seeds, saved model, load_run."""
import os, subprocess, sys, tempfile
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from fibe import fibe, load_run, load_model

HERE = os.path.dirname(os.path.abspath(__file__))


def _data():
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(size=(120, 6)), columns=[f'f{i}' for i in range(6)])
    y = pd.Series(((X.f0 + 0.7 * X.f1 + rng.normal(scale=.8, size=120)) > 0.5).astype(int))
    return X, y


def test_outputs_and_seeds():
    X, y = _data()
    d = tempfile.mkdtemp()
    res = fibe(X, y, maxIter=1, random_seed=7, eval_repeats=3, output_dir=d, verbose=1)
    files = set(os.listdir(d))
    for f in ('fibe_console.log', 'resampled_performance.csv', 'summary.txt', 'settings.json', 'run_info.json',
              'model_final.joblib', 'model_final_card.txt', 'predictions.csv', 'search_trace.csv'):
        assert f in files, f
    rs = pd.read_csv(os.path.join(d, 'resampled_performance.csv'))
    assert rs['seed'].tolist() == [2007, 2008, 2009]
    assert res.settings['eval_seed'] == 2007 and res.settings['eval_repeats'] == 3
    summ = open(os.path.join(d, 'summary.txt')).read()
    assert 'new partition(s) not used for selection (seeds 2007-2009)' in summ
    log = open(os.path.join(d, 'fibe_console.log')).read()
    assert 'FIBE' in log and 'Final features' in log
    again = load_run(d)
    assert again.resampled_performance['seed'].tolist() == [2007, 2008, 2009]
    m = load_model(os.path.join(d, 'model_final.joblib'))
    assert len(m.predict(X.head(5))) == 5


def test_eval_off_and_selection_unchanged():
    X, y = _data()
    a = fibe(X, y, maxIter=1, eval_repeats=0, verbose=0)
    b = fibe(X, y, maxIter=1, eval_repeats=2, eval_seed=5, verbose=0)
    assert a.features == b.features and a.resampled_performance is None
    assert b.resampled_performance['seed'].tolist() == [5, 6]


def test_cli_options():
    X, y = _data()
    d = tempfile.mkdtemp()
    csv = os.path.join(d, 'data.csv')
    pd.concat([X, y.rename('outcome')], axis=1).to_csv(csv, index=False)
    out = os.path.join(d, 'run')
    r = subprocess.run([sys.executable, '-m', 'fibe', 'run', '-d', csv, '--target', 'outcome', '--max-iter', '1',
                        '--eval-repeats', '2', '--eval-seed', '300', '-o', out, '-v', '0'],
                       cwd=os.path.dirname(HERE), capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    assert pd.read_csv(os.path.join(out, 'resampled_performance.csv'))['seed'].tolist() == [300, 301]
