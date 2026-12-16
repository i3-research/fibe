"""save_model: the saved model reproduces fibe()'s own additional-cohort predictions from RAW columns; files written."""
import io, contextlib, json, os, sys, tempfile, warnings
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from fibe_functions import fibe
from fibe_model import load_model
warnings.simplefilter('ignore')
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_curation import raw    # messy raw table generator

def run(X, y, Xa, ya, **kw):
    d = tempfile.mkdtemp()
    with contextlib.redirect_stdout(io.StringIO()):
        out = fibe(X, y, maxIter=2, verbose=False, output_dir=d, inference_data_df=Xa, inference_score_df=ya, **kw)
    return out, d

X, y = raw(150, 0); Xa, ya = raw(50, 1)
cases = {
    'linearSVC + curation + probability': dict(task_type='classification', data_cleaning=True, probability=True, fixed_features=['sex'], metric='balanced_accuracy'),
    'consensus + curation':               dict(task_type='classification', data_cleaning=True, model_name='consensus'),
}
for name, kw in cases.items():
    out, d = run(X, y, Xa, ya, **kw)
    m = load_model(os.path.join(d, 'model_final.joblib'))
    p = m.predict(Xa)                                  # raw columns in, coded by the stored mappings
    fibe_add = out[3][-1][0] if kw.get('probability') else out[3][-1]
    agree = np.mean(np.asarray(p['predicted']) == np.asarray(fibe_add))
    files = sorted(os.listdir(d))
    assert agree == 1.0, (name, agree)
    for f in ('model_final.joblib', 'model_final_card.txt', 'predictions.csv', 'fold_scores.csv', 'fibe_run_log.txt', 'curation_report.csv'):
        assert f in files, f
    pr = pd.read_csv(os.path.join(d, 'predictions.csv'))
    assert len(pr) == 150 and pr['fold'].nunique() == 5 and pr['row'].is_unique
    print(f'PASS {name:<36} features={m.features}  saved model = fibe additional-cohort predictions: {agree:.0%}'
          + (f"  prob range {p['probability'].min():.2f}-{p['probability'].max():.2f}" if 'probability' in p else ''))

# regression on clean numeric data, and legacy_mode (no preprocessing step)
rng = np.random.default_rng(5)
Xr = pd.DataFrame(rng.normal(size=(120, 5)), columns=list('abcde')); yr = pd.Series(2 * Xr.a - Xr.c + rng.normal(size=120))
Xn = pd.DataFrame(rng.normal(size=(30, 5)) * 3, columns=list('abcde')); yn = pd.Series(2 * Xn.a - Xn.c)
for name, kw in {'regression': {}, 'regression legacy_mode': {'legacy_mode': True}}.items():
    out, d = run(Xr, yr, Xn, yn, **kw)
    m = load_model(os.path.join(d, 'model_final.joblib'))
    p = m.predict(Xn)
    assert np.allclose(np.round(p['predicted'], 2), out[3][-1], atol=0.011), name
    n_warn = (p['warnings'] != '').sum()
    print(f'PASS {name:<36} features={m.features}  matches fibe; {n_warn}/30 rows flagged outside training range')
print(open(os.path.join(d, 'model_final_card.txt')).read())
log = open(os.path.join(d, 'fibe_run_log.txt')).read()
assert 'fingerprint_sha256' in log and 'Saved model' in log
print('PASS')
