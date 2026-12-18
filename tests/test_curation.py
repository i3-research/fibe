"""FIBE 2 curation inside FIBE 1.1: messy raw table, in-fold imputation, additional cohort coded the same way."""
import io, contextlib, json, os, sys, tempfile, warnings
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from fibe_functions import fibe, apply_curation
from fibe_curation import curate
warnings.simplefilter('ignore')

def raw(n, seed):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=n)
    df = pd.DataFrame({
        'studyID': [f'S{seed}{i:04d}' for i in range(n)],                       # free text -> dropped
        'mri_score': np.round(x * 3 + 10, 1),                                   # numeric, the signal
        'sarnat': rng.choice(['Stage 1', 'Stage 2', 'Stage 3'], n),             # ordered text -> 1 < 2 < 3
        'seizures': rng.choice(['Yes', 'no', 'unknown'], n, p=[.4, .5, .1]),    # yes/no + unknown -> 0/1 + missing
        'sex': rng.choice(['male', 'female'], n),
        'site': rng.choice(['A', 'B', 'C', 'D'], n, p=[.5, .4, .05, .05]),     # rare sites pooled into 'Other'
        'rare_flag': np.r_[np.ones(4), np.zeros(n - 4)],                        # 4:146 -> imbalance drop
        'mostly_missing': np.where(rng.random(n) < .6, np.nan, rng.normal(size=n)),   # >40% missing -> dropped
        'lab': np.where(rng.random(n) < .15, np.nan, rng.normal(size=n)),       # 15% missing -> imputed in-fold
        'constant': 1,
    })
    y = (x + rng.normal(scale=.7, size=n) > .5).astype(int)
    return df, pd.Series(y)

if __name__ == '__main__':
    X, y = raw(150, 0)
    Xa, ya = raw(50, 1)
    Xa.loc[0, 'site'] = 'Z'          # label never seen in discovery -> 'Other'
    d = tempfile.mkdtemp()
    with contextlib.redirect_stdout(io.StringIO()):
        out = fibe(X, y, task_type='classification', data_cleaning=True, metric='balanced_accuracy', fixed_features=['sex'],
                   curation_options={'drop_features': []}, inference_data_df=Xa, inference_score_df=ya,
                   maxIter=2, output_dir=d, verbose=False)
    log = json.load(open(os.path.join(d, 'fibe_run_log.json')))
    dropped = {r['feature']: r['reason'] for r in log['curation']['dropped']}
    print('dropped:', dropped)
    print('final features:', out[0])
    print('CV BA:', round(log['summary_metrics']['balanced_accuracy'], 3), ' additional cohort BA:', round(log['additional_inference_metrics']['balanced_accuracy'], 3))
    print('files:', sorted(f for f in os.listdir(d)))
    assert dropped == {'studyID': 'free_text', 'rare_flag': 'imbalance', 'mostly_missing': 'missing', 'constant': 'constant'}, dropped
    assert 'mri_score' in out[0] and out[0][0] == 'sex'
    cur = curate(X, verbose=False)
    coded = apply_curation(Xa, cur)
    assert list(coded.columns) == list(cur.data.columns)
    assert coded.loc[0, 'site'] == cur.mappings['site']['Other'], coded.loc[0, 'site']
    assert set(coded['sarnat'].dropna()) <= {0.0, 1.0, 2.0} and cur.mappings['sarnat'] == {'Stage 1': 0, 'Stage 2': 1, 'Stage 3': 2}
    print('sarnat map:', cur.mappings['sarnat'], ' site map:', cur.mappings['site'])
    print('PASS')
