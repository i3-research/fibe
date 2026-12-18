"""Reported folds come from eval_seed, selection is unchanged; optimism on pure-noise data (true BA = 0.5)."""
import io, contextlib, json, os, sys, tempfile, warnings
import numpy as np, pandas as pd
from sklearn.model_selection import StratifiedKFold
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from fibe_functions import fibe
warnings.simplefilter('ignore')

def run(X, y, **kw):
    d = tempfile.mkdtemp()
    with contextlib.redirect_stdout(io.StringIO()):
        out = fibe(X, y, task_type='classification', metric='balanced_accuracy', maxIter=2, verbose=False, output_dir=d, **kw)
    return out, json.load(open(os.path.join(d, 'fibe_run_log.json')))

rng = np.random.default_rng(3)
X = pd.DataFrame(rng.normal(size=(150, 6)), columns=[f'f{i}' for i in range(6)])
y = pd.Series(((X.f0 + rng.normal(size=150)) > 0.4).astype(int))
a, la = run(X, y)                       # default eval_seed = 2099
b, lb = run(X, y, eval_seed=99)         # report on the selection folds
assert a[0] == b[0], 'selection must not depend on eval_seed'
order_a = a[1]; order_b = b[1]
assert order_a != order_b, 'reported folds should differ'
assert la['parameters']['eval_seed'] == 2099 and lb['parameters']['eval_seed'] == 99
print('same features:', a[0], '| eval_seed logged:', la['parameters']['eval_seed'], '|', la['parameters']['performance_folds'])

# pure noise: 15 features unrelated to y
rows = []
for seed in range(8):
    r = np.random.default_rng(100 + seed)
    Xn = pd.DataFrame(r.normal(size=(120, 15)), columns=[f'n{i}' for i in range(15)])
    yn = pd.Series(r.integers(0, 2, 120))
    _, l_same = run(Xn, yn, random_seed=seed, eval_seed=seed)
    _, l_new = run(Xn, yn, random_seed=seed)
    rows.append((l_same['summary_metrics']['balanced_accuracy'], l_new['summary_metrics']['balanced_accuracy']))
r = np.array(rows)
print(f'noise data, 8 seeds, mean balanced accuracy (truth 0.5): selection folds {r[:,0].mean():.3f}  reshuffled folds {r[:,1].mean():.3f}')
