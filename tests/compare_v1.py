"""legacy_mode=True must reproduce FIBE v1.0 exactly where v1.0 ran without crashing."""
import sys, importlib, io, contextlib
import numpy as np, pandas as pd
from sklearn import datasets

def load(path):
    sys.path.insert(0, path)
    for m in ('fibe_functions', 'data_curation'):
        sys.modules.pop(m, None)
    mod = importlib.import_module('fibe_functions')
    sys.path.pop(0)
    return mod

def data_cls():
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(size=(150, 6)), columns=[f'f{i}' for i in range(6)])
    y = ((X.f0 + 0.7 * X.f1 + rng.normal(scale=0.8, size=150)) > 0.6).astype(int)
    return X, pd.DataFrame(y.values)

def data_reg():
    rng = np.random.default_rng(1)
    X = pd.DataFrame(rng.normal(size=(150, 6)), columns=[f'f{i}' for i in range(6)])
    y = 2 * X.f0 - X.f2 + rng.normal(size=150)
    return X, pd.DataFrame(y.values)

cases = [
    ('cls weighted', data_cls, dict(task_type='classification')),
    ('cls strict + fixed', data_cls, dict(task_type='classification', voting_strictness='strict', fixed_features=['f5'])),
    ('cls balance weighted', data_cls, dict(task_type='classification', balance=True)),
    ('reg weighted', data_reg, dict()),
    ('reg union', data_reg, dict(voting_strictness='union')),
]
v1 = load(sys.argv[1]); new = load(sys.argv[2])
for name, dfn, kw in cases:
    outs = []
    for mod, extra in ((v1, {}), (new, dict(legacy_mode=True, save_log=False))):
        X, y = dfn()
        with contextlib.redirect_stdout(io.StringIO()):
            r = mod.fibe(X, y, verbose=False, maxIter=2, **kw, **extra)
        outs.append(r)
    same = outs[0][0] == outs[1][0] and np.allclose(outs[0][4], outs[1][4]) and outs[0][3] == outs[1][3]
    print(f'{name:<24} identical={same}  v1={outs[0][0]}  new={outs[1][0]}')
