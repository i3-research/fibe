"""Runs every voting method and option of FIBE 1.1 on small synthetic data; fails on any exception."""
import io, contextlib, json, os, sys, tempfile, traceback
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from fibe_functions import fibe

rng = np.random.default_rng(0)
n = 150
X = pd.DataFrame(rng.normal(size=(n, 6)) * [1, 100, 1, 1000, 1, 1], columns=[f'f{i}' for i in range(6)])
y_bin = pd.Series(((X.f0 + 0.007 * X.f1 + rng.normal(scale=0.8, size=n)) > 1.0).astype(int))   # ~20% positive
y_reg = pd.Series(2 * X.f0 - X.f2 + rng.normal(size=n))
Xa = pd.DataFrame(rng.normal(size=(40, 6)) * [1, 100, 1, 1000, 1, 1], columns=X.columns)
ya_bin = pd.Series(((Xa.f0 + 0.007 * Xa.f1) > 1.0).astype(int))

C = dict(task_type='classification')
cases = {
    'weighted, balanced_accuracy':      (y_bin, dict(C, metric='balanced_accuracy')),
    'strict':                           (y_bin, dict(C, voting_strictness='strict')),
    'loose + fixed list':               (y_bin, dict(C, voting_strictness='loose', fixed_features=['f5'])),
    'conditional':                      (y_bin, dict(C, voting_strictness='conditional')),
    'union':                            (y_bin, dict(C, voting_strictness='union')),
    'best-fold (crashed in 1.0)':       (y_bin, dict(C, voting_strictness='best-fold')),
    '2-stage union':                    (y_bin, dict(C, voting_strictness='2-stage-selection-with-union')),
    '2-stage weighted':                 (y_bin, dict(C, voting_strictness='2-stage-selection-with-weighted-voting')),
    '2-stage stage2 weighted':          (y_bin, dict(C, voting_strictness='2-stage-selection-with-stage2-weighted-voting')),
    'binaryROC (now minimised)':        (y_bin, dict(C, metric='binaryROC')),
    'F1-score':                         (y_bin, dict(C, metric='F1-score')),
    'balance + probability':            (y_bin, dict(C, balance=True, probability=True, metric='balanced_accuracy')),
    'consensus + probability + addl':   (y_bin, dict(C, model_name='consensus', probability=True, inference_data_df=Xa, inference_score_df=ya_bin)),
    'strict + fixed + addl (crashed)':  (y_bin, dict(C, voting_strictness='strict', fixed_features=['f5'], inference_data_df=Xa, inference_score_df=ya_bin)),
    'RandomForest':                     (y_bin, dict(C, model_name='RandomForest')),
    'AdaBoostSVC (crashed on skl>=1.6)': (y_bin, dict(C, model_name='AdaBoostSVC', maxIter=1)),
    'regression MAE':                   (y_reg, dict()),
    'regression RMSE consensus':        (y_reg, dict(metric='RMSE', model_name='consensus')),
    'regression MAPE gaussianSVR':      (y_reg, dict(metric='MAPE', model_name='gaussianSVR')),
}
failed = 0
for name, (y, kw) in cases.items():
    d = tempfile.mkdtemp()
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            out = fibe(X.copy(), y.copy(), verbose=False, maxIter=kw.pop('maxIter', 2), output_dir=d, **kw)
        log = json.load(open(os.path.join(d, 'fibe_run_log.json')))
        sm = log['summary_metrics']
        key = 'balanced_accuracy' if 'balanced_accuracy' in sm else 'MAE'
        assert os.path.exists(os.path.join(d, 'fibe_run_log.txt')) and os.path.getsize(os.path.join(d, 'fibe_console.log')) > 0
        assert len(out[0]) == len(set(out[0])), 'duplicate features in final list'
        print(f'PASS {name:<36} final={out[0]}  {key}={sm[key]:.3f}' + (f"  AUROC={sm['AUROC']:.3f}" if 'AUROC' in sm else ''))
    except Exception:
        failed += 1
        print(f'FAIL {name}'); traceback.print_exc()
print(f'\n{len(cases) - failed}/{len(cases)} passed')
sys.exit(1 if failed else 0)
