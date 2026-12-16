"""FIBE 2 example: binary classification on the Wisconsin breast-cancer data shipped with scikit-learn.

    python examples/example_classification.py
"""
import numpy as np
from sklearn.datasets import load_breast_cancer

from fibe import curate, fibe, pool_runs

data = load_breast_cancer(as_frame=True)
X, y = data.data, data.target            # 569 tumours, 30 features, 1 = benign

# Make it look like real clinical data: a few missing values (FIBE imputes inside each training split)
rng = np.random.default_rng(0)
X = X.mask(rng.random(X.shape) < 0.03)

# 1) Curation: screen the table (no target involved) and see what would be dropped and why
cur = curate(X)
print(cur.report[['feature', 'kind', 'missing_fraction', 'action', 'reason', 'correlated_with']].head(10))

# 2) One FIBE run. For a paper, use model_name='consensus' and 3-5 seeds (see step 3).
res = fibe(cur.data, y, task_type='classification', model_name='linearSVC', random_seed=1, maxIter=2,
           probability=True, output_dir='example_results/seed_001')
print(res.ranking[['rank', 'feature', 'selection_frequency', 'stability_score']].head(10))
print(res.topk[['k', 'added', 'mean_balanced_accuracy', 'mean_accuracy']].head(10))

# Try a k chosen by hand on the same folds, without rerunning FIBE
four = res.ranking['feature'][:4].tolist()
print('top 4:', four, 'balanced accuracy', round(res.evaluate(four)['mean_balanced_accuracy'], 3))

# 3) Several seeds, pooled into one ranking (recommended for small or imbalanced data)
runs = [res] + [fibe(cur.data, y, task_type='classification', random_seed=s, maxIter=2, verbose=0) for s in (2, 3)]
pooled = pool_runs(runs)
print(pooled.summary())
pooled.save('example_results/pooled')
