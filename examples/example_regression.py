"""FIBE 2 example: regression on the diabetes-progression data shipped with scikit-learn.

    python examples/example_regression.py
"""
from sklearn.datasets import load_diabetes

from fibe import fibe

data = load_diabetes(as_frame=True)
X, y = data.data, data.target            # 442 patients, 10 features, disease progression after one year

# 'sex' is always kept in the model (fixed feature); FIBE selects among the others.
res = fibe(X, y, task_type='regression', model_name='linearSVR', fixed_features=['sex'], random_seed=1,
           maxIter=2, output_dir='example_results/regression')
print(res.forward_path)                  # why each ranked feature was added or skipped (MAE gain per step)
print(res.performance['mae'], res.performance['r'])
