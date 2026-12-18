# Copied from FIBE 2.0.0 (fibe/preprocessing.py) so FIBE 1.1 uses the same data curation. Keep in sync with the fibe-v2 branch.
"""In-fold preprocessing: imputation and scaling learned on training rows only.

`FoldPreprocessor` is placed in front of every model as a scikit-learn Pipeline step. Each time FIBE fits a model
(outer folds, inner forward-inclusion / backward-elimination folds, the top-k table, final out-of-fold predictions)
the step is refitted on that training split, and validation rows are only transformed with what was learned there:

* continuous columns: missing values -> training median (or mean); then standard (or min-max) scaling;
* binary columns (<= 2 distinct values): missing values -> training mode; never scaled, so 0/1 stays 0/1;
* optional: a 0/1 '<column>__missing' indicator for each column with missing training values.

Dropping features (too much missingness, rare binary flags, listed columns) is a separate, target-free step done
once before selection: see fibe.curation.
"""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.pipeline import Pipeline

# In-fold options (keys of the `preprocess` dict of fibe() that act inside each split)
INFOLD_DEFAULTS = {
    'continuous_impute': 'median',   # 'median' | 'mean'
    'scaling': 'standard',           # 'standard' | 'minmax' | None   (continuous columns only)
    'add_indicator': False,          # add <column>__missing indicators
    'binary_columns': None,          # explicit list; None = detect on the full table (<= 2 distinct values)
}


def detect_binary_columns(feature_df):
    """Columns with at most two distinct non-missing values. Uses no target information."""
    return [c for c in feature_df.columns if feature_df[c].dropna().nunique() <= 2]


class FoldPreprocessor(BaseEstimator, TransformerMixin):
    """Impute (and scale) with statistics of the rows it is fitted on.

    binary_columns : names of binary columns (mode-imputed, never scaled); other columns are continuous.
                     None = detect in the rows passed to fit.
    """

    def __init__(self, binary_columns=None, continuous_impute='median', scaling='standard', add_indicator=False):
        self.binary_columns = binary_columns
        self.continuous_impute = continuous_impute
        self.scaling = scaling
        self.add_indicator = add_indicator

    def fit(self, X, y=None):
        X = self._as_frame(X)
        self.columns_ = list(X.columns)
        binary = set(detect_binary_columns(X) if self.binary_columns is None else self.binary_columns)
        self.is_binary_ = np.array([c in binary for c in self.columns_])
        A = X.to_numpy(dtype=float)
        fill = np.zeros(A.shape[1])
        center = np.zeros(A.shape[1])
        spread = np.ones(A.shape[1])
        for j in range(A.shape[1]):
            col = A[:, j]
            obs = col[~np.isnan(col)]
            if obs.size == 0:                       # column entirely missing in this split
                continue
            if self.is_binary_[j]:
                vals, counts = np.unique(obs, return_counts=True)
                fill[j] = vals[np.argmax(counts)]   # ties -> smaller value (deterministic)
            elif self.continuous_impute == 'mean':
                fill[j] = obs.mean()
            elif self.continuous_impute == 'median':
                fill[j] = np.median(obs)
            else:
                raise ValueError("continuous_impute must be 'median' or 'mean'")
            if not self.is_binary_[j] and self.scaling is not None:
                filled = np.where(np.isnan(col), fill[j], col)   # scaling statistics after imputation
                if self.scaling == 'standard':
                    center[j], s = filled.mean(), filled.std()
                elif self.scaling == 'minmax':
                    center[j], s = filled.min(), filled.max() - filled.min()
                else:
                    raise ValueError("scaling must be 'standard', 'minmax' or None")
                spread[j] = s if s > 0 else 1.0
        self.fill_values_ = fill
        self.center_ = center
        self.scale_ = spread
        self.indicator_columns_ = [j for j in range(A.shape[1]) if self.add_indicator and np.isnan(A[:, j]).any()]
        self.n_features_in_ = A.shape[1]
        return self

    def transform(self, X):
        X = self._as_frame(X)
        if list(X.columns) != self.columns_:
            raise ValueError('FoldPreprocessor: columns differ from those seen in fit')
        A = X.to_numpy(dtype=float)
        miss = np.isnan(A)
        out = (np.where(miss, self.fill_values_, A) - self.center_) / self.scale_
        if self.indicator_columns_:
            out = np.hstack([out, miss[:, self.indicator_columns_].astype(float)])
        return out

    def get_feature_names_out(self, input_features=None):
        return np.array(self.columns_ + [f'{self.columns_[j]}__missing' for j in self.indicator_columns_], dtype=object)

    @staticmethod
    def _as_frame(X):
        return X if isinstance(X, pd.DataFrame) else pd.DataFrame(np.asarray(X, dtype=float))


def make_preprocessor(options, feature_df=None):
    """FoldPreprocessor from in-fold options. Binary columns are detected once on the full feature table when not
    given, so every split treats a column the same way."""
    opts = {**INFOLD_DEFAULTS, **(options or {})}
    unknown = set(opts) - set(INFOLD_DEFAULTS)
    if unknown:
        raise ValueError(f'unknown in-fold preprocessing options: {sorted(unknown)}')
    binary = opts['binary_columns']
    if binary is None and feature_df is not None:
        binary = detect_binary_columns(feature_df)
    return FoldPreprocessor(binary_columns=binary, continuous_impute=opts['continuous_impute'],
                            scaling=opts['scaling'], add_indicator=opts['add_indicator'])


def wrap_model(model, preprocessor):
    """Pipeline(preprocessor, model) for one estimator or for each estimator of a consensus dict."""
    if model is None or preprocessor is None:
        return model
    if isinstance(model, dict):
        return {k: Pipeline([('prep', clone(preprocessor)), ('model', v)]) for k, v in model.items()}
    return Pipeline([('prep', clone(preprocessor)), ('model', model)])
