"""A FIBE model fitted on all rows of a cohort, for predicting new subjects.

    model = result.fit_model()                     # final features of the run
    model = result.fit_model(['mri', 'sarnat'])    # or any feature list
    model.save('msdd_model.joblib')

    from fibe import load_model
    m = load_model('msdd_model.joblib')
    m.predict(new_patients)                        # DataFrame: predicted (original labels), probability, warnings

The saved file holds the fitted estimators WITH their preprocessing (training medians / modes and scaling), so new
subjects are imputed and scaled exactly like the training cohort. It also records the features, training ranges,
target coding, settings, versions and the cross-validated performance of the same feature set.
Only load model files you trust: like any pickle, a joblib file can run code when it is opened.
"""
import datetime as _dt
import platform

import joblib
import numpy as np
import pandas as pd

from ._version import __version__
from .models import fit_members, predict_members
from .selection import upsample_minority


def environment():
    import sklearn
    return {'fibe': __version__, 'python': platform.python_version(), 'numpy': np.__version__,
            'pandas': pd.__version__, 'scikit-learn': sklearn.__version__, 'platform': platform.platform()}


class FibeModel:
    """Fitted FIBE model. Attributes: features, task, target_map (original label -> 0/1), settings, metadata."""

    def __init__(self, fitted, features, task, target_map, settings, metadata):
        self.fitted = fitted
        self.features = list(features)
        self.task = task
        self.target_map = target_map
        self.settings = settings
        self.metadata = metadata

    # ------------------------------------------------------------------------------------------------------------
    @classmethod
    def fit(cls, ctx, features, probability=True, performance=None, note=''):
        """Fit on every row of a run's data (RunContext) with `features` (fixed features are added in front)."""
        feats = ctx.fixed + [f for f in features if f not in ctx.fixed]
        missing = [f for f in feats if f not in ctx.X.columns]
        if missing:
            raise ValueError(f'features not in the data: {missing}')
        X, y = ctx.X[feats], ctx.y
        if ctx.balance:
            X, y = upsample_minority(X, y)
        proba = probability and ctx.task == 'classification'
        fitted = fit_members(ctx.model, X, np.asarray(y).ravel(), ctx.task, proba)
        Xd = ctx.X[feats]
        ranges = pd.DataFrame({'min': Xd.min(), 'max': Xd.max(), 'median': Xd.median(),
                               'missing_fraction': Xd.isna().mean()})
        meta = {'created': _dt.datetime.now().isoformat(timespec='seconds'), 'environment': environment(),
                'n_training_rows': int(len(ctx.y)), 'training_ranges': ranges.to_dict(orient='index'),
                'class_counts': ({str(k): int(v) for k, v in ctx.y.value_counts().items()}
                                 if ctx.task == 'classification' else None),
                'cv_performance': performance, 'data_fingerprint': getattr(ctx, 'fingerprint', None), 'note': note}
        settings = {k: getattr(ctx, k) for k in ('metric', 'nFold', 'random_seed', 'stratify', 'balance')}
        settings['model'] = getattr(ctx, 'model_name', None)
        return cls(fitted, feats, ctx.task, getattr(ctx, 'target_map', None), settings, meta)

    # ------------------------------------------------------------------------------------------------------------
    def predict(self, feature_df, threshold=None, check_ranges=True):
        """Predict new subjects. Missing values are filled with the training medians / modes (when the run used
        preprocessing). Returns a DataFrame indexed like feature_df: predicted (original label), probability
        (classification, probability of the class coded 1), and 'warnings' (features outside the training range).
        threshold: classify as positive when probability >= threshold instead of the model's own decision
        (choose the operating point on cross-validated predictions, not on new data)."""
        if not isinstance(feature_df, pd.DataFrame):
            feature_df = pd.DataFrame(np.asarray(feature_df, float).reshape(-1, len(self.features)),
                                      columns=self.features)
        missing = [f for f in self.features if f not in feature_df.columns]
        if missing:
            raise ValueError(f'columns missing for this model: {missing}')
        X = feature_df[self.features].apply(pd.to_numeric, errors='coerce').astype(float)
        has_prep = hasattr(self.fitted['predict'][0], 'steps')
        if not has_prep and X.isna().any().any():
            raise ValueError('this model was trained without in-fold imputation; fill missing values first')
        pred, prob = predict_members(self.fitted, X, self.task)
        out = pd.DataFrame(index=feature_df.index)
        if self.task == 'classification':
            if threshold is not None:
                if prob is None:
                    raise ValueError('threshold needs a model fitted with probability=True')
                pred = (prob >= threshold).astype(int)
            inv = {v: k for k, v in (self.target_map or {}).items()}
            out['predicted'] = [inv.get(int(p), int(p)) for p in pred]
            if prob is not None:
                out['probability'] = prob
        else:
            out['predicted'] = pred
        if check_ranges:
            rng = self.metadata['training_ranges']
            out['warnings'] = [
                '; '.join([f'{f} missing' for f in self.features if pd.isna(row[f])] +
                          [f'{f}={row[f]:g} outside training range [{rng[f]["min"]:g}, {rng[f]["max"]:g}]'
                           for f in self.features if pd.notna(row[f]) and
                           (row[f] < rng[f]['min'] or row[f] > rng[f]['max'])])
                for _, row in X.iterrows()]
        return out

    def describe(self):
        perf = self.metadata.get('cv_performance') or {}
        main = [m for m in ('balanced_accuracy', 'accuracy', 'sensitivity', 'specificity', 'mae', 'r') if m in perf]
        lines = [f"FIBE {self.metadata['environment']['fibe']} model ({self.task}, {self.settings.get('model')})",
                 f"Features ({len(self.features)}): {', '.join(map(str, self.features))}",
                 f"Trained on {self.metadata['n_training_rows']} rows on {self.metadata['created']}"]
        if self.target_map:
            lines.append(f"Target coding: {self.target_map} (probability = class coded 1)")
        if main:
            lines.append('Cross-validated performance of this feature set: ' +
                         ', '.join(f"{m} {perf[m]['mean']:.3f} (sd {perf[m]['sd']:.3f})" for m in main))
        if self.metadata.get('note'):
            lines.append(f"Note: {self.metadata['note']}")
        return '\n'.join(lines)

    def __repr__(self):
        return f"FibeModel(\n{self.describe()}\n)"

    def save(self, path):
        """Save to a .joblib file and write a readable <name>_card.txt beside it."""
        joblib.dump(self, path)
        card = path.rsplit('.', 1)[0] + '_card.txt'
        with open(card, 'w', encoding='utf-8') as fh:
            fh.write(self.describe() + '\n\nTraining ranges:\n')
            fh.write(pd.DataFrame(self.metadata['training_ranges']).T.to_string() + '\n\nEnvironment:\n')
            for k, v in self.metadata['environment'].items():
                fh.write(f'  {k}: {v}\n')
        return path


def load_model(path):
    """Load a FibeModel saved with model.save(path). Only open files you trust (joblib uses pickle).
    Warns if the installed scikit-learn differs from the one the model was trained with."""
    m = joblib.load(path)
    if not isinstance(m, FibeModel):
        raise TypeError(f'{path} does not contain a FibeModel')
    import sklearn
    trained = m.metadata['environment']['scikit-learn']
    if trained != sklearn.__version__:
        import warnings
        warnings.warn(f'model trained with scikit-learn {trained}, now {sklearn.__version__}; predictions may differ. '
                      f'Refit from the saved run (fibe fit-model) if possible.')
    return m
