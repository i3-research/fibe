"""Saved FIBE 1.1 model: the final feature set fitted on all rows, ready to predict new subjects.

    from fibe_model import load_model
    m = load_model('fibe_runs/run_.../model_final.joblib')
    m.predict(new_df)          # DataFrame: predicted (+ probability for classification), warnings

A FibeModel holds the fitted estimator(s) with their in-fold imputation and scaling values, the feature list, how
raw columns were coded (when data_cleaning=True), the training range of each feature, the cross-validated
performance of the feature set, and the package versions. It holds no patient rows.

Open only model files you trust: like any pickle file, a .joblib file can run code when loaded.
"""
import json
import os
import platform
import warnings
from datetime import datetime

import joblib
import numpy as np
import pandas as pd
import sklearn


class CurationSpec:
    """What apply_curation() needs to code new rows like the training cohort (no data rows kept)."""

    def __init__(self, curation_result):
        self.columns = list(curation_result.data.columns)
        self.mappings = dict(curation_result.mappings)
        self.settings = dict(curation_result.settings)


class FibeModel:
    def __init__(self, estimator, features, task_type, model_name, probability, curation=None, class_labels=None,
                 training_ranges=None, performance=None, eval_seed=None, random_seed=None, n_train=None,
                 balance=False, note=None, fibe_version=None):
        self.estimator = estimator            # fitted estimator, or dict of fitted estimators for 'consensus'
        self.features = list(features)        # columns the estimator expects, in order
        self.task_type = task_type
        self.model_name = model_name
        self.probability = probability
        self.curation = curation              # CurationSpec or None
        self.class_labels = class_labels
        self.training_ranges = training_ranges or {}
        self.performance = performance or {}
        self.eval_seed = eval_seed
        self.random_seed = random_seed
        self.n_train = n_train
        self.balance = balance
        self.note = note
        self.fibe_version = fibe_version
        self.created = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        self.versions = {'python': platform.python_version(), 'numpy': np.__version__, 'pandas': pd.__version__,
                         'scikit-learn': sklearn.__version__}

    # ------------------------------------------------------------------ prediction
    def prepare(self, df):
        """Raw new rows -> the coded feature table the estimator expects."""
        if not isinstance(df, pd.DataFrame):
            df = pd.DataFrame(np.asarray(df), columns=self.features)
        if self.curation is not None:
            from fibe_functions import apply_curation
            coded = apply_curation(df, self.curation)
            extra = [c for c in self.features if c not in coded.columns and c in df.columns]   # fixed features passed as a separate table
            if extra:
                coded = pd.concat([df[extra], coded], axis=1)
            df = coded
        missing = [c for c in self.features if c not in df.columns]
        if missing:
            raise ValueError(f'new data lacks columns {missing}')
        X = df[self.features].apply(pd.to_numeric, errors='coerce').replace([np.inf, -np.inf], np.nan)
        return X

    def predict(self, df, threshold=None):
        """predicted value/class for each row, the probability of the positive class (classification with
        probability outputs), and a warnings column (missing values filled, values outside the training range).
        threshold: classify by probability >= threshold instead of the model's own decision."""
        X = self.prepare(df)
        notes = [[] for _ in range(len(X))]
        for c in self.features:
            col = X[c].to_numpy(dtype=float)
            lo_hi = self.training_ranges.get(c)
            for i, v in enumerate(col):
                if np.isnan(v):
                    notes[i].append(f'{c} missing (filled)')
                elif lo_hi is not None and (v < lo_hi[0] or v > lo_hi[1]):
                    notes[i].append(f'{c}={v:g} outside training range [{lo_hi[0]:g}, {lo_hi[1]:g}]')
        if any(X.isna().any()) and not self._has_imputer():
            raise ValueError('new data has missing values and this model has no imputation step (legacy_mode); fill them first')
        out = pd.DataFrame(index=X.index)
        est = self.estimator
        if isinstance(est, dict):
            preds = [m.predict(X) for m in est.values()]
            if self.task_type == 'regression':
                out['predicted'] = np.mean(preds, axis=0)
            else:
                from collections import Counter
                out['predicted'] = [Counter(v).most_common(1)[0][0] for v in zip(*preds)]
                if all(hasattr(m, 'predict_proba') for m in est.values()) and self.class_labels and len(self.class_labels) == 2:
                    out['probability'] = np.mean([self._pos_proba(m, X) for m in est.values()], axis=0)
        else:
            out['predicted'] = est.predict(X)
            if self.task_type == 'classification' and hasattr(est, 'predict_proba') and self.class_labels and len(self.class_labels) == 2:
                try:
                    out['probability'] = self._pos_proba(est, X)
                except Exception:
                    pass
        if threshold is not None:
            if 'probability' not in out:
                raise ValueError('threshold needs probability outputs: fit with probability=True')
            neg, pos = self.class_labels
            out['predicted'] = np.where(out['probability'] >= threshold, pos, neg)
        out['warnings'] = ['; '.join(n) for n in notes]
        return out

    def _pos_proba(self, m, X):
        classes = list(m.classes_)
        return m.predict_proba(X)[:, classes.index(self.class_labels[1])]

    def _has_imputer(self):
        ests = self.estimator.values() if isinstance(self.estimator, dict) else [self.estimator]
        return all(hasattr(e, 'named_steps') and 'prep' in e.named_steps for e in ests)

    # ------------------------------------------------------------------ saving
    def card(self):
        lines = ['FIBE model card', '=' * 60,
                 f'created            : {self.created} (FIBE {self.fibe_version})',
                 f'task               : {self.task_type}',
                 f'model              : {self.model_name}{" (probability outputs)" if self.probability else ""}',
                 f'features ({len(self.features)})      : {self.features}',
                 f'trained on         : {self.n_train} subjects, all rows{" (training balanced)" if self.balance else ""}',
                 f'class labels       : {self.class_labels}' if self.task_type == 'classification' else '',
                 f'raw-data coding    : {"FIBE 2 curate() mappings stored; pass raw columns" if self.curation else "none: pass coded numeric columns"}',
                 f'preprocessing      : {"in-fold imputation (median/mode) + scaling stored in the pipeline" if self._has_imputer() else "none"}',
                 f'performance folds  : eval_seed={self.eval_seed} (selection random_seed={self.random_seed})',
                 'cross-validated performance of this feature set:']
        lines += [f'    {k:<18}: {v}' for k, v in self.performance.items()]
        lines += ['training ranges:'] + [f'    {k}: {v}' for k, v in self.training_ranges.items()]
        lines += [f'versions           : {self.versions}']
        if self.note:
            lines.append(f'note               : {self.note}')
        lines.append('Performance above was estimated on data that also chose the features; validate on an external cohort before clinical use.')
        return '\n'.join(l for l in lines if l != '')

    def save(self, path):
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        joblib.dump(self, path)
        with open(os.path.splitext(path)[0] + '_card.txt', 'w', encoding='utf-8') as f:
            f.write(self.card() + '\n')
        return path


def load_model(path):
    """Load a FibeModel saved by fibe(save_model=True) or FibeModel.save(). Only open files you trust."""
    m = joblib.load(path)
    if m.versions.get('scikit-learn') != sklearn.__version__:
        warnings.warn(f"model trained with scikit-learn {m.versions.get('scikit-learn')}, installed {sklearn.__version__}: "
                      'predictions may differ; refit if possible.')
    return m


def training_ranges(X):
    return {str(c): [float(np.nanmin(X[c])), float(np.nanmax(X[c]))] for c in X.columns
            if X[c].notna().any()}
