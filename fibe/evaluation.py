"""Scoring feature sets on a run's own outer folds, out-of-fold predictions, and external-cohort predictions.

Everything here uses the same partitions as the FI/BE search of that run (same seed, same splitter), and refits
the model (with its in-fold preprocessing) on the training part of each fold only.
"""
import numpy as np
import pandas as pd

from . import metrics as M
from .models import fit_predict
from .selection import make_cv, upsample_minority


class RunContext:
    """Everything needed to re-score any feature set on the outer folds of one FIBE run.

    X : all candidate + fixed feature columns (index reset); y : target Series (index reset);
    subjects : original row labels of X, in order.
    """

    def __init__(self, X, y, subjects, fixed, task, model, metric, nFold, random_seed, stratify, balance):
        self.X, self.y, self.subjects = X, y, subjects
        self.fixed = list(fixed)
        self.task, self.model, self.metric = task, model, metric
        self.nFold, self.random_seed, self.stratify, self.balance = nFold, random_seed, stratify, balance
        self._cache = {}

    def splits(self):
        cv = make_cv(self.nFold, self.random_seed, self.stratify)
        return list(cv.split(self.X, self.y))

    def evaluate(self, features, probability=False, with_fixed=True):
        """Score `features` (fixed features are added in front) on this run's outer folds.

        Returns a dict with per-fold lists 'folds_<m>' and 'mean_<m>', 'sd_<m>', 'se_<m>' for every summary metric
        and for the FIBE metric ('fibe_metric'), plus out-of-fold 'predictions' (DataFrame).
        """
        feats = (self.fixed if with_fixed else []) + [f for f in features if f not in self.fixed]
        key = (tuple(feats), probability)
        if key in self._cache:
            return self._cache[key]
        per, frames = [], []
        for fold, (tr, te) in enumerate(self.splits(), start=1):
            Xtr, ytr = self.X.iloc[tr][feats], self.y.iloc[tr]
            if self.balance:
                Xtr, ytr = upsample_minority(Xtr, ytr)
            pred, prob = fit_predict(self.model, Xtr, np.asarray(ytr).ravel(), self.X.iloc[te][feats], self.task,
                                     probability)
            yte = self.y.iloc[te].to_numpy()
            row = M.summary_metrics(self.task, yte, pred)
            row['fibe_metric'] = M.score(self.metric, yte, pred)
            per.append(row)
            frames.append(pd.DataFrame({'subject': [self.subjects[i] for i in te], 'fold': fold,
                                        'actual': yte, 'predicted': pred,
                                        **({'probability': prob} if prob is not None else {})}))
        per = pd.DataFrame(per)
        out = {'features': feats, 'n_features': len(feats), 'predictions': pd.concat(frames, ignore_index=True),
               'fold_scores': per.assign(fold=np.arange(1, len(per) + 1))}
        for c in per.columns:
            out[f'folds_{c}'] = per[c].tolist()
            out[f'mean_{c}'] = float(per[c].mean())
            out[f'sd_{c}'] = float(per[c].std(ddof=1))
            out[f'se_{c}'] = float(per[c].std(ddof=1) / np.sqrt(per[c].notna().sum()))
        self._cache[key] = out
        return out

    def with_seed(self, random_seed):
        """Same data, model and settings, different outer partitions."""
        other = RunContext(self.X, self.y, self.subjects, self.fixed, self.task, self.model, self.metric, self.nFold,
                           random_seed, self.stratify, self.balance)
        for attr in ('target_map', 'fingerprint', 'model_name'):
            setattr(other, attr, getattr(self, attr, None))
        return other

    def evaluate_resampled(self, features, n_repeats=20, first_seed=1000):
        """Score `features` on `n_repeats` NEW partitions (seeds first_seed, first_seed+1, ...), none of which was used
        to select features. Gives a less optimistic estimate than the run's own folds.
        Returns (per_partition DataFrame, summary DataFrame with mean, sd, 2.5 % and 97.5 % percentiles)."""
        rows = []
        for i in range(n_repeats):
            seed = first_seed + i
            e = self.with_seed(seed).evaluate(features)
            rows.append({'seed': seed, **{k[len('mean_'):]: v for k, v in e.items() if k.startswith('mean_')}})
        per = pd.DataFrame(rows)
        vals = per.drop(columns='seed')
        summary = pd.DataFrame({'mean': vals.mean(), 'sd': vals.std(ddof=1), 'p2.5': vals.quantile(0.025),
                                'p97.5': vals.quantile(0.975)})
        return per, summary

    def topk_table(self, ranked, k_max=None):
        """Score the top-k prefixes of `ranked` for k = 1 .. k_max (default: all)."""
        k_max = len(ranked) if k_max is None else min(k_max, len(ranked))
        rows = []
        for k in range(1, k_max + 1):
            e = self.evaluate(ranked[:k])
            row = {'k': k, 'features': ', '.join(map(str, ranked[:k])), 'added': ranked[k - 1]}
            row.update({key: v for key, v in e.items() if key.startswith(('mean_', 'se_'))})
            rows.append(row)
        return pd.DataFrame(rows)


def external_predictions(ctx, features, X_ext, y_ext=None, probability=False):
    """Fit on the whole FIBE cohort with `features` (+ fixed) and predict an external cohort.
    Returns (predictions DataFrame, metrics dict or None)."""
    feats = ctx.fixed + [f for f in features if f not in ctx.fixed]
    missing = [f for f in feats if f not in X_ext.columns]
    if missing:
        raise ValueError(f"external cohort lacks selected features: {missing}")
    Xtr, ytr = ctx.X[feats], ctx.y
    if ctx.balance:
        Xtr, ytr = upsample_minority(Xtr, ytr)
    pred, prob = fit_predict(ctx.model, Xtr, np.asarray(ytr).ravel(), X_ext[feats], ctx.task, probability)
    out = pd.DataFrame({'subject': list(X_ext.index), 'predicted': pred})
    if prob is not None:
        out['probability'] = prob
    scores = None
    if y_ext is not None:
        yv = np.asarray(y_ext).ravel()
        out.insert(1, 'actual', yv)
        scores = M.summary_metrics(ctx.task, yv, pred)
        scores['fibe_metric'] = M.score(ctx.metric, yv, pred)
    return out, scores
