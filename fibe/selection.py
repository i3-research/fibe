"""Forward inclusion / backward elimination (FI/BE) inside nested cross-validation.

For each of the N outer folds, FIBE searches a feature list on the outer training part only, scoring every candidate
set by N-fold inner cross-validation. The result is one ordered list per outer fold (inclusion order after backward
elimination); fibe.voting turns the N lists into the final feature set.

The search is the FIBE v1 algorithm (tolerance, maxFeatures, maxIter), with the v1 bugs fixed:
balancing only touches training splits, binaryROC is minimised, single-class folds do not crash.
"""
import copy

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.utils import resample

from . import metrics as M
from .models import members


class _StratifiedKFold1D(StratifiedKFold):
    """StratifiedKFold that accepts a one-column DataFrame target."""
    def split(self, X, y=None, groups=None):
        return super().split(X, np.asarray(y).ravel(), groups)


def make_cv(nFold, random_seed, stratify=False):
    """The fold splitter used at every level (outer, inner, evaluation). Same seed -> same partitions."""
    if stratify:
        return _StratifiedKFold1D(n_splits=nFold, shuffle=True, random_state=random_seed)
    return KFold(n_splits=nFold, shuffle=True, random_state=random_seed)


def upsample_minority(X, y):
    """Upsample the minority class of a TRAINING split to the size of the majority class (v1 balanceData).
    Never applied to validation or test rows."""
    df = pd.concat([y, X], axis=1)
    df.columns = ['__target__'] + list(X.columns)
    counts = df['__target__'].value_counts()
    majority, minority = counts.idxmax(), counts.idxmin()
    df_maj = df[df['__target__'] == majority]
    df_min = df[df['__target__'] == minority]
    df_min_up = resample(df_min, replace=True, n_samples=df_maj.shape[0], random_state=123)
    df_up = pd.concat([df_maj, df_min_up])
    return df_up.drop(columns='__target__'), df_up['__target__']


def inner_cv_score(features, X, y, fixed, cv, balance, model, metric):
    """Mean inner-CV score of one candidate feature list (fixed features are always included).
    For consensus, every member is scored separately in every inner fold and the scores are averaged (as v1)."""
    scores = []
    for tr, va in cv.split(X, y):
        Xtr, Xva = X.iloc[tr][features], X.iloc[va][features]
        ytr, yva = y.iloc[tr], y.iloc[va]
        if fixed is not None:
            Xtr = pd.concat([fixed.iloc[tr], Xtr], axis=1)
            Xva = pd.concat([fixed.iloc[va], Xva], axis=1)
        if balance:
            Xtr, ytr = upsample_minority(Xtr, ytr)
        for est in members(model):
            est.fit(Xtr, np.asarray(ytr).ravel())
            scores.append(M.score(metric, yva, est.predict(Xva)))
    return float(np.mean(scores))


def search_fold(X, y, fixed, cv, *, model, metric, minimize, tolerance, maxFeatures, maxIter, balance,
                log=lambda *a: None, trace=None):
    """FI/BE search on one outer training part. Returns the selected feature list (inclusion order).

    X, y   : outer training rows (candidate features only); fixed: matching fixed-feature rows or None.
    cv     : inner splitter (FIBE uses the same splitter object for outer and inner folds).
    trace  : optional list; one dict per scored candidate set is appended (round, phase, step, candidate,
             score, chosen, decision, best score after the step). Recording never changes the search.
    """
    columns = list(X.columns)
    score = lambda feats: inner_cv_score(feats, X, y, fixed, cv, balance, model, metric)
    best_so_far = float('inf') if minimize else float('-inf')
    filler = best_so_far          # score given to features that are already selected
    selected, best_features = [], []
    flag_fi = flag_be = False
    previous = None

    better = (lambda a, b: a < b) if minimize else (lambda a, b: a > b)
    pick = np.argmin if minimize else np.argmax
    extreme = np.min if minimize else np.max
    within = ((lambda v: v <= best_so_far * (1 + tolerance)) if minimize
              else (lambda v: v >= best_so_far * (1 - tolerance)))

    for it in range(maxIter):
        # ---------------- forward inclusion ----------------
        n_tolerated = 0
        for q in range(len(columns)):
            before = list(selected)
            trial = [filler if f in selected else score(selected + [f]) for f in columns]
            top = extreme(trial)
            idx = int(pick(trial))
            if within(top):
                selected.append(columns[idx])
                worse = (top > best_so_far) if minimize else (top < best_so_far)
                decision = 'added_tolerated' if worse else 'added'
                stop = False
                if worse:
                    n_tolerated += 1
                    log(2, f"  FI: '{selected[-1]}' kept under tolerance ({n_tolerated}/{maxFeatures})")
                    if n_tolerated == maxFeatures:
                        log(2, f"  FI: tolerance budget used; best list stays {best_features}")
                        stop = True
                if not stop and better(top, best_so_far):
                    best_so_far = top
                    best_features = copy.deepcopy(selected)
                    n_tolerated = 0
                    log(2, f"  FI: + '{selected[-1]}' -> {metric} {best_so_far:.4f}")
                _rec_fi(trace, it, q + 1, columns, trial, before, idx, decision, best_so_far)
                if stop:
                    break
            else:
                _rec_fi(trace, it, q + 1, columns, trial, before, idx, 'stop: none within tolerance', best_so_far)
                flag_fi = True
                break
        selected = copy.deepcopy(best_features)
        if len(selected) == 1:
            break

        # ---------------- backward elimination ----------------
        for q in range(len(selected)):
            if len(selected) <= 1:      # v1 crashed here (empty candidate list)
                break
            cands = list(selected)
            trial = [score([g for g in selected if g != f]) for f in selected]
            top = extreme(trial)
            idx = int(pick(trial))
            if better(top, best_so_far):
                best_so_far = top
                removed = selected[idx]
                selected.remove(removed)
                log(2, f"  BE: - '{removed}' -> {metric} {best_so_far:.4f}")
                _rec_be(trace, it, q + 1, cands, trial, idx, 'removed', best_so_far)
            else:
                _rec_be(trace, it, q + 1, cands, trial, idx, 'stop: no removal improves', best_so_far)
                flag_be = True
                break

        if flag_fi and flag_be:
            break
        if it == 0:
            previous = copy.deepcopy(selected)
        elif sorted(previous) == sorted(selected):
            break
        else:
            previous = copy.deepcopy(selected)
    return selected


def _rec_fi(trace, it, step, columns, trial, before, idx, decision, best):
    if trace is None:
        return
    for j, (f, v) in enumerate(zip(columns, trial)):
        if f in before:
            continue            # already selected: not scored
        trace.append({'round': it + 1, 'phase': 'FI', 'step': step, 'set_before': ' + '.join(map(str, before)),
                      'candidate': f, 'score': float(v), 'chosen': j == idx and decision.startswith('added'),
                      'decision': decision if j == idx else '', 'best_score_after': float(best)})


def _rec_be(trace, it, step, cands, trial, idx, decision, best):
    if trace is None:
        return
    for j, (f, v) in enumerate(zip(cands, trial)):
        trace.append({'round': it + 1, 'phase': 'BE', 'step': step, 'set_before': ' + '.join(map(str, cands)),
                      'candidate': f, 'score': float(v), 'chosen': j == idx and decision == 'removed',
                      'decision': decision if j == idx else '', 'best_score_after': float(best)})


def outer_fold_lists(X, y, fixed, *, nFold, random_seed, stratify, model, metric, task, tolerance, maxFeatures,
                     maxIter, balance, log=lambda *a: None, checkpoint=None):
    """Run the FI/BE search in every outer fold.

    checkpoint : optional object with load(fold) -> (list, trace) or None and save(fold, list, trace); a fold that
                 is already checkpointed is not searched again (resume after an interruption).
    Returns (fold_lists, traces, cv) with traces = one list of trace rows per fold.
    """
    minimize = metric in M.LOWER_IS_BETTER
    cv = make_cv(nFold, random_seed, stratify)
    fold_lists, traces = [], []
    for k, (tr, _) in enumerate(cv.split(X, y), start=1):
        done = checkpoint.load(k) if checkpoint is not None else None
        if done is not None:
            sel, trace = done
            log(1, f"Outer fold {k}/{nFold}: resumed from checkpoint, {len(sel)} features {sel}")
        else:
            log(1, f"Outer fold {k}/{nFold}: FI/BE search on {len(tr)} rows")
            trace = []
            sel = search_fold(X.iloc[tr], y.iloc[tr], fixed.iloc[tr] if fixed is not None else None, cv,
                              model=model, metric=metric, minimize=minimize, tolerance=tolerance,
                              maxFeatures=maxFeatures, maxIter=maxIter, balance=balance, log=log, trace=trace)
            log(1, f"Outer fold {k}/{nFold}: {len(sel)} features {sel}")
            if checkpoint is not None:
                checkpoint.save(k, sel, trace)
        fold_lists.append(sel)
        traces.append(trace)
    return fold_lists, traces, cv
