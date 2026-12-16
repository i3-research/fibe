"""From N outer-fold feature lists to one final feature set: stability-rank ordering + a rule for k.

Step 1 - rank (stability_rank)
    In a fold list of length L, the feature at position r (1 = first) scores (L - r + 1) / L; a feature that the
    fold did not select scores 0. The stability-rank score is the mean over all fold lists, i.e.
        score = selection frequency x mean normalised position
    (a length-normalised Borda count). A feature scores 1 only if every fold selects it first. No threshold is
    involved, so the ranking does not depend on the length of the longest list (the 'Km' of v1 weighted voting).

    Example, lists [A B C D], [A C], [B A D]:
        A = (4/4 + 2/2 + 2/3) / 3 = 0.889    B = (3/4 + 0 + 3/3) / 3 = 0.583
        C = (2/4 + 1/2 + 0) / 3   = 0.333    D = (1/4 + 0 + 1/3) / 3 = 0.194

Step 2 - choose how many of the ranked features to keep (k)
    Every top-k set (k = 1 .. all ranked features) is scored on the run's own outer folds, giving the top-k table.
    k_rule='forward' (default) walks down the ranking and keeps a feature only if adding it to the features kept so
    far improves the out-of-fold score (classification: mean of accuracy and balanced accuracy; regression: MAE);
    it stops after `patience` features in a row that do not help. A strong but redundant feature is skipped, and
    later weak features cannot sneak in under a tolerance.
    Other rules: 'within' (smallest k whose accuracy and balanced accuracy are each within `tol` of the best k),
    '1se' (smallest k within one standard error of the best), 'argmax' (best k), 'fixed' (k given by the user).
"""
from collections import Counter

import numpy as np
import pandas as pd

from .metrics import LOWER_IS_BETTER

K_RULES = ('forward', 'within', '1se', 'argmax', 'fixed')
CLASSIFICATION_GAINS = ('mean', 'balanced_accuracy', 'accuracy', 'both')
REGRESSION_GAINS = ('mae', 'mape', 'r')


# ---------------------------------------------------------------------------------------------------------------
# Step 1: ranking
# ---------------------------------------------------------------------------------------------------------------
def position_scores(fold_list, normalisation='length'):
    """Position score of every feature in one ordered fold list."""
    L = len(fold_list)
    if L == 0:
        return {}
    if normalisation == 'length':
        return {f: (L - r) / L for r, f in enumerate(fold_list)}
    if normalisation == 'mass':          # each list's scores sum to 1 (sensitivity analysis)
        total = L * (L + 1) / 2.0
        return {f: (L - r) / total for r, f in enumerate(fold_list)}
    raise ValueError("normalisation must be 'length' or 'mass'")


def stability_rank(fold_lists, normalisation='length'):
    """Rank every feature that appears in at least one fold list, best first.

    Works for the N lists of one run or for the pooled lists of several runs (seeds).
    Columns: rank, feature, n_lists_selected, selection_frequency, mean_norm_position, stability_score,
    mean_position (1-based, over the lists that selected the feature), positions (per list, None if absent).
    Ties are broken by selection frequency, then mean normalised position, then name.
    """
    cols = ['rank', 'feature', 'n_lists_selected', 'selection_frequency', 'mean_norm_position', 'stability_score',
            'mean_position', 'positions']
    N = len(fold_lists)
    if N == 0:
        return pd.DataFrame(columns=cols)
    per_list = [position_scores(fl, normalisation) for fl in fold_lists]
    rows = []
    for f in sorted({f for fl in fold_lists for f in fl}, key=str):
        present = [d[f] for d in per_list if f in d]
        pos = [fl.index(f) + 1 if f in fl else None for fl in fold_lists]
        rows.append({'feature': f, 'n_lists_selected': len(present), 'selection_frequency': len(present) / N,
                     'mean_norm_position': float(np.mean(present)), 'stability_score': float(np.sum(present) / N),
                     'mean_position': float(np.mean([p for p in pos if p is not None])), 'positions': pos})
    df = pd.DataFrame(rows)
    df['_s'] = df['stability_score'].round(12)      # rounding guards against float noise in ties
    df['_m'] = df['mean_norm_position'].round(12)
    df['_n'] = df['feature'].astype(str)
    df = (df.sort_values(['_s', 'selection_frequency', '_m', '_n'], ascending=[False, False, False, True])
            .drop(columns=['_s', '_m', '_n']).reset_index(drop=True))
    df.insert(0, 'rank', np.arange(1, len(df) + 1))
    return df[cols]


def legacy_weighted_vote(fold_lists):
    """FIBE v1 'weighted' voting, kept only to compare against v1 results (not used by fibe()).
    Score = sum over lists of (Km - position0), Km = longest list; keep scores >= Km plus features selected in
    >= 60 % of lists."""
    if not fold_lists:
        return []
    n = len(fold_lists)
    counts = Counter(f for fl in fold_lists for f in fl)
    strict = [f for f, c in counts.items() if c >= max(1, round(0.6 * n))]
    km = max(len(fl) for fl in fold_lists)
    total = {}
    for fl in fold_lists:
        for i, f in enumerate(fl):
            total[f] = total.get(f, 0) + (km - i)
    out = [f for f, w in sorted(total.items(), key=lambda x: x[1], reverse=True) if w >= km]
    return out + [f for f in strict if f not in out]


# ---------------------------------------------------------------------------------------------------------------
# Step 2: choosing k
# ---------------------------------------------------------------------------------------------------------------
def choose_k(topk, metric='balanced_accuracy', rule='1se', tol=0.02, k=None):
    """Pick k from a top-k table (columns k, mean_<metric>, se_<metric>).

    'argmax' best mean; '1se' smallest k within one SE of the best; 'within' (classification) smallest k whose
    accuracy and balanced accuracy are both within `tol` of their best; 'fixed' the given k (capped at the table).
    Error metrics (mae, mape, rmse) are minimised.
    """
    if topk.empty:
        return None
    if rule == 'fixed':
        if k is None or int(k) < 1:
            raise ValueError("k_rule='fixed' needs a positive integer k")
        return int(min(int(k), int(topk['k'].max())))
    mean, se = topk[f'mean_{metric}'], topk[f'se_{metric}']
    if metric in LOWER_IS_BETTER:
        mean = -mean
    best = int(mean.values.argmax())
    if rule == 'argmax':
        return int(topk['k'].iloc[best])
    if rule == '1se':
        return int(topk.loc[mean >= mean.iloc[best] - se.iloc[best], 'k'].min())
    if rule == 'within':
        if 'mean_accuracy' not in topk:
            raise ValueError("k_rule='within' is for classification only")
        acc, ba = topk['mean_accuracy'], topk['mean_balanced_accuracy']
        ok = (acc >= acc.max() - tol - 1e-12) & (ba >= ba.max() - tol - 1e-12)
        return int(topk.loc[ok, 'k'].min()) if ok.any() else int(topk['k'].iloc[int(ba.values.argmax())])
    raise ValueError(f"k_rule must be one of {K_RULES}")


def forward_select(ranked, evaluate, gain_metric='mean', min_gain=0.0, patience=3, max_features=None):
    """Walk down `ranked`; keep a feature only if it improves the score of the features kept so far.

    evaluate     : function(list of features) -> dict with per-fold lists 'folds_<metric>' (see evaluation.py).
    gain_metric  : classification 'mean' (mean of accuracy and balanced accuracy), 'balanced_accuracy', 'accuracy',
                   'both' (balanced accuracy must improve and accuracy must not drop);
                   regression 'mae', 'mape' (error must drop) or 'r' (correlation must rise).
    min_gain     : the mean per-fold gain must be larger than this number, or 'se' = its standard error.
    patience     : stop after this many consecutive skipped features (None = try every feature).
    max_features : stop when this many features are kept.
    Returns (selected, path DataFrame with one row per decision, evaluation of the selected set).
    """
    ranked = list(ranked)
    if not ranked:
        return [], pd.DataFrame(), None
    regression = gain_metric in REGRESSION_GAINS
    if not regression and gain_metric not in CLASSIFICATION_GAINS:
        raise ValueError(f"gain_metric must be one of {CLASSIFICATION_GAINS} (classification) "
                         f"or {REGRESSION_GAINS} (regression)")
    selected = ranked[:1]
    cur = evaluate(selected)

    def report(ev):
        if regression:
            return {'mae': ev['mean_mae'], 'mape': ev['mean_mape'], 'r': ev['mean_r']}
        return {'accuracy': ev['mean_accuracy'], 'balanced_accuracy': ev['mean_balanced_accuracy']}

    rows = [{'step': 0, 'candidate': selected[0], 'decision': 'start', 'n_selected': 1, **report(cur),
             'gain': np.nan, 'threshold': np.nan}]
    misses = 0
    for step, f in enumerate(ranked[1:], start=1):
        if max_features is not None and len(selected) >= max_features:
            break
        cand = evaluate(selected + [f])
        if regression:
            sign = -1.0 if gain_metric in LOWER_IS_BETTER else 1.0
            d = sign * np.subtract(cand[f'folds_{gain_metric}'], cur[f'folds_{gain_metric}'])
            d_acc = None
        else:
            d_ba = np.subtract(cand['folds_balanced_accuracy'], cur['folds_balanced_accuracy'])
            d_acc = np.subtract(cand['folds_accuracy'], cur['folds_accuracy'])
            d = {'balanced_accuracy': d_ba, 'accuracy': d_acc, 'mean': (d_ba + d_acc) / 2, 'both': d_ba}[gain_metric]
        thr = (float(np.std(d, ddof=1) / np.sqrt(len(d))) if len(d) > 1 else 0.0) if min_gain == 'se' \
            else float(min_gain)
        gain = float(np.nanmean(d)) if regression else float(np.mean(d))
        ok = gain > thr + 1e-12
        if gain_metric == 'both':
            ok = ok and float(np.mean(d_acc)) >= -1e-12
        rows.append({'step': step, 'candidate': f, 'decision': 'added' if ok else 'skipped',
                     'n_selected': len(selected) + int(ok), **report(cand), 'gain': gain, 'threshold': thr})
        if ok:
            selected, cur, misses = selected + [f], cand, 0
        else:
            misses += 1
            if patience is not None and misses >= patience:
                break
    return selected, pd.DataFrame(rows), cur
