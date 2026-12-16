"""Pooling several FIBE runs (different random seeds) into one ranking and one feature set.

One run gives N fold lists from one partition of the data. The weaker features of such a list change from seed to
seed, mostly because the number of outcome events is limited. Running 3-5 seeds and pooling their fold lists gives a
ranking that depends much less on one partition:

    runs = [fibe(X, y, random_seed=s, ...) for s in (1, 2, 3, 4, 5)]
    pooled = pool_runs(runs)
    pooled.ranking            # stability-rank over all 5 x N fold lists
    pooled.topk               # each top-k set scored on every run's own folds, averaged
    pooled.features           # set chosen by the k rule on all runs' folds together

Each run keeps its own partition, model and preprocessing; pooled scores average over all runs' outer folds.
"""
import numpy as np
import pandas as pd

from .voting import choose_k, forward_select, stability_rank


class PooledResult:
    def __init__(self, **kw):
        self.__dict__.update(kw)

    def summary(self):
        lines = [f"Pooled {self.n_runs} runs (seeds {self.seeds}), {self.n_lists} fold lists, "
                 f"{len(self.ranking)} features ranked",
                 f"k rule '{self.k_rule}': k = {self.k}",
                 f"Final features ({len(self.features)}): {self.features}"]
        return '\n'.join(lines)

    def __repr__(self):
        return f"PooledResult(\n{self.summary()}\n)"

    def evaluate(self, features):
        """Score a feature list on every run's folds; returns per-run means and their average."""
        return _pooled_eval(self._runs, list(features))

    def evaluate_resampled(self, features=None, n_repeats=20, first_seed=1000):
        """Score a feature list (default: the pooled set) on new partitions; see FibeResult.evaluate_resampled."""
        feats = self.selected if features is None else list(features)
        return self._runs[0]._ctx.evaluate_resampled(feats, n_repeats, first_seed)

    def fit_model(self, features=None, probability=True, note=''):
        """Model fitted on all rows with the pooled set (or `features`); see FibeResult.fit_model."""
        feats = self.selected if features is None else list(features)
        from .model import FibeModel
        ev = _pooled_eval(self._runs, feats)
        perf = {c[len('mean_'):]: {'mean': ev[c], 'sd': ev['sd_' + c[len('mean_'):]]}
                for c in ev if c.startswith('mean_')}
        return FibeModel.fit(self._runs[0]._ctx, feats, probability=probability and self._runs[0].task ==
                             'classification', performance=perf,
                             note=note or f'pooled set of {self.n_runs} runs (seeds {self.seeds})')

    def save(self, output_dir, save_model=True):
        import json
        import os
        os.makedirs(output_dir, exist_ok=True)
        with open(os.path.join(output_dir, 'pooled_fold_lists.json'), 'w', encoding='utf-8') as fh:
            json.dump({'seeds': self.seeds, 'features': self.features, 'k': self.k, 'k_rule': self.k_rule,
                       'fold_lists': [r.fold_lists for r in self._runs]}, fh, indent=2, default=str)
        if save_model:
            self.fit_model().save(os.path.join(output_dir, 'model_pooled.joblib'))
        self.ranking.to_csv(os.path.join(output_dir, 'pooled_ranking.csv'), index=False)
        self.topk.to_csv(os.path.join(output_dir, 'pooled_topk.csv'), index=False)
        if self.forward_path is not None:
            self.forward_path.to_csv(os.path.join(output_dir, 'pooled_forward_path.csv'), index=False)
        with open(os.path.join(output_dir, 'pooled_summary.txt'), 'w', encoding='utf-8') as fh:
            fh.write(self.summary() + '\n')
        return output_dir


def _pooled_eval(runs, features):
    """Evaluate `features` on each run's outer folds; fold lists are concatenated over runs."""
    evs = [r._ctx.evaluate(features) for r in runs]
    out = {'per_run': evs}
    for key in evs[0]:
        if key.startswith('folds_'):
            out[key] = [v for e in evs for v in e[key]]
    for key in [k for k in out if k.startswith('folds_')]:
        m = key[len('folds_'):]
        vals = np.asarray(out[key], float)
        out[f'mean_{m}'] = float(np.nanmean(vals))
        out[f'sd_{m}'] = float(np.nanstd(vals, ddof=1))
        out[f'se_{m}'] = float(np.nanstd(vals, ddof=1) / np.sqrt(np.sum(~np.isnan(vals))))
        out[f'sd_between_runs_{m}'] = float(np.std([e[f'mean_{m}'] for e in evs], ddof=1)) if len(evs) > 1 else 0.0
    return out


def pool_runs(runs, k_rule=None, k=None, gain_metric=None, min_gain=None, patience=None, max_features=None,
              tol=None, k_max=None):
    """Pool FibeResults of the same data (typically different random_seed). The k rule and its settings default to
    those of the first run. k_max limits the top-k table (default: all ranked features)."""
    if not runs:
        raise ValueError('no runs to pool')
    if any(r._ctx is None for r in runs):
        raise ValueError('every run needs its data attached (use fibe.load_run for saved runs)')
    s = runs[0].settings
    if len({r.task for r in runs}) != 1:
        raise ValueError('runs have different task types')
    k_rule = k_rule or s['k_rule']
    gain_metric = gain_metric or s['gain_metric']
    min_gain = s['min_gain'] if min_gain is None else min_gain
    patience = s['patience'] if patience is None else patience
    max_features = s['max_features'] if max_features is None else max_features
    tol = s['tol'] if tol is None else tol

    lists = [fl for r in runs for fl in r.fold_lists]
    ranking = stability_rank(lists, s['normalisation'])
    ranked = ranking['feature'].tolist()
    kmax = len(ranked) if k_max is None else min(k_max, len(ranked))
    rows = []
    for kk in range(1, kmax + 1):
        e = _pooled_eval(runs, ranked[:kk])
        row = {'k': kk, 'features': ', '.join(map(str, ranked[:kk])), 'added': ranked[kk - 1]}
        row.update({key: v for key, v in e.items() if key.startswith(('mean_', 'se_', 'sd_between_runs_'))})
        rows.append(row)
    topk = pd.DataFrame(rows)

    path = None
    if k_rule == 'forward':
        selected, path, _ = forward_select(ranked, lambda f: _pooled_eval(runs, f), gain_metric, min_gain, patience,
                                           max_features)
        k_sel = len(selected)
    else:
        metric = 'mae' if runs[0].task == 'regression' else 'balanced_accuracy'
        k_sel = choose_k(topk, metric, k_rule, tol, k if k is not None else s.get('k'))
        selected = ranked[:k_sel]
    fixed = runs[0].fixed_features
    return PooledResult(features=fixed + selected, selected=selected, ranking=ranking, topk=topk, forward_path=path,
                        k=k_sel, k_rule=k_rule, n_runs=len(runs), n_lists=len(lists),
                        seeds=[r.settings['random_seed'] for r in runs], _runs=runs)
