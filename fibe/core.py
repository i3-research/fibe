"""fibe(): nested cross-validated forward inclusion / backward elimination with stability-rank voting."""
import datetime as _dt
import hashlib
import json
import os
import sys
import time
import warnings

import numpy as np
import pandas as pd

from . import metrics as M
from ._version import __version__
from .curation import apply_drop_rules
from .evaluation import RunContext, external_predictions
from .model import FibeModel, environment
from .models import CLASS_WEIGHT_MODELS, default_model_name, make_model
from .preprocessing import INFOLD_DEFAULTS, make_preprocessor, wrap_model
from .selection import outer_fold_lists
from .voting import K_RULES, choose_k, forward_select, stability_rank

DROP_RULE_KEYS = ('drop_features', 'max_missing', 'max_imbalance_ratio', 'min_minority_count')
DEFAULT_PREPROCESS = {'max_missing': 0.40, 'max_imbalance_ratio': 10,
                      'continuous_impute': 'median', 'scaling': 'standard'}

_REMOVED = {
    'voting_strictness': "v2 has one voting method (stability-rank ranking + k_rule). 'strict', 'loose', 'weighted', "
                         "'union', 'conditional', '2-stage-*' and 'best-fold' were removed; see CHANGES.md.",
    'voting_options': "pass k_rule, k, gain_metric, min_gain, patience and max_features directly to fibe().",
    'data_cleaning': "run fibe.curate() on the raw table first; fibe() applies the drop rules in `preprocess`.",
    'columns_names': "pass a DataFrame (or feature_names=...) instead.",
    'save_intermediate': "use output_dir=...; fold lists are always kept in result.fold_lists.",
    'scale': "scaling is part of `preprocess` (scaling='standard' by default).",
    'curve_cv': "the top-k table is always scored on the run's own outer folds.",
}
_RENAMED = {'inference_data_df': 'external_features', 'inference_score_df': 'external_target'}


# ---------------------------------------------------------------------------------------------------------------
# Result object
# ---------------------------------------------------------------------------------------------------------------
class FibeResult:
    """Result of one fibe() run.

    features          final feature list (fixed features first)
    selected          final list without the fixed features
    fold_lists        one ordered FI/BE list per outer fold
    search_trace      every candidate set FI/BE scored in every outer fold (DataFrame): what was tried, its inner-CV
                      score, what was chosen and why the search stopped
    folds             outer test fold of every subject (DataFrame subject, fold)
    ranking           stability-rank table of every feature that any fold selected
    topk              top-k table: each prefix of the ranking scored on this run's outer folds
    topk_predictions  out-of-fold predictions of every top-k set (long format: k, subject, fold, actual, predicted)
    forward_path      decisions of the forward rule (k_rule='forward'), else None
    k                 number of ranked features kept
    performance       mean / sd per metric of the final set on the outer folds (out-of-fold)
    fold_scores       per-fold metrics of the final set
    predictions       out-of-fold predictions (subject, fold, actual, predicted[, probability])
    external          external-cohort predictions and scores, if given
    preprocessing_log features dropped before selection, rows without a target, target coding
    run_info          versions, start / end time, run time, data fingerprint, sizes
    resampled_performance  final set scored on eval_repeats new partitions (one row per partition, with its seed)
    settings          every setting used (enough to rerun or re-score)
    """

    def __init__(self, **kw):
        self.__dict__.update(kw)

    def _need_data(self):
        if self._ctx is None:
            raise RuntimeError('this result has no data attached; use fibe.load_run(folder, X, y)')
        return self._ctx

    # -- re-scoring and reuse without rerunning FIBE -----------------------------------------------------------
    def evaluate(self, features, probability=False):
        """Score any feature list on this run's outer folds (fixed features are added). Use it to try a k chosen
        by hand: result.evaluate(result.ranking['feature'][:4]). Returns a dict: mean_/sd_/se_/folds_<metric>,
        'predictions' (out-of-fold) and 'fold_scores'."""
        return self._need_data().evaluate(list(features), probability)

    def evaluate_resampled(self, features=None, n_repeats=20, first_seed=1000):
        """Score a feature list (default: the final set) on n_repeats NEW partitions that played no part in the
        selection - the less optimistic estimate to report. Returns (per_partition, summary) DataFrames."""
        feats = self.selected if features is None else list(features)
        return self._need_data().evaluate_resampled(feats, n_repeats, first_seed)

    def compare(self, feature_sets, n_repeats=0, first_seed=1000):
        """Compare several feature lists on this run's folds (and on n_repeats new partitions if > 0).
        feature_sets: dict {name: list} or list of lists. Returns one row per set."""
        if not isinstance(feature_sets, dict):
            feature_sets = {f'set{i + 1}': fs for i, fs in enumerate(feature_sets)}
        main = ('balanced_accuracy', 'accuracy', 'sensitivity', 'specificity') if self.task == 'classification' \
            else ('mae', 'rmse', 'r')
        rows = []
        for name, fs in feature_sets.items():
            ev = self.evaluate(fs)
            row = {'set': name, 'n_features': ev['n_features'], 'features': ', '.join(map(str, ev['features']))}
            row.update({f'{m}': ev[f'mean_{m}'] for m in main if f'mean_{m}' in ev})
            if n_repeats:
                _, summ = self.evaluate_resampled(fs, n_repeats, first_seed)
                row.update({f'{m}_new_partitions': summ.loc[m, 'mean'] for m in main if m in summ.index})
                row.update({f'{m}_new_partitions_sd': summ.loc[m, 'sd'] for m in main if m in summ.index})
            rows.append(row)
        return pd.DataFrame(rows)

    def fit_model(self, features=None, probability=True, note=''):
        """Fit a model for prediction on ALL rows with a feature list (default: the final set; fixed features are
        added). Returns a FibeModel: .predict(new_df), .save(path), .describe(). Its card records the
        cross-validated performance of the same feature set on this run's folds."""
        ctx = self._need_data()
        feats = self.selected if features is None else list(features)
        perf = _performance(ctx.evaluate(feats))
        return FibeModel.fit(ctx, feats, probability=probability, performance=perf, note=note)

    def summary(self):
        p = self.performance or {}
        main = ('balanced_accuracy', 'accuracy', 'sensitivity', 'specificity') if self.task == 'classification' \
            else ('mae', 'rmse', 'r')
        perf = ', '.join(f"{m} {p[m]['mean']:.3f}" for m in main if m in p)
        lines = [f"FIBE {self.settings.get('fibe_version', __version__)} | {self.task} | model "
                 f"{self.settings['model_name']} | metric {self.settings['metric']} | seed "
                 f"{self.settings['random_seed']} | {self.settings['nFold']} folds",
                 f"Fold list lengths: {[len(f) for f in self.fold_lists]}; {len(self.ranking)} features ranked",
                 f"k rule '{self.settings['k_rule']}': k = {self.k}",
                 f"Final features ({len(self.features)}): {self.features}"]
        if perf:
            lines.append(f"Out-of-fold performance (same folds as selection, optimistic): {perf}")
        rs = getattr(self, 'resampled_performance', None)
        if rs is not None and len(rs):
            seeds = rs['seed'].tolist()
            seed_txt = f"seed {seeds[0]}" if len(seeds) == 1 else f"seeds {seeds[0]}-{seeds[-1]}"
            rp = ', '.join(f"{m} {rs[m].mean():.3f}" + (f" (sd {rs[m].std(ddof=1):.3f})" if len(rs) > 1 else '')
                           for m in main if m in rs)
            lines.append(f"Performance on {len(rs)} new partition(s) not used for selection ({seed_txt}): {rp}")
        if self.external is not None and self.external.get('scores'):
            s = self.external['scores']
            lines.append('External cohort: ' + ', '.join(f'{k} {v:.3f}' for k, v in s.items() if k != 'fibe_metric'))
        if self.run_info and self.run_info.get('runtime_seconds') is not None:
            lines.append(f"Run time {self.run_info['runtime_seconds'] / 60:.1f} min")
        return '\n'.join(lines)

    def __repr__(self):
        return f"FibeResult(\n{self.summary()}\n)"

    def as_v1_tuple(self):
        """(final_features, subjectList, actualScore, predictedScore, validationPerformance, ranking) in the order
        FIBE v1 returned, for old scripts. validationPerformance is the FIBE metric per outer fold."""
        p = self.predictions
        pred = p['predicted'].tolist()
        if 'probability' in p:
            pred = [pred, p['probability'].tolist()]
        return (self.features, p['subject'].tolist(), p['actual'].tolist(), pred,
                self.fold_scores['fibe_metric'].tolist(), self.ranking)

    def save(self, output_dir, save_model=True, save_data=False):
        """Write everything about the run to a folder (see README section 5 for the file list).
        save_model : also fit the final feature set on all rows and save model_final.joblib (+ card).
        save_data  : also write the analysed table (after the drop rules, before imputation) as data_used.csv.
        fibe.load_run(folder, X, y) reads the run back without rerunning FI/BE."""
        os.makedirs(output_dir, exist_ok=True)
        j = lambda name: os.path.join(output_dir, name)
        with open(j('summary.txt'), 'w', encoding='utf-8') as fh:
            fh.write(self.summary() + '\n')
        for name, obj in (('settings.json', self.settings), ('run_info.json', self.run_info),
                          ('preprocessing_log.json', self.preprocessing_log),
                          ('fold_lists.json', {'fold_lists': self.fold_lists, 'features': self.features,
                                               'selected': self.selected, 'k': self.k})):
            with open(j(name), 'w', encoding='utf-8') as fh:
                json.dump(_jsonable(obj), fh, indent=2)
        tables = {'ranking': self.ranking, 'topk': self.topk, 'forward_path': self.forward_path,
                  'performance': pd.DataFrame(self.performance).T if self.performance else None,
                  'fold_scores': self.fold_scores, 'predictions': self.predictions, 'folds': self.folds,
                  'topk_predictions': self.topk_predictions, 'search_trace': self.search_trace,
                  'external_predictions': self.external['predictions'] if self.external else None,
                  'resampled_performance': getattr(self, 'resampled_performance', None)}
        for name, t in tables.items():
            if t is not None:
                t.to_csv(j(f'{name}.csv'), index=(name == 'performance'))
        try:
            with pd.ExcelWriter(j('results.xlsx')) as xw:
                for name in ('ranking', 'topk', 'forward_path', 'performance', 'resampled_performance', 'fold_scores',
                             'predictions', 'external_predictions', 'search_trace'):
                    t = tables[name]
                    if t is not None and len(t) < 1_000_000:
                        t.to_excel(xw, sheet_name=name[:31], index=(name == 'performance'))
        except ImportError:
            pass
        if save_model and self._ctx is not None and self.selected is not None:
            self.fit_model(probability=self.task == 'classification').save(j('model_final.joblib'))
        if save_data and self._ctx is not None:
            d = self._ctx.X.copy()
            d.insert(0, 'subject', self._ctx.subjects)
            d['target'] = self._ctx.y.to_numpy()
            d.to_csv(j('data_used.csv'), index=False)
        return output_dir


def _jsonable(o):
    if isinstance(o, dict):
        return {str(k): _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    return o


# ---------------------------------------------------------------------------------------------------------------
# Input preparation (shared by fibe() and load_run())
# ---------------------------------------------------------------------------------------------------------------
def _as_frame(feature_df, feature_names=None):
    if isinstance(feature_df, pd.DataFrame):
        return feature_df.copy()
    arr = np.asarray(feature_df)
    if arr.ndim != 2:
        raise ValueError('feature_df must be two-dimensional')
    names = feature_names or [f'f{i}' for i in range(arr.shape[1])]
    if len(names) != arr.shape[1]:
        raise ValueError('feature_names has a different length than the number of feature columns')
    return pd.DataFrame(arr, columns=names)


def _as_series(score_df, index):
    if isinstance(score_df, pd.DataFrame):
        if score_df.shape[1] != 1:
            raise ValueError('score_df must have exactly one column (the target)')
        s = score_df.iloc[:, 0]
    elif isinstance(score_df, pd.Series):
        s = score_df
    else:
        s = pd.Series(np.asarray(score_df).ravel())
    if len(s) != len(index):
        raise ValueError('feature_df and score_df have different numbers of rows')
    return pd.Series(s.to_numpy(), index=index, name=s.name if s.name is not None else 'target')


def _identifier_like(col):
    rec = col.dropna()
    # every value a different whole number, packed into a range not much wider than the number of rows
    # (1001..1429 looks like an ID; voxel counts 812345..1590321 do not)
    return (len(rec) >= 20 and rec.nunique() == len(rec) and bool(np.allclose(rec, np.round(rec)))
            and rec.max() - rec.min() + 1 <= 2 * len(rec))


def _infer_task(y):
    vals = pd.unique(y.dropna())
    return 'classification' if len(vals) <= 2 else 'regression'


def prepare(feature_df, score_df, settings, external_features=None, log=lambda *a: None):
    """Apply the data steps of fibe() and build the RunContext. Returns (ctx, candidates, fixed_df, prep_log,
    external_frame). `settings` must be complete (as fibe() builds it)."""
    s = settings
    X = _as_frame(feature_df, s.get('feature_names'))
    y = _as_series(score_df, X.index)
    prep_log = {'rows_without_target': [], 'target_coding': None}
    target_map = None

    # rows without a target are not used (never imputed)
    no_target = y.isna()
    if no_target.any():
        prep_log['rows_without_target'] = [str(i) for i in X.index[no_target]]
        log(1, f"{int(no_target.sum())} rows without a target value were left out")
        X, y = X.loc[~no_target], y.loc[~no_target]

    fixed = list(s['fixed_features'] or [])
    unknown = [f for f in fixed if f not in X.columns]
    if unknown:
        raise ValueError(f'fixed features not in feature_df: {unknown}')

    # target-free drop rules on the full table, once, before any split
    pp = s['preprocess']
    if pp is not None:
        rules = {k: pp.get(k) for k in DROP_RULE_KEYS}
        if any(v is not None for v in rules.values()):
            X, drop_log = apply_drop_rules(X, keep=fixed, **rules)
            prep_log.update(drop_log)
            dropped = drop_log['dropped_listed'] + list(drop_log['dropped_missing']) + \
                list(drop_log['dropped_imbalance'])
            log(1, f"Dropped before selection ({len(dropped)}): listed {drop_log['dropped_listed']}, "
                   f"missing > {rules['max_missing']}: {list(drop_log['dropped_missing'])}, "
                   f"rare binary: {list(drop_log['dropped_imbalance'])}")
            if drop_log['not_found']:
                log(1, f"drop_features not found: {drop_log['not_found']}")

    non_numeric = [c for c in X.columns if not (pd.api.types.is_numeric_dtype(X[c]) or pd.api.types.is_bool_dtype(X[c]))]
    if non_numeric:
        raise ValueError(f'non-numeric feature columns {non_numeric}: code them first, e.g. with fibe.curate()')
    X = X.astype(float)
    inf_cols = [c for c in X.columns if np.isinf(X[c]).any()]
    if inf_cols:
        prep_log['infinite_values_set_missing'] = {c: int(np.isinf(X[c]).sum()) for c in inf_cols}
        log(1, f"Infinite values set to missing in {inf_cols}")
        X = X.replace([np.inf, -np.inf], np.nan)
    id_like = [c for c in X.columns if c not in fixed and _identifier_like(X[c])]
    if id_like:
        prep_log['possible_identifiers'] = id_like
        warnings.warn(f'columns that look like ID numbers (every value a different whole number in a narrow range) are used as features: '
                      f'{id_like}. Add them to drop_features if they are IDs.', stacklevel=3)
    if pp is None and X.isna().any().any():
        raise ValueError('feature_df has missing values; use preprocess (in-fold imputation, the default) or impute '
                         'beforehand')

    task = s['task_type']
    if task == 'classification':
        labels = sorted(pd.unique(y))
        if len(labels) < 2:
            raise ValueError('the target has a single class')
        if len(labels) == 2 and set(labels) != {0, 1}:
            mapping = {labels[0]: 0, labels[1]: 1}
            prep_log['target_coding'] = {str(k): v for k, v in mapping.items()}
            target_map = mapping
            log(1, f"Target coded {mapping} (1 = positive class)")
            y = y.map(mapping)
        y = y.astype(int)
    else:
        y = y.astype(float)

    subjects = list(X.index)
    X = X.reset_index(drop=True)
    y = y.reset_index(drop=True)

    model = make_model(task, s['model_name'], s['class_weight'])
    if pp is not None:
        infold = {k: v for k, v in pp.items() if k in INFOLD_DEFAULTS}
        model = wrap_model(model, make_preprocessor(infold, X))

    ctx = RunContext(X, y, subjects, fixed, task, model, s['metric'], s['nFold'], s['random_seed'], s['stratify'],
                     s['balance'])
    ctx.target_map = target_map
    ctx.model_name = s['model_name']
    ctx.fingerprint = data_fingerprint(X, y)
    candidates = X.drop(columns=fixed)
    fixed_df = X[fixed] if fixed else None
    ext = None
    if external_features is not None:
        ext = _as_frame(external_features, s.get('feature_names'))
    return ctx, candidates, fixed_df, prep_log, ext


def _settings(task_type, model_name, metric, fixed_features, nFold, maxIter, tolerance, maxFeatures, random_seed,
              stratify, class_weight, balance, preprocess, k_rule, k, gain_metric, min_gain, patience, max_features,
              tol, normalisation, probability, feature_names, y):
    task = task_type or _infer_task(y)
    if task not in ('classification', 'regression'):
        raise ValueError("task_type must be 'classification' or 'regression'")
    model_name = model_name or default_model_name(task)
    metric = M.normalise_metric(metric, task)
    if class_weight == 'auto':
        class_weight = 'balanced' if (task == 'classification' and model_name in CLASS_WEIGHT_MODELS
                                      and not balance) else None
    if task == 'regression':
        if class_weight is not None:
            raise ValueError('class_weight is for classification only')
        if balance:
            raise ValueError('balance=True (upsampling) is for classification only')
        if probability:
            raise ValueError('probability=True is for classification only')
        stratify = False
    if isinstance(preprocess, str):
        if preprocess != 'default':
            raise ValueError("preprocess must be 'default', None or a dict")
        preprocess = dict(DEFAULT_PREPROCESS)
    elif isinstance(preprocess, dict):
        unknown = set(preprocess) - set(DROP_RULE_KEYS) - set(INFOLD_DEFAULTS)
        if unknown:
            raise ValueError(f'unknown preprocess keys {sorted(unknown)}; allowed: '
                             f'{list(DROP_RULE_KEYS) + list(INFOLD_DEFAULTS)}')
        preprocess = {**DEFAULT_PREPROCESS, **preprocess}
    elif preprocess is not None:
        raise ValueError("preprocess must be 'default', None or a dict")
    if k_rule not in K_RULES:
        raise ValueError(f'k_rule must be one of {K_RULES}')
    if k_rule == 'fixed' and (k is None or int(k) < 1):
        raise ValueError("k_rule='fixed' needs k=<positive integer>")
    if k_rule == 'within' and task == 'regression':
        raise ValueError("k_rule='within' is for classification; use 'forward', '1se' or 'argmax'")
    if gain_metric is None:
        gain_metric = 'mean' if task == 'classification' else 'mae'
    if maxIter < 1:
        raise ValueError('maxIter must be at least 1')
    if not 0 <= tolerance < 1:
        raise ValueError('tolerance must be in [0, 1)')
    return dict(fibe_version=__version__, task_type=task, model_name=model_name, metric=metric,
                fixed_features=list(fixed_features or []), nFold=nFold, maxIter=maxIter, tolerance=tolerance,
                maxFeatures=maxFeatures, random_seed=random_seed, stratify=bool(stratify), class_weight=class_weight,
                balance=bool(balance), preprocess=preprocess, k_rule=k_rule, k=k, gain_metric=gain_metric,
                min_gain=min_gain, patience=patience, max_features=max_features, tol=tol,
                normalisation=normalisation, probability=bool(probability), feature_names=feature_names)


def data_fingerprint(X, y):
    """SHA-256 of the analysed table (column names, values, target, row order). Same table -> same fingerprint."""
    h = hashlib.sha256()
    h.update(json.dumps([str(c) for c in X.columns]).encode())
    h.update(pd.util.hash_pandas_object(X, index=False).values.tobytes())
    h.update(pd.util.hash_pandas_object(pd.Series(np.asarray(y)), index=False).values.tobytes())
    return h.hexdigest()


SEARCH_KEYS = ('task_type', 'model_name', 'metric', 'fixed_features', 'nFold', 'maxIter', 'tolerance', 'maxFeatures',
               'random_seed', 'stratify', 'class_weight', 'balance', 'preprocess')


class _Checkpoint:
    """One JSON file per finished outer fold in <output_dir>/checkpoints. A file is only reused when the data
    fingerprint and every setting that affects the FI/BE search are identical."""

    def __init__(self, folder, fingerprint, settings, log):
        self.folder = folder
        self.key = hashlib.sha256((fingerprint + json.dumps(_jsonable({k: settings[k] for k in SEARCH_KEYS}),
                                                             sort_keys=True)).encode()).hexdigest()
        self.log = log
        self.resumed = []
        os.makedirs(folder, exist_ok=True)

    def _path(self, fold):
        return os.path.join(self.folder, f'fold_{fold}.json')

    def load(self, fold):
        p = self._path(fold)
        if not os.path.exists(p):
            return None
        with open(p, encoding='utf-8') as fh:
            d = json.load(fh)
        if d.get('key') != self.key:
            self.log(1, f"Checkpoint {p} is from other data or settings: fold {fold} is searched again")
            return None
        self.resumed.append(fold)
        return d['fold_list'], d['trace']

    def save(self, fold, fold_list, trace):
        tmp = self._path(fold) + '.tmp'
        with open(tmp, 'w', encoding='utf-8') as fh:
            json.dump(_jsonable({'key': self.key, 'fold': fold, 'fold_list': fold_list, 'trace': trace,
                                 'saved': _dt.datetime.now().isoformat(timespec='seconds')}), fh)
        os.replace(tmp, self._path(fold))


def _trace_frame(traces):
    rows = [{'outer_fold': k, **r} for k, tr in enumerate(traces, start=1) for r in tr]
    return pd.DataFrame(rows)


def _topk_predictions(ctx, ranked):
    frames = []
    for k in range(1, len(ranked) + 1):
        p = ctx.evaluate(ranked[:k])['predictions']
        frames.append(p.assign(k=k)[['k'] + list(p.columns)])
    return pd.concat(frames, ignore_index=True) if frames else None


def _folds_frame(ctx):
    rows = [(ctx.subjects[i], f) for f, (_, te) in enumerate(ctx.splits(), start=1) for i in te]
    return pd.DataFrame(rows, columns=['subject', 'outer_fold'])


def _performance(ev):
    return {c[len('mean_'):]: {'mean': ev[c], 'sd': ev['sd_' + c[len('mean_'):]]}
            for c in ev if c.startswith('mean_')}


def _vote(ctx, fold_lists, s, log):
    """Stability-rank ranking, top-k table and the k rule. Returns (ranking, topk, k, selected, path)."""
    ranking = stability_rank(fold_lists, s['normalisation'])
    ranked = ranking['feature'].tolist()
    topk = ctx.topk_table(ranked)
    path = None
    if not ranked:
        return ranking, topk, 0, [], None
    if s['k_rule'] == 'forward':
        selected, path, _ = forward_select(ranked, ctx.evaluate, s['gain_metric'], s['min_gain'], s['patience'],
                                           s['max_features'])
        k = len(selected)
    else:
        curve_metric = 'mae' if s['task_type'] == 'regression' else 'balanced_accuracy'
        k = choose_k(topk, curve_metric, s['k_rule'], s['tol'], s['k'])
        selected = ranked[:k]
    log(1, f"k rule '{s['k_rule']}': kept {k} of {len(ranked)} ranked features -> {selected}")
    return ranking, topk, k, selected, path


# ---------------------------------------------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------------------------------------------
def fibe(feature_df, score_df, *, task_type=None, model_name=None, metric=None, fixed_features=None,
         nFold=5, maxIter=3, tolerance=0.05, maxFeatures=3, random_seed=99, stratify=True,
         class_weight='auto', balance=False, preprocess='default',
         k_rule='forward', k=None, gain_metric=None, min_gain=0.0, patience=3, max_features=None, tol=0.02,
         normalisation='length', probability=False, external_features=None, external_target=None,
         feature_names=None, output_dir=None, resume=True, save_model=True, save_data=False, verbose=1,
         eval_repeats=1, eval_seed=None, log_console=True, **removed):
    """Select a stable, small feature set by nested cross-validated FI/BE and stability-rank voting.

    Data
      feature_df        DataFrame of numeric features (rows = subjects). Missing values allowed (imputed in-fold).
      score_df          target: Series, one-column DataFrame, array or list. Rows with a missing target are left out.
      fixed_features    feature names always in the model; FI/BE never adds or removes them.
      preprocess        'default' = {'max_missing': 0.40, 'max_imbalance_ratio': 10, 'continuous_impute': 'median',
                        'scaling': 'standard'}; a dict overrides single keys (also 'drop_features',
                        'min_minority_count', 'add_indicator', 'binary_columns'; set a rule to None to switch it off);
                        None = no preprocessing (data must be complete and already scaled if the model needs it).
    Task and model
      task_type         'classification' | 'regression'; None = classification if the target has 2 values.
      model_name        classification: linearSVC (default), gaussianSVC, RandomForest, AdaBoostDT, AdaBoostSVC,
                        consensus; regression: linearSVR (default), gaussianSVR, RegressionForest, AdaBoostDT,
                        AdaBoostSVR, consensus.
      metric            FI/BE metric. classification: balanced_accuracy (default), accuracy, f1, binaryROC;
                        regression: MAE (default), MAPE.
      class_weight      'auto' = 'balanced' for SVC / random forest / consensus classification (unless
                        balance=True); None or a dict to override.
      balance           upsample the minority class in every TRAINING split (alternative to class_weight).
      stratify          stratified folds for classification (default True).
    FI/BE search (as FIBE v1)
      nFold, maxIter, tolerance, maxFeatures, random_seed (sets every partition; use several seeds and pool_runs).
    Voting
      k_rule            'forward' (default), 'within', '1se', 'argmax', 'fixed' (with k=).
      gain_metric       forward rule: 'mean' (of accuracy and balanced accuracy; default), 'balanced_accuracy',
                        'accuracy', 'both'; regression 'mae' (default), 'mape', 'r'.
      min_gain, patience, max_features   forward rule settings (0.0, 3, None).
      tol               for k_rule='within' (0.02).
    Output
      probability       add predicted probabilities of class 1 to the predictions.
      external_features, external_target   optional external cohort, predicted by a model fitted on all rows.
      output_dir        save the run there (see FibeResult.save). Each finished outer fold is checkpointed in
                        <output_dir>/checkpoints, so an interrupted run started again with the same data and
                        settings continues where it stopped (resume=True).
      save_model        with output_dir: also save the final model fitted on all rows (model_final.joblib).
      save_data         with output_dir: also save the analysed table as data_used.csv (off: patient data).
      verbose           0 silent, 1 progress (default), 2 every FI/BE step.
      log_console       with output_dir: also copy everything printed during the run to fibe_console.log (default True).
    Reported performance
      eval_repeats      score the final set on this many NEW partitions that played no part in the selection
                        (default 1; 0 = off). Saved as resampled_performance.csv with the seed of each partition,
                        and shown in summary.txt next to the (optimistic) selection-fold performance.
      eval_seed         seed of the first new partition (default random_seed + 2000; then +1, +2, ...).
                        All rows were still used for selection, so this is not a nested estimate.

    Returns a FibeResult (see its docstring); result.features is the final feature list.
    """
    for key in list(removed):
        if key in _RENAMED:
            warnings.warn(f"'{key}' is now '{_RENAMED[key]}'", FutureWarning, stacklevel=2)
            if key == 'inference_data_df':
                external_features = removed.pop(key)
            else:
                external_target = removed.pop(key)
    for key in removed:
        raise TypeError(f"fibe() got an argument removed in FIBE 2: '{key}'. " + _REMOVED.get(key, ''))

    console = None
    if output_dir and log_console:
        os.makedirs(output_dir, exist_ok=True)
        console = open(os.path.join(output_dir, 'fibe_console.log'), 'a', encoding='utf-8')
        console.write(f"\n===== fibe() started {_dt.datetime.now().isoformat(timespec='seconds')} =====\n")
        old_stdout, sys.stdout = sys.stdout, _Tee(sys.stdout, console)
    try:
        return _fibe_run(feature_df, score_df, task_type, model_name, metric, fixed_features, nFold, maxIter,
                         tolerance, maxFeatures, random_seed, stratify, class_weight, balance, preprocess, k_rule, k,
                         gain_metric, min_gain, patience, max_features, tol, normalisation, probability,
                         external_features, external_target, feature_names, output_dir, resume, save_model,
                         save_data, verbose, eval_repeats, eval_seed)
    finally:
        if console is not None:
            sys.stdout = old_stdout
            console.close()


class _Tee:
    def __init__(self, stream, fh):
        self.stream, self.fh = stream, fh

    def write(self, txt):
        self.stream.write(txt)
        self.fh.write(txt)

    def flush(self):
        self.stream.flush()
        self.fh.flush()


def _fibe_run(feature_df, score_df, task_type, model_name, metric, fixed_features, nFold, maxIter, tolerance,
              maxFeatures, random_seed, stratify, class_weight, balance, preprocess, k_rule, k, gain_metric, min_gain,
              patience, max_features, tol, normalisation, probability, external_features, external_target,
              feature_names, output_dir, resume, save_model, save_data, verbose, eval_repeats, eval_seed):
    t0 = time.time()
    log = (lambda level, msg: print(msg, flush=True) if verbose >= level else None)
    y_probe = _as_series(score_df, _as_frame(feature_df, feature_names).index)
    s = _settings(task_type, model_name, metric, fixed_features, nFold, maxIter, tolerance, maxFeatures, random_seed,
                  stratify, class_weight, balance, preprocess, k_rule, k, gain_metric, min_gain, patience,
                  max_features, tol, normalisation, probability, feature_names, y_probe)
    ctx, candidates, fixed_df, prep_log, ext = prepare(feature_df, score_df, s, external_features, log)
    if s['maxFeatures'] > candidates.shape[1]:
        raise ValueError('maxFeatures cannot be larger than the number of candidate features')
    log(1, f"FIBE {__version__}: {s['task_type']}, {len(ctx.y)} subjects, {candidates.shape[1]} candidate features"
           f"{f' + {len(ctx.fixed)} fixed' if ctx.fixed else ''}, model {s['model_name']}, metric {s['metric']}, "
           f"seed {s['random_seed']}")

    started = _dt.datetime.now()
    checkpoint = _Checkpoint(os.path.join(output_dir, 'checkpoints'), ctx.fingerprint, s, log) \
        if (output_dir and resume) else None
    fold_lists, traces, _ = outer_fold_lists(candidates, ctx.y, fixed_df, nFold=s['nFold'],
                                             random_seed=s['random_seed'], stratify=s['stratify'], model=ctx.model,
                                             metric=s['metric'], task=s['task_type'], tolerance=s['tolerance'],
                                             maxFeatures=s['maxFeatures'], maxIter=s['maxIter'],
                                             balance=s['balance'], log=log, checkpoint=checkpoint)
    ranking, topk, k_sel, selected, path = _vote(ctx, fold_lists, s, log)
    final = ctx.evaluate(selected, probability=s['probability'])

    # Reported performance on new partitions (not used for selection); seeds are kept
    s['eval_repeats'] = int(eval_repeats or 0)
    s['eval_seed'] = (s['random_seed'] + 2000 if eval_seed is None else int(eval_seed)) if s['eval_repeats'] else None
    resampled = None
    if s['eval_repeats']:
        per, summ = ctx.evaluate_resampled(selected, s['eval_repeats'], s['eval_seed'])
        resampled = per

    external = None
    if ext is not None:
        y_ext = None
        if external_target is not None:
            y_ext = _as_series(external_target, ext.index)
            if ctx.target_map:
                y_ext = y_ext.map(ctx.target_map)
        preds, scores = external_predictions(ctx, selected, ext, y_ext, s['probability'])
        external = {'predictions': preds, 'scores': scores}

    finished = _dt.datetime.now()
    run_info = {'started': started.isoformat(timespec='seconds'), 'finished': finished.isoformat(timespec='seconds'),
                'runtime_seconds': round(time.time() - t0, 1), 'environment': environment(),
                'data_fingerprint': ctx.fingerprint, 'n_subjects': int(len(ctx.y)),
                'n_candidate_features': int(candidates.shape[1]), 'n_fixed_features': len(ctx.fixed),
                'candidate_features': list(map(str, candidates.columns)),
                'class_counts': ({str(k): int(v) for k, v in ctx.y.value_counts().items()}
                                 if s['task_type'] == 'classification' else None),
                'resumed_folds': checkpoint.resumed if checkpoint is not None else []}
    result = FibeResult(features=final['features'], selected=selected, fixed_features=ctx.fixed,
                        fold_lists=fold_lists, search_trace=_trace_frame(traces), folds=_folds_frame(ctx),
                        ranking=ranking, topk=topk, topk_predictions=_topk_predictions(ctx, ranking['feature'].tolist()),
                        forward_path=path, k=k_sel, performance=_performance(final),
                        fold_scores=final['fold_scores'], predictions=final['predictions'], external=external,
                        preprocessing_log=prep_log, run_info=run_info, settings=s, task=s['task_type'], _ctx=ctx,
                        resampled_performance=resampled)
    log(1, result.summary())
    if output_dir:
        result.save(output_dir, save_model=save_model, save_data=save_data)
        log(1, f"Saved to {output_dir}")
    return result


def _read_csv(folder, name):
    p = os.path.join(folder, f'{name}.csv')
    return pd.read_csv(p) if os.path.exists(p) else None


def load_run(folder, feature_df=None, score_df=None):
    """Read a run saved with result.save(folder) / fibe(output_dir=folder) - no FI/BE rerun.

    Without data: every saved table is available (ranking, topk, predictions, search_trace, ...).
    With the data the run was made with (feature_df, score_df): the run can also be re-scored (evaluate,
    evaluate_resampled, compare), refitted (fit_model) and pooled (pool_runs). A different table is reported
    (fingerprint check)."""
    def js(name, default=None):
        p = os.path.join(folder, name)
        if not os.path.exists(p):
            return default
        with open(p, encoding='utf-8') as fh:
            return json.load(fh)
    s = js('settings.json')
    saved = js('fold_lists.json')
    run_info = js('run_info.json', {})
    ctx = None
    if feature_df is not None:
        if score_df is None:
            raise ValueError('give score_df together with feature_df')
        ctx, *_ = prepare(feature_df, score_df, s)
        fp = run_info.get('data_fingerprint')
        if fp and fp != ctx.fingerprint:
            warnings.warn(f'{folder}: this is not the table the run was made with (fingerprint differs); '
                          f're-scores will not match the saved results')
    fixed = s.get('fixed_features') or []
    perf = _read_csv(folder, 'performance')
    ranking = _read_csv(folder, 'ranking')
    if ranking is None:
        ranking = stability_rank(saved['fold_lists'], s['normalisation'])
    return FibeResult(features=saved['features'],
                      selected=saved.get('selected', [f for f in saved['features'] if f not in fixed]),
                      fixed_features=fixed, fold_lists=saved['fold_lists'],
                      search_trace=_read_csv(folder, 'search_trace'), folds=_read_csv(folder, 'folds'),
                      ranking=ranking, topk=_read_csv(folder, 'topk'),
                      topk_predictions=_read_csv(folder, 'topk_predictions'),
                      forward_path=_read_csv(folder, 'forward_path'), k=saved.get('k'),
                      performance=(perf.set_index(perf.columns[0]).T.to_dict() if perf is not None else None),
                      fold_scores=_read_csv(folder, 'fold_scores'), predictions=_read_csv(folder, 'predictions'),
                      external=None, preprocessing_log=js('preprocessing_log.json'), run_info=run_info,
                      settings=s, task=s['task_type'], _ctx=ctx,
                      resampled_performance=_read_csv(folder, 'resampled_performance'))
