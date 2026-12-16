# Forward Inclusion Backward Elimination
# Copyright (c) Mohammad Arafat Hussain, Boston Children's Hospital/Harvard Medical School, 2023

# Permission is hereby granted, free of charge, to any person obtaining a copy of
# this software and associated documentation files (the "Software"), to deal in
# the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies
# of the Software, and to permit persons to whom the Software is furnished to do
# so, subject to the following conditions:

# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.

# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR
# PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE
# FOR ANY CLAIM, DAMAGES, OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR
# OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER
# DEALINGS IN THE SOFTWARE.
# 
#
# Last Updated: 11/04/2025 at 1200H EST, By Mohammmad Arafat Hussain.
# Version 1.1.0 (12/2026): bug fixes, run log, stratified folds, training-only balancing, scaling, balanced_accuracy. See CHANGELOG.md.


import pandas as pd
import numpy as np
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.metrics import (mean_absolute_error, mean_squared_error, accuracy_score, confusion_matrix,
                             balanced_accuracy_score, roc_auc_score)
import copy
from collections import Counter
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.svm import SVR, SVC
from sklearn.ensemble import AdaBoostRegressor, AdaBoostClassifier
from sklearn.utils import resample
from sklearn.pipeline import Pipeline
from sklearn.calibration import CalibratedClassifierCV
import os
import sys
import json
import inspect
import platform
import warnings
import hashlib
from sklearn.base import clone
from data_curation import data_curation, log_files_generator          # FIBE 1.0 curation, used only with legacy_mode=True
from fibe_curation import curate, parse_numeric, _normalise_missing, TRUE_VALUES, DEFAULT_MISSING_VALUES
from fibe_preprocessing import make_preprocessor, wrap_model, INFOLD_DEFAULTS
from fibe_model import FibeModel, CurationSpec, load_model, training_ranges
from datetime import datetime
import math
import sklearn

sk_version = int(sklearn.__version__.split('.')[0])
_sk_minor = tuple(int(x) for x in sklearn.__version__.split('.')[:2])

__version__ = '1.1.0'

# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------
CLASSIFICATION_METRICS = ['Accuracy', 'balanced_accuracy', 'F1-score', 'binaryROC']
REGRESSION_METRICS = ['MAE', 'MAPE', 'RMSE']
LOWER_IS_BETTER = {'MAE', 'MAPE', 'RMSE', 'binaryROC'}
_METRIC_ALIASES = {'balanced accuracy': 'balanced_accuracy', 'balancedaccuracy': 'balanced_accuracy',
                   'balanced_accuracy': 'balanced_accuracy', 'ba': 'balanced_accuracy',
                   'accuracy': 'Accuracy', 'f1': 'F1-score', 'f1-score': 'F1-score', 'f1score': 'F1-score',
                   'binaryroc': 'binaryROC', 'mae': 'MAE', 'mape': 'MAPE', 'rmse': 'RMSE'}

# Class labels of the full target, set by fibe(); lets binary metrics work on folds holding one class.
_BINARY_LABELS = None


def _normalise_metric(metric):
    if metric is None:
        return None
    key = str(metric).strip().lower()
    if key not in _METRIC_ALIASES:
        raise ValueError(f"Unknown metric '{metric}'. Classification: {CLASSIFICATION_METRICS}; regression: {REGRESSION_METRICS}.")
    return _METRIC_ALIASES[key]


def _lower_is_better(metric, task_type, legacy_mode=False):
    # FIBE <= 1.0 decided the direction by task type only, so binaryROC (lower is better) was maximised.
    if legacy_mode:
        return task_type == 'regression'
    return metric in LOWER_IS_BETTER


# ---------------------------------------------------------------------------
# Cross-validation helpers
# ---------------------------------------------------------------------------
def _make_kfold(nFold, shuffle_flag, random_seed, task_type, legacy_mode=False):
    '''Stratified folds for classification (unless legacy_mode); plain KFold otherwise.'''
    if task_type == 'classification' and not legacy_mode:
        return StratifiedKFold(n_splits=nFold, shuffle=shuffle_flag, random_state=random_seed)
    return KFold(n_splits=nFold, shuffle=shuffle_flag, random_state=random_seed)


def _split(kf, X, y):
    return kf.split(X, np.asarray(y).ravel())


def _prepare_fold(df_feature, df_score, df_val_feature, df_val_score, spec_train, spec_val, balance, legacy_mode=False):
    '''Adds fixed (specialist) features and balances the TRAINING part only.
    legacy_mode=True reproduces FIBE <= 1.0, which also balanced the validation part.'''
    if spec_train is not None:
        df_feature = pd.concat([spec_train, df_feature], axis=1)
        df_val_feature = pd.concat([spec_val, df_val_feature], axis=1)
    if balance:
        df_feature, df_score = balanceData(df_feature, df_score)
        if legacy_mode:
            df_val_feature, df_val_score = balanceData(df_val_feature, df_val_score)
    return df_feature, df_score, df_val_feature, df_val_score


def _prob_svc(**kwargs):
    '''SVC with probability outputs. SVC(probability=True) is deprecated from scikit-learn 1.9.'''
    if _sk_minor >= (1, 9):
        return CalibratedClassifierCV(SVC(**kwargs), ensemble=False)
    return SVC(probability=True, **kwargs)


def _adaboost_svc():
    params = inspect.signature(AdaBoostClassifier.__init__).parameters
    kw = {'n_estimators': 50, 'learning_rate': 1.0, 'random_state': 42}
    kw['estimator' if 'estimator' in params else 'base_estimator'] = SVC()
    if 'algorithm' in params and _sk_minor < (1, 6):
        kw['algorithm'] = 'SAMME'
    return AdaBoostClassifier(**kw)


def apply_curation(df, result):
    """Codes another cohort (e.g. the additional inference cohort) exactly as `result` (a CurationResult from the
    discovery cohort) coded it: same columns, same label codes, same number reading. Nothing is learned from `df`."""
    missing_tokens = {str(v).strip().lower() for v in (result.settings.get('missing_values') or ())}
    st = result.settings
    out = {}
    columns = result.columns if hasattr(result, 'columns') and not hasattr(result, 'data') else result.data.columns
    for col in columns:
        if col not in df.columns:
            raise ValueError(f"additional inference cohort has no column '{col}' (needed after data curation)")
        raw = _normalise_missing(df[col].copy(), missing_tokens)
        m = result.mappings.get(col)
        if m is not None and set(m) == {'yes/true', 'no/false'}:
            low = raw.map(lambda v: v if pd.isna(v) else str(v).strip().lower())
            out[col] = low.map(lambda v: np.nan if pd.isna(v) else (1.0 if v in TRUE_VALUES else 0.0 if v in ('false', 'no', 'n') else np.nan))
        elif m is not None:
            text = raw.map(lambda v: v if pd.isna(v) else str(v).strip())
            if 'Other' in m:   # discovery pooled rare levels into 'Other'
                text = text.map(lambda v: v if pd.isna(v) or v in m else 'Other')
            out[col] = text.map(lambda v: m.get(v, np.nan) if not pd.isna(v) else np.nan).astype(float)
        else:
            num, _, _ = parse_numeric(raw, st.get('numeric_share', 0.9), st.get('decimal', 'auto'), st.get('censored', 'limit'))
            if num is None:
                raise ValueError(f"additional inference cohort: column '{col}' could not be read as numbers")
            codes = st.get('numeric_missing_codes')
            out[col] = num.where(~num.isin(codes)) if codes else num
    return pd.DataFrame(out, index=df.index)


def _ordered_unique(items):
    '''Order-preserving unique (list(set()) order changes between Python sessions).'''
    return list(dict.fromkeys(items))


# ---------------------------------------------------------------------------
# Run log
# ---------------------------------------------------------------------------
class _Tee:
    def __init__(self, stream, fh):
        self.stream, self.fh = stream, fh

    def write(self, s):
        self.stream.write(s)
        self.fh.write(s)

    def flush(self):
        self.stream.flush()
        self.fh.flush()


def _jsonable(x):
    if isinstance(x, pd.DataFrame):
        return x.to_dict(orient='records')
    if isinstance(x, (pd.Series, np.ndarray)):
        return np.asarray(x).tolist()
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.floating,)):
        return float(x)
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if isinstance(x, (str, int, float, bool)) or x is None:
        return x
    return repr(x)


def _summary_metrics(task_type, actual, predicted, probs=None):
    '''Pooled out-of-fold metrics, reported in the run log whatever metric drove selection.'''
    y = np.asarray(actual)
    p = np.asarray(predicted)
    out = {}
    if task_type == 'regression':
        out['MAE'] = float(mean_absolute_error(y, p))
        out['RMSE'] = float(np.sqrt(mean_squared_error(y, p)))
        out['MAPE'] = float(loss_estimation('MAPE', y, p))
        return out
    out['Accuracy'] = float(accuracy_score(y, p))
    out['balanced_accuracy'] = float(balanced_accuracy_score(y, p))
    labels = sorted(np.unique(np.concatenate([y, p])))
    if len(labels) <= 2:
        neg, pos = (_BINARY_LABELS if _BINARY_LABELS is not None else (labels + labels)[:2])
        tp = int(np.sum((y == pos) & (p == pos)))
        fn = int(np.sum((y == pos) & (p != pos)))
        tn = int(np.sum((y == neg) & (p == neg)))
        fp = int(np.sum((y == neg) & (p != neg)))
        out.update({'TP': tp, 'FN': fn, 'TN': tn, 'FP': fp,
                    'sensitivity': tp / (tp + fn) if tp + fn else float('nan'),
                    'specificity': tn / (tn + fp) if tn + fp else float('nan'),
                    'PPV': tp / (tp + fp) if tp + fp else float('nan'),
                    'NPV': tn / (tn + fn) if tn + fn else float('nan'),
                    'F1-score': float(loss_estimation('F1-score', y, p))})
        if probs is not None and len(np.unique(y)) == 2:
            out['AUROC'] = float(roc_auc_score((y == pos).astype(int), np.asarray(probs)))
    return out


def _write_run_log(log_dir, record):
    os.makedirs(log_dir, exist_ok=True)
    for key, name in (('_predictions', 'predictions.csv'), ('_fold_scores', 'fold_scores.csv')):
        t = record.pop(key, None)
        if isinstance(t, pd.DataFrame):
            t.to_csv(os.path.join(log_dir, name), index=False)
    record['files'] = sorted(os.listdir(log_dir)) + ['fibe_run_log.txt', 'fibe_run_log.json']
    with open(os.path.join(log_dir, 'fibe_run_log.json'), 'w') as f:
        json.dump(_jsonable(record), f, indent=2)
    lines = []
    lines.append('FIBE run log')
    lines.append('=' * 70)
    for k in ['started', 'finished', 'runtime_seconds', 'fibe_version']:
        lines.append(f'{k:<22}: {record.get(k)}')
    lines.append('\nEnvironment')
    for k, v in record['environment'].items():
        lines.append(f'  {k:<20}: {v}')
    lines.append('\nData')
    for k, v in record['data'].items():
        lines.append(f'  {k:<20}: {v}')
    if record.get('curation'):
        lines.append('\nData curation (FIBE 2 curate)')
        lines += ['  ' + l for l in record['curation']['summary'].split('\n')]
        if record['curation'].get('files'):
            lines.append(f"  files: {record['curation']['files']}")
    lines.append('\nParameters (defaults filled in)')
    for k, v in record['parameters'].items():
        lines.append(f'  {k:<20}: {v}')
    lines.append(f"\nFiles in this folder: {', '.join(sorted(set(record.get('files', []))))}")
    lines.append('\nPer-fold selected feature lists')
    for stage, lists in record['fold_feature_lists'].items():
        lines.append(f'  {stage}:')
        for i, fl in enumerate(lists):
            lines.append(f'    fold {i+1} ({len(fl)}): {fl}')
    if record.get('vote_counts'):
        lines.append('\nSelection counts across folds')
        for feat, c in record['vote_counts'].items():
            lines.append(f'  {feat}: {c}')
    if record.get('feature_weights') is not None:
        lines.append('\nFeature weights')
        lines.append(str(record['feature_weights']))
    if record.get('voting_notes'):
        lines.append('\nVoting notes')
        for n in record['voting_notes']:
            lines.append(f'  - {n}')
    lines.append(f"\nFinal features ({len(record['final_features'])}): {record['final_features']}")
    p = record['parameters']
    lines.append(f"\nCross-validated performance of the final features per fold ({p.get('metric')}), folds from eval_seed={p.get('eval_seed')} (selection random_seed={p.get('random_seed')}): {record['validation_performance']}")
    lines.append('Pooled out-of-fold metrics:')
    for k, v in record['summary_metrics'].items():
        lines.append(f'  {k:<18}: {v}')
    if record.get('saved_model'):
        lines.append(f"\nSaved model: {record['saved_model']['path']} (card: {os.path.basename(record['saved_model']['card'])})")
    if record.get('additional_inference_metrics'):
        lines.append('Additional inference cohort metrics:')
        for k, v in record['additional_inference_metrics'].items():
            lines.append(f'  {k:<18}: {v}')
    if p.get('eval_seed') == p.get('random_seed'):
        lines.append('\nNote: performance was reported on the same folds used for selection, so it is optimistic.')
    else:
        lines.append('\nNote: performance is reported on a reshuffled partition (eval_seed), not on the selection folds. All rows '
                     'were still used during selection, so this is not a fully independent (nested) estimate.')
    with open(os.path.join(log_dir, 'fibe_run_log.txt'), 'w') as f:
        f.write('\n'.join(str(l) for l in lines) + '\n')

def fibe(feature_df, score_df, data_cleaning=False, fixed_features=None, columns_names=None, task_type=None, probability=False, balance=False, model_name=None, metric=None, voting_strictness=None, nFold=None, maxIter=None, tolerance=None, maxFeatures=None, save_intermediate=False, output_dir=None, inference_data_df=None, inference_score_df=None, verbose=True, random_seed=99, legacy_mode=False, save_log=True, log_console=True, curation_options=None, preprocess_options=None, eval_seed=None, save_model=True):
    '''
    feature_df: is the 2D feature matrix (supports DataFrame, Numpy Array, and List) with columns representing different features.
    score_df: is the 1D score vector as a column (supports DataFrame, Numpy Array, and List).
    data_cleaning: if True, curates the feature table before selection with the FIBE 2 curation (fibe_curation.curate):
            text codes, 'unknown'/yes-no values and categories become numbers; features with > 40% missing values, binary
            features with majority/minority >= 10, constant, date, free-text and duplicate columns are dropped. Every
            decision is saved in curation_report.csv / curation_mappings.csv (output_dir). No imputation happens here:
            missing values are imputed inside each training fold. Fixed features (given by name) are never dropped.
            With legacy_mode=True the FIBE 1.0 data_curation() is used instead (it imputes on the whole table).
    curation_options: dict of extra arguments for curate() when data_cleaning=True, e.g. {'drop_features': ['studyID'],
            'max_missing': 0.3, 'category_maps': {...}, 'combine_columns': {...}}. See fibe_curation.curate.
    preprocess_options: dict of in-fold preprocessing options: 'continuous_impute' ('median' | 'mean'), 'scaling'
            ('standard' | 'minmax' | None), 'add_indicator' (bool). Default: median/mode imputation and standard scaling
            of continuous features, fitted on each training split only. Binary features are mode-imputed and not scaled.
    fixed_features: Predefined features that must stay in the feature set and the FIBE algorithm does not add or remove those. 
            Must be either a List of names to select from 'feature_df', or DataFrame of features added separately to 'feature_df.'
    columns_names: contain the names of the features. The algorithm returns the names of the selected features from this list. 
            If not available, then the algorithm returns the column indexes of selected features. 
    task_type: either 'regression' or 'classification.' The default is 'regression.'
    probability: if True, probability values (for the class 1) that leads to binary classifications is returned. This option only works when the 'task_type' is 'classification'.
    balance: In a binary classification task, if the data is imbalanced in terms of classes, 'balance=True' uses resampling to balance the data.
    model_name: For the 'regression' task, choose from 'linearSVR', 'gaussianSVR', 'RegressionForest', 'AdaBoostDT', 'AdaBoostSVR', 
            and 'consensus' (consensus using 'linearSVR', 'gaussianSVR', and 'RegressionForest'). The default is 'linearSVR'. For 'classification' task, 
            to choose from 'linearSVC', 'gaussianSVC', 'RandomForest', 'AdaBoostDT', 'AdaBoostSVC', and 'consensus' (consensus using 'linerSVC', 
            'gaussianSVC', and 'RandomForest'). The default is 'linearSVC'.
    metric: the score optimised during selection. For the 'regression' task, choose from 'MAE', 'MAPE' and 'RMSE'. The default is 'MAE.'
            For the 'classification' task, choose from 'Accuracy', 'balanced_accuracy', 'F1-score,' and 'binaryROC'. The default is 'Accuracy'.
            'balanced_accuracy' (mean of sensitivity and specificity) is recommended for imbalanced outcomes. Lower is better for
            MAE, MAPE, RMSE and binaryROC; higher is better for the others. Whatever metric is optimised, the run log reports
            accuracy, balanced accuracy, sensitivity, specificity, PPV, NPV, F1 (and AUROC when probability=True).
    voting_strictness: Choose from 'strict', 'loose', 'weighted', 'union', 'conditional', '2-stage-selection-with-union', '2-stage-selection-with-weighted-voting', '2-stage-selection-with-stage2-weighted-voting', or 'best-fold'. The default is 'weighted'.
            'strict': chooses those features that are selected at least 0.6 X N times in N-fold cross-validation.
            'loose': chooses those features that are selected at least 0.4 X N times in N-fold cross-validation.
            'weighted': uses weighted ranking based on feature positions in each fold's selected feature list, with threshold at max_length (Km), and ensures features selected >=3 times (strict) are included.
            'union': takes the union of all features selected across all N outer folds.
            'conditional': first tries strict voting, then falls back to loose voting, and finally to union based on specific conditions.
            '2-stage-selection-with-union': first stage takes union of features from N outer folds, then reruns the entire FIBE process on these features with reshuffled data partitions (different random seed) to produce a second set of N feature selections, and finally takes union of the second stage features as the final selection.
            '2-stage-selection-with-weighted-voting': first stage takes union of features from N outer folds, reruns the FIBE process on these features with reshuffled data partitions, and finally applies weighted majority voting across all selected feature sets from both stages (total 2 x N lists) to determine the final feature subset.
            '2-stage-selection-with-stage2-weighted-voting': first stage takes union of features from N outer folds, reruns the FIBE process on these features with reshuffled data partitions, and finally applies weighted majority voting using only second-stage selected feature sets (N lists) to determine the final feature subset.
            'best-fold': evaluates each outer fold's selected features on all other (N-1) outer folds using N inner folds cross-validation on each, computes mean performance (accuracy/error) for each fold, and selects the fold with best mean performance (highest for classification, lowest for regression) as the final feature set.
    nFold: Number of folds in cross-validation. Preferred and default is '5'.
    maxIter: is the maximum number of iterations that the algorithm goes back and forth in forward inclusion and backward elimination in each fold. The default is '3'.
    tolerance: is the percentage of deviation in the error/accuracy threshold allowed. The default is '0.05', i.e., 5%.
    maxFeatures: is the number that indicate the number of features to be allowed under tolerance. Default is '3'.
    save_intermediate: if True, saves intermediate results to the specified directory. Default is False.
    output_dir: directory where intermediate results are saved if save_intermediate is True.
    inference_data_df: data for optional second inference cohort for prediction using the selected subset of features.
    inference_score_df: scores for optional second inference cohort for prediction using the selected subset of features.
    verbose: generates text for intermediate loss and selected feature list during iteration. The default is 'True'.
    random_seed: seed for shuffling the cross-validation folds used for SELECTION. Default 99 (the value FIBE has always used).
    eval_seed: seed for the folds used to REPORT performance of the final feature set (validationPerformance, predictions,
            run-log metrics). Default random_seed + 2000, so the reported folds are a fresh partition, different from the
            selection folds (stage 2 of 2-stage selection uses random_seed + 1000). Saved in the run log.
            With legacy_mode=True the reported folds are the selection folds, as in FIBE 1.0.
    legacy_mode: if True, reproduces FIBE <= 1.0 behaviour for published results: plain (unstratified) KFold, validation
            folds balanced when balance=True, no feature scaling, and binaryROC maximised. Default False.
    save_log: if True (default), writes fibe_run_log.txt and fibe_run_log.json (all parameters, package versions, data shape,
            per-fold feature lists, votes, final features and metrics) to output_dir, or to ./fibe_runs/run_<timestamp>/ if
            output_dir is None.
    log_console: if True (default) and save_log is True, also copies everything printed during the run to fibe_console.log.
    save_model: if True (default), fits the final feature set on all rows and saves model_final.joblib plus
            model_final_card.txt in output_dir. The saved model keeps the in-fold imputation/scaling values and, with
            data_cleaning=True, the coding of raw columns, so fibe_model.load_model(path).predict(new_raw_df) processes
            new subjects exactly like the training cohort. It holds no patient rows.
    Files always written with save_log: predictions.csv (subject, fold, actual, predicted, probability) and
    fold_scores.csv (per-fold metrics of the final features on the eval_seed folds).

    The outputs are (in order):
    final_features: is the list of features if 'columns_names' was not 'None'. Otherwise column indexes of the selected features. 
            This represents the final selected feature set after applying the chosen voting_strictness method.
    subjectList: is the list for subjects used in inference. Each subject/patient is assigned a name as 'subXX' and according to this list, 
            other outputs are organized in the subsequent generated lists.
    actualScore: is the list containing actual target scores. If 'model_name' is chosen as 'consensus', this list has a repetition of values 3 times, 
            to correspond to predictions by three models. If the argument 'save_intermediate' is set 'True', 'actualScore[-1]' contains an additional 
            list of actual score values of the inference data (if inference_data_df is provided).
    predictedScore: is the list containing predicted scores. If 'model_name' is chosen as 'consensus', this list has 3 predictions per observation. 
            Although 3 predictions per observation are generated here, 'consensus' uses an averaging of the losses for 3 predictions in decision-making. 
            If the argument 'probability' is set 'True' and 'task_type' is 'classification', then predictedScore contains an additional list of 
            prediction probability for class 1 score values for the inference data. The structure is then [predicted, predicted_probs].
    validationPerformance: is a list containing validation performance in terms of chosen 'metric' for 'nFold' folds. Each element corresponds to 
            the performance on one fold during cross-validation inference.
    dfw: is a DataFrame containing feature weights (for 'weighted' voting_strictness) or None (for other voting methods). 
            For '2-stage-selection-with-union', '2-stage-selection-with-weighted-voting', and '2-stage-selection-with-stage2-weighted-voting', dfw is a list [dfw1, dfw2] 
            where dfw1 contains feature weights from Stage 1 and dfw2 contains feature weights from Stage 2. 
            When available, each DataFrame contains columns: 'Feature', 'Weight', and 'Relative Weight (%)' sorted by 
            relative weight in descending order. 
    '''
    params = {k: v for k, v in locals().items() if k not in ('feature_df', 'score_df', 'fixed_features', 'inference_data_df', 'inference_score_df')}
    params['fixed_features'] = list(fixed_features.columns) if isinstance(fixed_features, pd.DataFrame) else fixed_features
    record = {'fibe_version': __version__, 'started': datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
    log_dir = None
    if save_log or save_intermediate or save_model:
        log_dir = output_dir if output_dir is not None else os.path.join(os.getcwd(), 'fibe_runs', datetime.now().strftime('run_%Y%m%d_%H%M%S'))
        os.makedirs(log_dir, exist_ok=True)
        if output_dir is None:
            output_dir = log_dir
    old_stdout, console_fh = sys.stdout, None
    if save_log and log_console:
        console_fh = open(os.path.join(log_dir, 'fibe_console.log'), 'w')
        sys.stdout = _Tee(old_stdout, console_fh)
    try:
        if log_dir is not None:
            print(f'FIBE {__version__}: run log folder: {log_dir}')
        out = _fibe_impl(feature_df, score_df, data_cleaning, fixed_features, columns_names, task_type, probability, balance, model_name, metric, voting_strictness, nFold, maxIter, tolerance, maxFeatures, save_intermediate, output_dir, inference_data_df, inference_score_df, verbose, random_seed, legacy_mode, record, curation_options, preprocess_options, eval_seed, save_model)
    finally:
        sys.stdout = old_stdout
        if console_fh is not None:
            console_fh.close()
    if save_log:
        record['finished'] = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        record['runtime_seconds'] = round((datetime.strptime(record['finished'], '%Y-%m-%d %H:%M:%S') - datetime.strptime(record['started'], '%Y-%m-%d %H:%M:%S')).total_seconds())
        record['parameters'] = {**params, **record.get('resolved_parameters', {}), 'output_dir': output_dir}
        record.pop('resolved_parameters', None)
        _write_run_log(log_dir, record)
    return out


def _fibe_impl(feature_df, score_df, data_cleaning, fixed_features, columns_names, task_type, probability, balance, model_name, metric, voting_strictness, nFold, maxIter, tolerance, maxFeatures, save_intermediate, output_dir, inference_data_df, inference_score_df, verbose, random_seed, legacy_mode, record, curation_options=None, preprocess_options=None, eval_seed=None, save_model=True):
    
    # Full documentation: see fibe().
    
    start_time = datetime.now()
    print("Code started running at:", start_time.strftime("%Y-%m-%d %H:%M:%S"))
    
    def apply_weighted_voting(selected_features_lists, verbose=False, descriptor=None, apply_threshold=True):
        if not selected_features_lists:
            return [], pd.DataFrame(columns=["Feature", "Weight", "Relative Weight (%)"])

        num_lists = len(selected_features_lists)
        descriptor = descriptor or f"{num_lists} folds"

        feature_counts = Counter([item for sublist in selected_features_lists for item in sublist])
        strict_threshold = max(1, round(0.6 * num_lists))
        strict_voting_features = [feat for feat, count in feature_counts.items() if count >= strict_threshold]
        if verbose:
            print(f"Features selected at least {strict_threshold} times that will be included : {strict_voting_features}")

        max_length = max((len(sublist) for sublist in selected_features_lists), default=0)
        dict_list = []
        for sublist in selected_features_lists:
            length = len(sublist)
            dict_list.append({sublist[i]: max_length - i for i in range(length)})

        if verbose:
            print(f"Features with assigned ranks in each set ({descriptor}): {dict_list}\n")

        final_dict = {}
        for d in dict_list:
            for key, value in d.items():
                final_dict[key] = final_dict.get(key, 0) + value

        if verbose:
            print(f"Final feature set over {descriptor} with weighted ranks: {final_dict}\n")

        if apply_threshold:
            # Threshold-based selection (original behavior)
            threshold = max_length
            final_dict_sorted = sorted(final_dict.items(), key=lambda x: x[1], reverse=True)

            if verbose:
                filtered_sorted = [(item[0], item[1]) for item in final_dict_sorted if item[1] >= threshold]
                print(f"Features selected after thresholding the weighted features, threshold = {threshold} : {filtered_sorted}")

            weighted_features = [item[0] for item in final_dict_sorted if item[1] >= threshold]

            for feat in strict_voting_features:
                if feat not in weighted_features:
                    weighted_features.append(feat)

            if verbose:
                print(f"Features selected that satisfied the threshold of {threshold} including features selected at least {strict_threshold} times: {weighted_features}\n")
        else:
            # Union-based: include all features (no threshold)
            weighted_features = list(final_dict.keys())
            if verbose:
                print(f"Union mode: Including all features (no threshold applied): {weighted_features}\n")

        if weighted_features:
            filtered_data = {key: value for key, value in final_dict.items() if key in weighted_features}
            dfw_local = pd.DataFrame(filtered_data.items(), columns=["Feature", "Weight"])
            total_weight = dfw_local["Weight"].sum()
            if total_weight == 0:
                dfw_local["Relative Weight (%)"] = 0.0
            else:
                dfw_local["Relative Weight (%)"] = (dfw_local["Weight"] / total_weight) * 100
            dfw_local = dfw_local.sort_values("Relative Weight (%)", ascending=False)
        else:
            dfw_local = pd.DataFrame(columns=["Feature", "Weight", "Relative Weight (%)"])

        return weighted_features, dfw_local
    
    # Data curation: FIBE 2 curate() (default) or the FIBE 1.0 data_curation() (legacy_mode); see below
    curation_result = None
    if data_cleaning == True and legacy_mode:
        feature_df, drop_log, mapping_list, imputation_log = data_curation(feature_df)
        log_files_generator(drop_log, mapping_list, imputation_log, output_dir)
    
    # Checking and converting to DataFrame if the features are in numpy array format
    if type(feature_df) is np.ndarray:
        if columns_names != None:
            # checking if the length of feature names is equal to the feature column numbers
            if feature_df.shape[1] != len(columns_names):
                raise ValueError("Number of columns in the Feature is not equal to the number of column names provided")
            else:
                feature_df = pd.DataFrame(data=feature_df, columns=columns_names)
        else:
            feature_df = pd.DataFrame(data=feature_df)
            
    # Checking and converting to DataFrame if the features are in list format
    elif isinstance(feature_df, list):
        if columns_names != None:
            # checking if the length of feature names are equal to the feature column numbers
            if len(feature_df[0]) != len(columns_names):
                raise ValueError("Number of columns in the Feature is not equal to the number of column names provided")
            else:
                feature_df = pd.DataFrame(data=feature_df, columns=columns_names)
        else:
            feature_df = pd.DataFrame(data=feature_df)
    
    # checking and converting to DataFrame if the target is in numpy array format
    if type(score_df) is np.ndarray:
        score_df = pd.DataFrame(data=score_df)
    
    # Checking and converting to DataFrame if the target is in list format
    elif isinstance(score_df, list):
        score_df = pd.DataFrame(data=score_df)
    elif isinstance(score_df, pd.Series):
        score_df = score_df.to_frame()
    
    # checking if the observation/subject numbers are equal in features and in targets
    if feature_df.shape[0] != score_df.shape[0]:
        raise ValueError("Number of rows in the Feature is not equal to the number of rows in Score")

    if inference_data_df is not None and inference_score_df is None:
        raise ValueError("Scores for inference cohort is not provided.")
    
    if inference_data_df is not None and inference_score_df is not None:
        # Checking and converting to DataFrame if the inference features are in numpy array format
        if type(inference_data_df) is np.ndarray:
            if columns_names != None:
                # checking if the length of feature names is equal to the feature column numbers
                if inference_data_df.shape[1] != len(columns_names):
                    raise ValueError("Number of columns in the inference feature is not equal to the number of column names provided")
                else:
                    inference_data_df = pd.DataFrame(data=inference_data_df, columns=columns_names)
            else:
                inference_data_df = pd.DataFrame(data=inference_data_df)
                
        # Checking and converting to DataFrame if the features are in list format
        elif isinstance(inference_data_df, list):
            if columns_names != None:
                # checking if the length of feature names are equal to the feature column numbers
                if len(inference_data_df[0]) != len(columns_names):
                    raise ValueError("Number of columns in the inference feature is not equal to the number of column names provided")
                else:
                    inference_data_df = pd.DataFrame(data=inference_data_df, columns=columns_names)
            else:
                inference_data_df = pd.DataFrame(data=inference_data_df)

        # checking and converting to DataFrame if the target is in numpy array format
        if type(inference_score_df) is np.ndarray:
            inference_score_df = pd.DataFrame(data=inference_score_df)
        
        # Checking and converting to DataFrame if the target is in list format
        elif isinstance(inference_score_df, list):
            inference_score_df = pd.DataFrame(data=inference_score_df)
        elif isinstance(inference_score_df, pd.Series):
            inference_score_df = inference_score_df.to_frame()
    
        # checking if the observation/subject numbers are equal in features and in targets
        if inference_data_df.shape[0] != inference_score_df.shape[0]:
            raise ValueError("Number of rows in the inference feature is not equal to the number of rows in inference score")
    
    # Rows without a target cannot be used (never imputed)
    no_target = score_df.iloc[:, 0].isna().to_numpy()
    if no_target.any():
        print(f"Leaving out {int(no_target.sum())} rows without a target value.")
        record.setdefault('data_notes', []).append(f"{int(no_target.sum())} rows without a target left out")
        feature_df = feature_df.loc[~no_target].reset_index(drop=True)
        score_df = score_df.loc[~no_target].reset_index(drop=True)
        if isinstance(fixed_features, (pd.DataFrame, np.ndarray)):
            fixed_features = (fixed_features.loc[~no_target].reset_index(drop=True) if isinstance(fixed_features, pd.DataFrame)
                              else fixed_features[~no_target])

    if data_cleaning == True and not legacy_mode:
        opts = dict(curation_options or {})
        keep = list(opts.pop('keep', []) or [])
        if isinstance(fixed_features, list):
            keep += [f for f in fixed_features if f not in keep]
        opts.setdefault('verbose', verbose)
        curation_result = curate(feature_df, keep=keep, **opts)
        feature_df = curation_result.data
        if output_dir is not None:
            curation_result.save(output_dir, name='curation')
        record['curation'] = {'summary': curation_result.summary(),
                              'n_input_columns': int(len(curation_result.report)),
                              'n_kept': int(curation_result.data.shape[1]),
                              'dropped': curation_result.report.loc[curation_result.report['action'] == 'dropped', ['feature', 'reason', 'detail']].to_dict(orient='records'),
                              'settings': curation_result.settings,
                              'files': 'curation_report.csv, curation_mappings.csv, curation_data.csv' if output_dir else None}
        if inference_data_df is not None:
            inference_data_df = pd.concat([apply_curation(inference_data_df, curation_result),
                                           inference_data_df[[c for c in inference_data_df.columns if c not in curation_result.data.columns and c in keep]]], axis=1)

    if fixed_features is not None:
        if isinstance(fixed_features, list):
            for feature in fixed_features: 
                if feature not in feature_df.columns:
                    raise ValueError(f'You provided a fixed feature "{feature}," which does not exist in the Feature matrix.')
            specialist_features = feature_df[fixed_features]
            feature_df = feature_df.drop(fixed_features, axis=1)
        elif isinstance(fixed_features, pd.DataFrame):
            if feature_df.shape[0] != fixed_features.shape[0]:
                raise ValueError("Number of rows in the Feature is not equal to the number of rows in the fixed features.")
            specialist_features = copy.deepcopy(fixed_features)
        elif type(fixed_features) is np.ndarray:
            specialist_features = pd.DataFrame(data=fixed_features)
            if feature_df.shape[0] != specialist_features.shape[0]:
                raise ValueError("Number of rows in the Feature is not equal to the number of rows in the fixed features.")
        else:
            raise ValueError("Fixed features must be provided either as a List of feature names, or numpy array, or as a DataFrame containing features.")
    else:
        specialist_features = []
            
    # Models need numbers
    non_numeric = [c for c in feature_df.columns if not pd.api.types.is_numeric_dtype(feature_df[c])]
    if len(specialist_features) != 0:
        non_numeric += [c for c in specialist_features.columns if not pd.api.types.is_numeric_dtype(specialist_features[c])]
    if non_numeric:
        raise ValueError(f"Non-numeric feature columns {non_numeric[:10]}{' ...' if len(non_numeric) > 10 else ''}: use data_cleaning=True to code them.")
    if np.isinf(feature_df.to_numpy(dtype=float)).any():
        feature_df = feature_df.replace([np.inf, -np.inf], np.nan)
        print("Infinite values set to missing.")
    if legacy_mode and (feature_df.isna().any().any() or (len(specialist_features) != 0 and specialist_features.isna().any().any())):
        raise ValueError("Missing values in the features. legacy_mode=True does no in-fold imputation: use data_cleaning=True "
                         "(FIBE 1.0 curation, imputes the whole table) or legacy_mode=False.")

    # Assigning a task type if None
    if task_type == None:
        task_type = 'regression'
        
    if task_type == 'regression' and probability == True:
        raise ValueError("Probability values cannot be generated for regression tasks.")
    
    # Checking preconditions for balancing imbalanced data   
    if balance == True and task_type == 'regression':
        raise ValueError("Data cannot be made balanced for regression task.")
    elif balance == True and score_df.iloc[:, 0].nunique() > 2:
        raise ValueError("Balancing data only works for binary classification problem. You have more than 2 classes.")
    
    # Assigning a model if None, or, assigning models based on task type
    if task_type == 'regression':
        if model_name == None or model_name == 'linearSVR':
            model = SVR(kernel = 'linear', C=1.0, epsilon=0.2)  # Default
        elif model_name == 'gaussianSVR':
            model = SVR(kernel = 'rbf', C=1.0, gamma='scale')
        elif model_name == 'RegressionForest':
            model = RandomForestRegressor(n_estimators = 100, random_state=42, max_depth=5)
        elif model_name == 'AdaBoostDT':
            if sk_version == 0:
                model = AdaBoostRegressor(base_estimator=None, n_estimators=50, learning_rate=1.0, random_state=42)
            else:
                model = AdaBoostRegressor(estimator=None, n_estimators=50, learning_rate=1.0, random_state=42)
        elif model_name == 'AdaBoostSVR':
            if sk_version == 0:
                model = AdaBoostRegressor(base_estimator=SVR(), n_estimators=50, learning_rate=1.0, random_state=42)
            else:
                model = AdaBoostRegressor(estimator=SVR(), n_estimators=50, learning_rate=1.0, random_state=42)
        elif model_name == 'consensus':
            model = { 
            "Regression Forest" : RandomForestRegressor(n_estimators = 100, random_state=42, max_depth=5),
            "Gaussian SVR" : SVR(kernel = 'rbf', C=1.0, gamma='scale'), 
            "Linear SVR" : SVR(kernel = 'linear', C=1.0, epsilon=0.2)
            } 
        else:
            raise ValueError("Unknown model name. You might have misspelled the name or chose a model that does classification by mistake.")
    elif task_type == 'classification':
        if model_name == None or model_name == 'linearSVC':
            model = SVC(kernel = 'linear', C=1.0)  # Default
            if probability == True:
                model_infer = _prob_svc(kernel = 'linear', C=1.0)
        elif model_name == 'gaussianSVC':
            model = SVC(kernel = 'rbf', C=1.0, gamma='scale')
            if probability == True:
                model_infer = _prob_svc(kernel = 'rbf', C=1.0, gamma='scale')
        elif model_name == 'RandomForest':
            model = RandomForestClassifier(n_estimators=100, random_state=42, max_depth=5)
            if probability == True:
                model_infer = RandomForestClassifier(n_estimators=100, random_state=42, max_depth=5)
        elif model_name == 'AdaBoostDT':
            if sk_version == 0:
                model = AdaBoostClassifier(base_estimator=None, n_estimators=50, learning_rate=1.0, random_state=42)
            else:
                model = AdaBoostClassifier(estimator=None, n_estimators=50, learning_rate=1.0, random_state=42)
        elif model_name == 'AdaBoostSVC':
            model = _adaboost_svc()
        elif model_name == 'consensus':
            model = { 
                "Random Forest" : RandomForestClassifier(n_estimators = 100, random_state=42, max_depth=5),
                "Gaussian SVC" : SVC(kernel = 'rbf', C=1.0, gamma='scale'), 
                "Linear SVC" : SVC(kernel = 'linear', C=1.0)
                }
            if probability == True:
                model_infer = { 
                "Random Forest" : RandomForestClassifier(n_estimators = 100, random_state=42, max_depth=5),
                "Gaussian SVC" : _prob_svc(kernel = 'rbf', C=1.0, gamma='scale'), 
                "Linear SVC" : _prob_svc(kernel = 'linear', C=1.0)
                }     
        else:
            raise ValueError("Unknown model name. You might have misspelled the name or chose a model that does regression by mistake.")
    else:
        raise ValueError("Unknown task. Please select either 'regression' or 'classification.'")
        
    metric = _normalise_metric(metric)
    if task_type == 'regression' and metric == None:
        metric = 'MAE' # Default 
    elif task_type == 'classification' and metric == None:
        metric = 'Accuracy'   # Default 
        
    if task_type == 'regression':
        if metric not in REGRESSION_METRICS:
            raise ValueError(f'{metric} is not supported for regression task. Choose from {REGRESSION_METRICS}.')
    elif task_type == 'classification':
        if metric not in CLASSIFICATION_METRICS:
            raise ValueError(f'{metric} is not supported for classification task. Choose from {CLASSIFICATION_METRICS}.')
        if metric in ('F1-score', 'binaryROC') and score_df.iloc[:, 0].nunique() != 2:
            raise ValueError(f'{metric} needs a binary outcome. Use Accuracy or balanced_accuracy for more than 2 classes.')

    # Class labels of the whole target (negative, positive), so binary metrics also work on folds holding one class
    global _BINARY_LABELS
    if task_type == 'classification' and score_df.iloc[:, 0].nunique() == 2:
        _BINARY_LABELS = tuple(sorted(score_df.iloc[:, 0].unique()))
    else:
        _BINARY_LABELS = None

    # In-fold preprocessing (FIBE 2 FoldPreprocessor) in front of every model unless legacy_mode: missing values ->
    # training median (continuous) / mode (binary), then standard scaling of continuous columns. Learned on each
    # training split only. Trees are unaffected by scaling.
    scale_features = not legacy_mode
    infold = {**INFOLD_DEFAULTS, **(preprocess_options or {})}
    if scale_features:
        all_cols = pd.concat([specialist_features, feature_df], axis=1) if len(specialist_features) != 0 else feature_df
        preprocessor = make_preprocessor(preprocess_options, all_cols)
        model = wrap_model(model, preprocessor)
        if probability == True:
            model_infer = wrap_model(model_infer, preprocessor)
    
    if voting_strictness == None:
        voting_strictness = 'weighted'  # Default 
        
    if nFold == None:
        nFold = 5   # Default 
        
    if maxIter == None:
        maxIter = 3  # Default 
    elif maxIter < 1:
        raise ValueError("maxIter must be a positive integer and greater than zero.")
        
    if voting_strictness == 'strict':
        vote = round(0.6 * nFold)
    elif voting_strictness == 'loose':
        vote = round(0.4 * nFold)
    elif voting_strictness == 'conditional':
        vote = 101
    elif voting_strictness == 'weighted':
        vote = 102
    elif voting_strictness == 'union':
        vote = 103
    elif voting_strictness == '2-stage-selection-with-union':
        vote = 104
    elif voting_strictness == 'best-fold':
        vote = 105
    elif voting_strictness == '2-stage-selection-with-weighted-voting':
        vote = 106
    elif voting_strictness == '2-stage-selection-with-stage2-weighted-voting':
        vote = 107
    else:
        raise ValueError("Unknown voting strictness. Must be either 'strict', 'loose', 'weighted', 'union', 'conditional', '2-stage-selection-with-union', '2-stage-selection-with-weighted-voting', '2-stage-selection-with-stage2-weighted-voting', or 'best-fold.'")
        
    if tolerance == None:
        tolerance = 0.05  # Default 
    elif tolerance == 1:
        raise ValueError("tolerance cannot be 1.")
        
    if maxFeatures == None:
        maxFeatures = 3  # Default  previously --> round(0.25*feature_df.shape[1])
    elif maxFeatures > feature_df.shape[1]:
        raise ValueError("maxFeatures cannot be greater than the total number of features available.")
    
    if save_intermediate and output_dir is None:
        raise ValueError("Directory for saving intermediate results is not provided.")


    flag_union = 0
    shuffle_flag = True
    if shuffle_flag == False:
        random_seed = None
    elif random_seed is None:
        random_seed = 99  #default

    # Seed for the folds that REPORT performance: a fresh partition unless legacy_mode (1.0 reused the selection folds)
    if legacy_mode:
        eval_seed = random_seed
    elif eval_seed is None:
        eval_seed = None if random_seed is None else random_seed + 2000
    if not legacy_mode and eval_seed == random_seed:
        warnings.warn("eval_seed equals random_seed: performance is reported on the selection folds (optimistic).")

    lower_better = _lower_is_better(metric, task_type, legacy_mode)

    # ------------- record for the run log -------------
    record['resolved_parameters'] = {'task_type': task_type, 'model_name': model_name if model_name is not None else ('linearSVR' if task_type == 'regression' else 'linearSVC'),
                                     'metric': metric, 'metric_direction': 'lower is better' if lower_better else 'higher is better',
                                     'voting_strictness': voting_strictness, 'nFold': nFold, 'maxIter': maxIter, 'tolerance': tolerance,
                                     'maxFeatures': maxFeatures, 'random_seed': random_seed, 'eval_seed': eval_seed,
                                     'performance_folds': ('same partition as selection (legacy)' if eval_seed == random_seed else f'reshuffled partition (eval_seed={eval_seed}), different from the selection folds'), 'random_seed_stage2': (random_seed + 1000) if (random_seed is not None and voting_strictness.startswith('2-stage')) else None,
                                     'cv_splitter': 'StratifiedKFold' if (task_type == 'classification' and not legacy_mode) else 'KFold',
                                     'infold_preprocessing': (f"impute {infold['continuous_impute']} (continuous) / mode (binary), scaling {infold['scaling']} (continuous only), "
                                                              f"indicators {infold['add_indicator']}; fitted on each training split") if scale_features else 'none',
                                     'data_curation': ('FIBE 1.0 data_curation (legacy)' if legacy_mode else 'FIBE 2 curate()') if data_cleaning else 'none',
                                     'balance_applied_to': ('training folds and validation folds (legacy)' if legacy_mode else 'training folds only') if balance else 'not used',
                                     'model_object': repr(model)}
    target = score_df.iloc[:, 0]
    record['environment'] = {'python': platform.python_version(), 'numpy': np.__version__, 'pandas': pd.__version__,
                             'scikit-learn': sklearn.__version__, 'platform': platform.platform()}
    record['data'] = {'n_subjects': int(feature_df.shape[0]), 'n_candidate_features': int(feature_df.shape[1]),
                      'n_fixed_features': int(len(specialist_features.columns)) if len(specialist_features) != 0 else 0,
                      'candidate_features': list(map(str, feature_df.columns)),
                      'n_missing_values': int(feature_df.isna().sum().sum()),
                      'notes': record.get('data_notes', []),
                      'fingerprint_sha256': hashlib.sha256(pd.util.hash_pandas_object(pd.concat([feature_df, score_df.set_axis(['__target__'], axis=1)] + ([specialist_features] if len(specialist_features) != 0 else []), axis=1), index=False).values.tobytes()).hexdigest()[:16]}
    if task_type == 'classification':
        record['data']['class_counts'] = {str(k): int(v) for k, v in target.value_counts().sort_index().items()}
    else:
        record['data']['target_summary'] = {k: float(v) for k, v in target.describe().items()}
    if inference_data_df is not None:
        record['data']['n_additional_inference_subjects'] = int(inference_data_df.shape[0])
    record['fold_feature_lists'] = {}
    record['voting_notes'] = []
    
    # training a model
    selectedFeatures = train(maxIter, nFold, feature_df, score_df, shuffle_flag, random_seed, specialist_features, task_type, balance, model_name, model, metric, tolerance, maxFeatures, save_intermediate, output_dir, verbose, legacy_mode=legacy_mode)
    record['fold_feature_lists']['stage1' if voting_strictness.startswith('2-stage') else 'outer_folds'] = copy.deepcopy(selectedFeatures)
    
    # selectedFeatures = [[features in fold-1], [features in fold-2],...., [features in fold-n]]
    
    # 2-stage-selection variations
    dfw_stage_combined = None
    dfw1 = None
    dfw2 = None
    if vote in (104, 106, 107):  # two-stage selections
        if verbose:
            print(f"\n============================== Stage 1 Complete =====================================\n")
            print(f"Running {voting_strictness} approach...\n")
        
        selectedFeatures_stage1 = copy.deepcopy(selectedFeatures)
        
        # Calculate dfw1 for Stage 1 features (union-based, no threshold)
        _, dfw1 = apply_weighted_voting(selectedFeatures_stage1, verbose=False, descriptor=f"Stage 1 ({nFold} folds)", apply_threshold=False)
        
        # Stage 1: Get union of all features from first stage (order-preserving, so runs are repeatable)
        X_stage1 = [item for sublist in selectedFeatures_stage1 for item in sublist]
        stage1_union = _ordered_unique(X_stage1)
        
        if verbose:
            print(f"Stage 1: Union of features from {nFold} outer folds: {stage1_union}\n")
            print(f"Number of features selected in Stage 1: {len(stage1_union)}\n")
        
        if len(stage1_union) == 0:
            raise ValueError("Stage 1 did not select any features. Cannot proceed to Stage 2.")
        
        feature_df_stage2 = feature_df[stage1_union].copy()
        
        if verbose:
            print(f"\n============================== Stage 2: Training on Stage 1 Features =====================================\n")
        
        # Stage 2: Use different random seed to reshuffle data partitions
        random_seed_stage2 = None if random_seed is None else random_seed + 1000
        
        if verbose:
            print(f"Stage 2: Using random seed {random_seed_stage2} (different from Stage 1 seed {random_seed}) for reshuffled data partitions.\n")
        
        selectedFeatures_stage2 = train(maxIter, nFold, feature_df_stage2, score_df, shuffle_flag, random_seed_stage2, specialist_features, task_type, balance, model_name, model, metric, tolerance, maxFeatures, save_intermediate, output_dir, verbose, legacy_mode=legacy_mode)
        record['fold_feature_lists']['stage2'] = copy.deepcopy(selectedFeatures_stage2)
        
        # dfw2: union-based for 104, threshold-based for 106/107
        apply_threshold_stage2 = (vote in (106, 107))
        _, dfw2 = apply_weighted_voting(selectedFeatures_stage2, verbose=False, descriptor=f"Stage 2 ({nFold} folds)", apply_threshold=apply_threshold_stage2)
        
        X_stage2 = [item for sublist in selectedFeatures_stage2 for item in sublist]
        final_features_stage2 = _ordered_unique(X_stage2)
        
        if verbose:
            print(f"\n============================== Stage 2 Complete =====================================\n")
            print(f"Stage 2: Union of features from {nFold} outer folds: {final_features_stage2}\n")
            print(f"Number of features selected in Stage 2: {len(final_features_stage2)}\n")
        
        selectedFeatures = copy.deepcopy(selectedFeatures_stage2)
        
        if vote == 104:  # with union
            final_features = final_features_stage2.copy()
        elif vote == 106:  # with weighted voting across both stages
            combined_feature_lists = selectedFeatures_stage1 + selectedFeatures_stage2
            combined_descriptor = f"{len(combined_feature_lists)} fold sets (Stage 1 + Stage 2)"
            final_features, dfw_stage_combined = apply_weighted_voting(combined_feature_lists, verbose=verbose, descriptor=combined_descriptor)
        elif vote == 107:  # with weighted voting from Stage 2 only
            stage2_descriptor = f"{len(selectedFeatures_stage2)} fold sets (Stage 2 only)"
            final_features, _ = apply_weighted_voting(selectedFeatures_stage2, verbose=verbose, descriptor=stage2_descriptor)
        
    print(f"\n============================== Inference =====================================\n")
    
    # inference
    if probability == True:
        model = model_infer
    
    # Initialize dfw to None (will be set for weighted voting)
    dfw = None
    if vote in (104, 106, 107):  # two-stage selections
        dfw = [dfw1, dfw2]

    # Selection counts over the outer-fold lists used for voting
    fold_lists = selectedFeatures
    counts = Counter([item for sublist in fold_lists for item in sublist])
    record['vote_counts'] = dict(sorted(counts.items(), key=lambda kv: -kv[1]))
    if verbose:
        print(f"\nVoting strictness is selected: {voting_strictness}\n")

    # ---- decide the core feature list (fixed/specialist features are added once, at the end) ----
    if vote == round(0.6 * nFold) or vote == round(0.4 * nFold):     # strict / loose
        final_features = [element for element, count in counts.items() if count >= vote]
        record['voting_notes'].append(f"{voting_strictness}: features selected in at least {vote} of {nFold} folds")
    
    elif vote == 102:  # weighted (default)
        final_features, dfw = apply_weighted_voting(fold_lists, verbose=verbose, descriptor=f"{nFold}-folds")
        max_len = max((len(l) for l in fold_lists), default=0)
        record['voting_notes'].append(f"weighted: rank weight = Km - position, Km = longest fold list = {max_len}; kept if summed weight >= {max_len} or selected in >= {max(1, round(0.6 * nFold))} folds")
    
    elif vote == 103:  # union, ordered by frequency
        selectedFeatures_sorted = sorted(counts.items(), key=lambda x: x[1], reverse=True)
        final_features = [item[0] for item in selectedFeatures_sorted]
        if verbose:
            print(f"Following features appeared in the union: {final_features}\n")
        _, dfw = apply_weighted_voting(fold_lists, verbose=verbose, descriptor=f"{nFold}-folds (union)", apply_threshold=False)
    
    elif vote == 105:  # best-fold
        final_features, best_fold_idx, fold_perf = evaluate_features_across_folds(fold_lists, feature_df, score_df, nFold, shuffle_flag, random_seed, specialist_features, balance, model_name, model, metric, task_type, verbose=verbose, legacy_mode=legacy_mode)
        record['best_fold'] = {'best_fold': best_fold_idx + 1, 'fold_performance': fold_perf}
        record['voting_notes'].append(f"best-fold: fold {best_fold_idx + 1}'s list had the best mean {metric} on the other folds")
    
    elif vote in (104, 106, 107):
        if verbose:
            print(f"Final features from {voting_strictness}: {final_features}\n")
        record['voting_notes'].append(f"{voting_strictness}: stage 2 seed = {random_seed + 1000 if random_seed is not None else None}")
    
    elif vote == 101:  # conditional
        total_sum = sum(counts.values())
        floored_mean = math.floor(total_sum / nFold)
        if verbose:
            print(f"Average number of features over {nFold}-folds: {floored_mean}")
        final_features = [element for element, count in counts.items() if count >= round(0.6 * nFold)]
        if len(final_features) >= (2/3)*floored_mean:
            choice = 'strict'
            if verbose:
                print(f"Number of features (w/o specialist features) after strict voting: {len(final_features)}, which is greater or equal 2/3 of the average number of features (i.e., {floored_mean}) over {nFold}-folds. So keeping 'strict' features.\n")
        else:
            final_features = [element for element, count in counts.items() if count >= round(0.4 * nFold)]
            if len(final_features) <= 2 and floored_mean > 4:
                choice = 'union'
                if verbose:
                    print(f"Number of features (w/o specialist features) after loose voting: {len(final_features)}, which is less or equal 2, while the average number of features (i.e., {floored_mean}) over {nFold}-folds is greater than 4. So keeping 'union' of features.\n")
                final_features = list(counts.keys())
            else:
                choice = 'loose'
                if verbose:
                    print(f"Number of features (w/o specialist features) after loose voting: {len(final_features)}, which is greater than 2. So keeping 'loose' features.\n")
        record['voting_notes'].append(f"conditional: '{choice}' rule used (mean list length {floored_mean})")

    # An empty vote (possible with strict/loose/conditional) used to crash inference
    if len(final_features) == 0 and len(specialist_features) == 0:
        top = max(counts.values()) if counts else 0
        final_features = [f for f, c in counts.items() if c == top]
        msg = f"No feature passed '{voting_strictness}' voting; falling back to the most frequently selected feature(s) ({top} of {nFold} folds): {final_features}"
        warnings.warn(msg)
        print('WARNING: ' + msg)
        record['voting_notes'].append(msg)
        if len(final_features) == 0:
            raise RuntimeError("No features were selected in any fold.")

    core_features = list(final_features)
    if verbose:
        print(f"Reporting performance of the final features on folds reshuffled with eval_seed={eval_seed} (selection used random_seed={random_seed}).\n")
    subjectList, actual_score, predicted_score, validationPerformance = inference(core_features, nFold, feature_df, score_df, shuffle_flag, eval_seed, specialist_features, balance, model_name, model, metric, task_type, probability, legacy_mode=legacy_mode)
    
    if probability == True:
        record['summary_metrics'] = _summary_metrics(task_type, actual_score, predicted_score[0], predicted_score[1])
    else:
        record['summary_metrics'] = _summary_metrics(task_type, actual_score, predicted_score)
    record['validation_performance'] = [float(v) for v in validationPerformance]
        
    # inference on additional data
    if inference_data_df is not None and inference_score_df is not None:
        subjectList_add, actual_score_add, predicted_score_add, validationPerformance_add = inference_additional(core_features, feature_df, score_df, specialist_features, inference_data_df, inference_score_df, model_name, model, metric, task_type, probability, balance=balance, legacy_mode=legacy_mode)
        if probability == True:
            record['additional_inference_metrics'] = _summary_metrics(task_type, actual_score_add, predicted_score_add[0], predicted_score_add[1])
        else:
            record['additional_inference_metrics'] = _summary_metrics(task_type, actual_score_add, predicted_score_add)
        actual_score = actual_score + [actual_score_add]  
        predicted_score = predicted_score + [predicted_score_add]
        validationPerformance = validationPerformance + [validationPerformance_add]

    if len(specialist_features) != 0:
        final_features = list(specialist_features.columns) + core_features
    else:
        final_features = core_features
    record['final_features'] = list(map(str, final_features))

    # ---- predictions.csv / fold_scores.csv ----
    probs = None
    preds_flat = predicted_score[0] if probability == True else predicted_score
    if probability == True:
        probs = predicted_score[1]
    subj = list(subjectList)
    n_cv = len(subj)
    fold_by_row = {}
    for k, (_, test_idx) in enumerate(_split(_make_kfold(nFold, shuffle_flag, eval_seed, task_type, legacy_mode), feature_df, score_df)):
        for i in test_idx:
            fold_by_row[int(i)] = k + 1
    rows = [int(str(x)[3:]) - 1 for x in subj]
    pred_df = pd.DataFrame({'subject': subj, 'row': rows, 'fold': [fold_by_row[r] for r in rows],
                            'actual': actual_score[:n_cv], 'predicted': list(preds_flat)[:n_cv]})
    if probs is not None:
        pred_df['probability'] = list(probs)[:n_cv]
    record['_predictions'] = pred_df
    fs = []
    for k, grp in pred_df.groupby('fold'):
        row = {'fold': int(k), 'n': int(len(grp)), metric: float(loss_estimation(metric, grp['actual'], grp['predicted']))}
        row.update({m: v for m, v in _summary_metrics(task_type, grp['actual'].to_numpy(), grp['predicted'].to_numpy()).items()
                    if m not in ('TP', 'FN', 'TN', 'FP')})
        fs.append(row)
    record['_fold_scores'] = pd.DataFrame(fs)

    # ---- final model on all rows ----
    if save_model and output_dir is not None:
        X_all = pd.concat([specialist_features, feature_df[core_features]], axis=1) if len(specialist_features) != 0 else feature_df[core_features].copy()
        y_all = score_df
        if balance and not legacy_mode:
            X_fit, y_fit = balanceData(X_all, score_df)
        else:
            X_fit, y_fit = X_all, y_all
        est = {k: clone(v) for k, v in model.items()} if isinstance(model, dict) else clone(model)
        for e in (est.values() if isinstance(est, dict) else [est]):
            e.fit(X_fit, y_fit.values.ravel())
        perf = dict(record['summary_metrics'])
        fm = FibeModel(est, list(X_all.columns), task_type, record['resolved_parameters']['model_name'], probability,
                       curation=CurationSpec(curation_result) if curation_result is not None else None,
                       class_labels=list(_BINARY_LABELS) if _BINARY_LABELS is not None else (sorted(score_df.iloc[:, 0].unique().tolist()) if task_type == 'classification' else None),
                       training_ranges=training_ranges(X_all), performance=perf, eval_seed=eval_seed, random_seed=random_seed,
                       n_train=int(len(X_all)), balance=bool(balance and not legacy_mode), fibe_version=__version__)
        path = fm.save(os.path.join(output_dir, 'model_final.joblib'))
        record['saved_model'] = {'path': path, 'card': os.path.splitext(path)[0] + '_card.txt', 'features': list(map(str, X_all.columns))}
        print(f"Final model (all {len(X_all)} rows) saved: {path}")
    record['feature_weights'] = dfw.to_string(index=False) if isinstance(dfw, pd.DataFrame) else (
        '\n'.join(f"Stage {i+1}:\n{d.to_string(index=False)}" for i, d in enumerate(dfw) if isinstance(d, pd.DataFrame)) if isinstance(dfw, list) else None)

    return final_features, subjectList, actual_score, predicted_score, validationPerformance, dfw
        
        
def train(maxIter, nFold, feature_df, score_df, shuffle_flag, random_seed, specialist_features, task_type, balance, model_name, model, metric, tolerance, maxFeatures, save_intermediate, output_dir, verbose=False, legacy_mode=False):
    max_iter = maxIter
    kf5 = _make_kfold(nFold, shuffle_flag, random_seed, task_type, legacy_mode)
    lower_better = _lower_is_better(metric, task_type, legacy_mode)
    
    frequency_of_features_selected_all_fold = []

    oF = 0
    
    if verbose:
        print(f"Total Number of Features to Traverse in each fold: {len(feature_df.columns)}")
        print(f"Tolerance is selected: {tolerance}")
        print(f"Maximum number of Features allowed under tolerance, if not best: {maxFeatures}\n")
        
    for outer_fold in _split(kf5, feature_df, score_df):
        print("\n=================================================================================\n")
        flag_FI = 0
        flag_BE = 0
        
        
        train_val_df = feature_df.iloc[outer_fold[0]]
        train_val_score_df = score_df.iloc[outer_fold[0]]
        if len(specialist_features) != 0:
            train_specialist = specialist_features.iloc[outer_fold[0]]
        
        oF += 1
            
        selected_features = []
        best_features = []
        
        if lower_better:
            lowest_error = float('inf')
            error_to_fill = lowest_error #newadd
        else:
            highest_accuracy = float('-inf')
            error_to_fill = highest_accuracy #newadd
        
        for i in range(max_iter):
            noFeat_tolerance = 0
            exit_flag = 0
            for q in range(len(feature_df.columns)): 
                if verbose:
                    print(f"[Fold: {oF} | Iter: {i+1} | FI | Traversal: {q+1}]", flush=True)
                temp_error = []
                for feature in feature_df.columns:
                    if feature in selected_features:
                        temp_error.append(error_to_fill)
                        continue

                    # Add the new feature to the selected features
                    temp_features = selected_features + [feature]
                    inner_error = []

                    for inner_fold in _split(kf5, train_val_df, train_val_score_df):
                        training = train_val_df.iloc[inner_fold[0]]
                        validation = train_val_df.iloc[inner_fold[1]]

                        if len(specialist_features) != 0:
                            train_spec = train_specialist.iloc[inner_fold[0]]
                            valid_spec = train_specialist.iloc[inner_fold[1]]

                        # training
                        df_score = train_val_score_df.iloc[inner_fold[0]]
                        df_feature = training[temp_features]

                        # validation
                        df_val_score = train_val_score_df.iloc[inner_fold[1]]
                        df_val_feature = validation[temp_features]

                        has_spec = len(specialist_features) != 0
                        df_feature, df_score, df_val_feature, df_val_score = _prepare_fold(
                            df_feature, df_score, df_val_feature, df_val_score,
                            train_spec if has_spec else None, valid_spec if has_spec else None, balance, legacy_mode)

                        if model_name == 'consensus':
                            for one_model in model:
                                model_ = model[one_model]

                                # Train a Regressor with the selected features and predict
                                model_.fit(df_feature, df_score.values.ravel())
                                y_pred = model_.predict(df_val_feature)

                                # Calculate the mean absolute error for the validation set
                                inner_error.append(loss_estimation(metric, df_val_score, y_pred))
                        else:
                            # Train a Regressor with the selected features and predict
                            model.fit(df_feature, df_score.values.ravel())
                            y_pred = model.predict(df_val_feature)

                            # Calculate the mean absolute error for the validation set
                            inner_error.append(loss_estimation(metric, df_val_score, y_pred))

                    temp_error.append(np.mean(inner_error)) #newadd

                    if verbose:
                        if lower_better:
                            print(f"[Fold: {oF} | Iter: {i+1} | FI | Traversal: {q+1}] -> Feature Added: {feature} | Error Found: {np.mean(inner_error)}", flush=True)
                        else:
                            print(f"[Fold: {oF} | Iter: {i+1} | FI | Traversal: {q+1}] -> Feature Added: {feature} | Score Found: {np.mean(inner_error)}", flush=True)

                if all(f in selected_features for f in feature_df.columns):
                    # every candidate is already in the list; argmin/argmax would re-add a selected feature
                    flag_FI = 1
                    break
                if lower_better:
                    if np.min(temp_error) <= lowest_error*(1+tolerance):
                        selected_features.append(feature_df.columns[np.argmin(temp_error)])
                        
                        if np.min(temp_error) > lowest_error:
                            noFeat_tolerance += 1
                            print(f"[Fold: {oF} | Iter: {i+1} | FI | Traversal: {q+1}] -- {noFeat_tolerance} feature(s) allowed under tolerance, which is not better than the last best.")
                            if noFeat_tolerance == maxFeatures:
                                print(f"[Fold: {oF} | Iter: {i+1} | FI | Traversal: {q+1}] -- Number of allowed features under tolerance is met. Exiting from further FI | Best Features remain: {best_features}")
                                exit_flag = 1
                                break
                            
                        if np.min(temp_error) < lowest_error:
                            lowest_error = np.min(temp_error)
                            best_features = copy.deepcopy(selected_features)
                            noFeat_tolerance = 0
                             
                        if verbose:
                            if len(specialist_features) != 0:
                                all_feat = list(specialist_features.columns) + selected_features
                                print(f"[Fold: {oF} | Iter: {i+1} | FI | Traversal: {q+1}] - Traversal over all features finished | Best Error ({metric}): {lowest_error:.4f} | Current Error ({metric}): {np.min(temp_error):.4f} | Selected Features: {all_feat}", flush=True)
                            else:
                                print(f"[Fold: {oF} | Iter: {i+1} | FI | Traversal: {q+1}] - Traversal over all features finished | Best Error ({metric}): {lowest_error:.4f} | Current Error ({metric}): {np.min(temp_error):.4f} | Selected Features: {selected_features}", flush=True)
                    elif np.min(temp_error) > lowest_error*(1+tolerance) or exit_flag == 1:
                        if verbose:
                            if len(specialist_features) != 0:
                                all_feat = list(specialist_features.columns) + best_features
                                print(f"[Fold: {oF} | Iter: {i+1} | FI | Traversal: {q+1}] No additional feature improves performance beyond tolerance | Best Features: {all_feat} | Starting BE..", flush=True)
                            else:
                                print(f"[Fold: {oF} | Iter: {i+1} | FI | Traversal: {q+1}] No additional feature improves performance beyond tolerance | Best Features: {best_features} | Starting BE..", flush=True)
                        flag_FI = 1
                        break
                else:
                    if np.max(temp_error) >= highest_accuracy*(1-tolerance) and exit_flag == 0:
                        selected_features.append(feature_df.columns[np.argmax(temp_error)])
                        
                        if np.max(temp_error) < highest_accuracy:
                            noFeat_tolerance += 1
                            print(f"[Fold: {oF} | Iter: {i+1} | FI | Traversal: {q+1}] -- {noFeat_tolerance} feature(s) allowed under tolerance, which is not better than the last best.")
                            if noFeat_tolerance == maxFeatures:
                                print(f"[Fold: {oF} | Iter: {i+1} | FI | Traversal: {q+1}] -- Number of allowed features under tolerance is met. Exiting from further FI | Best Features remain: {best_features}")
                                exit_flag = 1
                                break
                        
                        if np.max(temp_error) > highest_accuracy:
                            highest_accuracy = np.max(temp_error)
                            best_features = copy.deepcopy(selected_features)
                            noFeat_tolerance = 0
                            
                        if verbose:
                            if len(specialist_features) != 0:
                                all_feat = list(specialist_features.columns) + selected_features
                                print(f"[Fold: {oF} | Iter: {i+1} | FI | Traversal: {q+1}] - Traversal over all features finished | Best Prediction ({metric}): {highest_accuracy:.4f} | Currenct Prediction ({metric}): {np.max(temp_error):.4f} | Selected Features: {all_feat}", flush=True)
                            else:
                                print(f"[Fold: {oF} | Iter: {i+1} | FI | Traversal: {q+1}] - Traversal over all features finished | Best Prediction ({metric}): {highest_accuracy:.4f} | Currenct Prediction ({metric}): {np.max(temp_error):.4f} | Selected Features: {selected_features}", flush=True)
                    
                    elif np.max(temp_error) < highest_accuracy*(1-tolerance) or exit_flag == 1: 
                        if verbose:
                            if len(specialist_features) != 0:
                                all_feat = list(specialist_features.columns) + best_features
                                print(f"[Fold: {oF} | Iter: {i+1} | FI | Traversal: {q+1}] No additional feature improves performance beyond tolerance | Best Features: {all_feat} | Starting BE..", flush=True)
                            else:
                                print(f"[Fold: {oF} | Iter: {i+1} | FI | Traversal: {q+1}] No additional feature improves performance beyond tolerance | Best Features: {best_features} | Starting BE..", flush=True)
                        flag_FI = 1
                        break
            
            selected_features = copy.deepcopy(best_features)
            if len(selected_features) == 1:
                if verbose:
                    print(f"[Fold: {oF} | Iter: {i+1} | -- | Traversal: -] Since there is only one feature selected in FI, skipping BE and next iterations.", flush=True)
                break 
                
            # Backward Elimination
            #selected_features_ = copy.deepcopy(selected_features)
            
            for q in range(len(selected_features)):
                if verbose:
                    print(f"[Fold: {oF} | Iter: {i+1} | BE | Traversal: {q+1}] NOTE: You may see less number of features traversed over in BE, missing ones were under tolerance but not the best.", flush=True)
                temp_error = []
                for feature in selected_features:   #changed
                    # remove a feature from the selected features
                    temp_features = copy.deepcopy(selected_features)
                    if len(temp_features) == 1:
                        continue
                    temp_features.remove(feature)
                    inner_error = []

                    for inner_fold in _split(kf5, train_val_df, train_val_score_df):
                        training = train_val_df.iloc[inner_fold[0]]
                        validation = train_val_df.iloc[inner_fold[1]]

                        if len(specialist_features) != 0:
                            train_spec = train_specialist.iloc[inner_fold[0]]
                            valid_spec = train_specialist.iloc[inner_fold[1]]

                        # training
                        df_score = train_val_score_df.iloc[inner_fold[0]]
                        df_feature = training[temp_features]

                        # validation
                        df_val_score = train_val_score_df.iloc[inner_fold[1]]
                        df_val_feature = validation[temp_features]

                        has_spec = len(specialist_features) != 0
                        df_feature, df_score, df_val_feature, df_val_score = _prepare_fold(
                            df_feature, df_score, df_val_feature, df_val_score,
                            train_spec if has_spec else None, valid_spec if has_spec else None, balance, legacy_mode)

                        if model_name == 'consensus':
                            for one_model in model:
                                model_ = model[one_model]

                                # Train a Regressor with the selected features and predict
                                model_.fit(df_feature, df_score.values.ravel())
                                y_pred = model_.predict(df_val_feature)

                                # Calculate the mean absolute error for the validation set
                                inner_error.append(loss_estimation(metric, df_val_score, y_pred))
                        else:
                            # Train a Regressor with the selected features and predict
                            model.fit(df_feature, df_score.values.ravel())
                            y_pred = model.predict(df_val_feature)

                            # Calculate the mean absolute error for the validation set
                            inner_error.append(loss_estimation(metric, df_val_score, y_pred))

                    temp_error.append(np.mean(inner_error)) #newadd

                    if verbose:
                        if lower_better:
                            print(f"[Fold: {oF} | Iter: {i+1} | BE | Traversal: {q+1}] <- Feature Removed: {feature} | Error Found: {np.mean(inner_error)}", flush=True)
                        else:
                            print(f"[Fold: {oF} | Iter: {i+1} | BE | Traversal: {q+1}] <- Feature Removed: {feature} | Score Found: {np.mean(inner_error)}", flush=True)
            
                if len(temp_error) == 0:
                    # only one feature left: nothing to remove (this used to crash on np.max of an empty list)
                    flag_BE = 1
                    break
                if lower_better:
                    if np.min(temp_error) < lowest_error:
                        lowest_error = np.min(temp_error)                                           
                        selected_features.remove(selected_features[np.argmin(temp_error)])  #changed
                        if verbose:
                            if len(specialist_features) != 0:
                                all_feat = list(specialist_features.columns) + selected_features
                                print(f"[Fold: {oF} | Iter: {i+1} | BE | Traversal: {q+1}] - Traversal over all features finished | {metric}: {lowest_error:.4f} | Selected Features: {all_feat}", flush=True)
                            else:
                                print(f"[Fold: {oF} | Iter: {i+1} | BE | Traversal: {q+1}] - Traversal over all features finished | {metric}: {lowest_error:.4f} | Selected Features: {selected_features}", flush=True)
                    else:
                        flag_BE = 1
                        if verbose:
                            print(f"[Fold: {oF} | Iter: {i+1} | BE | Traversal: {q+1}] No removal of additional feature improves performance | Selected Features: {selected_features}", flush=True)
                        break
                else:
                    if np.max(temp_error) > highest_accuracy:
                        highest_accuracy = np.max(temp_error)
                        selected_features.remove(selected_features[np.argmax(temp_error)])  #changed
                        if verbose:
                            if len(specialist_features) != 0:
                                all_feat = list(specialist_features.columns) + selected_features
                                print(f"[Fold: {oF} | Iter: {i+1} | BE | Traversal: {q+1}] - Traversal over all features finished | {metric}: {highest_accuracy:.4f} | Selected Features: {all_feat}", flush=True)
                            else:
                                print(f"[Fold: {oF} | Iter: {i+1} | BE | Traversal: {q+1}] - Traversal over all features finished | {metric}: {highest_accuracy:.4f} | Selected Features: {selected_features}", flush=True)
                    else:
                        flag_BE = 1
                        if verbose:
                            print(f"[Fold: {oF} | Iter: {i+1} | BE | Traversal: {q+1}] No removal of additional feature improves performance | Selected Features: {selected_features}", flush=True)
                        break
            
            if flag_FI and flag_BE:
                if verbose:
                    print(f"[Fold: {oF} | Iter: {i+1} | -- | Traversal: -] Since no addition or removal of any features improves performance, skipping next iterations.", flush=True)
                break
            
            if i == 0:
                f_set_1 = copy.deepcopy(selected_features)
            else:
                f_set = copy.deepcopy(selected_features)
                if sorted(f_set_1) == sorted(f_set):
                    if verbose:
                        print(f"[Fold: {oF} | Iter: {i+1} | BE | Traversal: {q+1}] Selected features in this iteration did not change from the previous iteration. So quiting further iterations.", flush=True)
                    break
                else:
                    f_set_1 = f_set
                    
        # saving intermediate results: features selected in each outer fold
        if save_intermediate:
            if output_dir is not None:
                # Check if the directory exists or can be created
                if not os.path.exists(output_dir):
                    try:
                        os.makedirs(output_dir)
                    except OSError as e:
                        raise RuntimeError(f"Error creating directory '{output_dir}': {e}")

                # Check if the user has write permission to the directory
                if os.access(output_dir, os.W_OK):
                    # Directory exists and user has write permission
                    with open(os.path.join(output_dir, f"Selected_features_at_fold_{oF}.txt"), "w") as f:
                        f.write(f"{selected_features}")
                else:
                    raise PermissionError(f"You do not have write permission to directory '{output_dir}'")

        # saving features selected across all outer folds
        if oF == 1:
            frequency_of_features_selected_all_fold = [selected_features]
        else:
            frequency_of_features_selected_all_fold = frequency_of_features_selected_all_fold + [selected_features]
        #print(frequency_of_features_selected_all_fold)
    #feature_counts = Counter(frequency_of_features_selected_all_fold)
    #return feature_counts
    return frequency_of_features_selected_all_fold

def evaluate_features_across_folds(selectedFeatures, feature_df, score_df, nFold, shuffle_flag, random_seed, specialist_features, balance, model_name, model, metric, task_type, verbose=False, legacy_mode=False):
    """
    Evaluates each outer fold's selected features on all other (N-1) outer folds.
    For each fold i's features, evaluates on fold j's data using N inner folds.
    Returns the best fold's features along with performance metrics.
    
    selectedFeatures: list of lists, where each inner list contains features selected in one outer fold
    Returns: (best_features, best_fold_idx, all_fold_performances) where all_fold_performances is a list of dicts
             with keys: 'fold_idx', 'mean', 'std', 'features'
    """
    kf5 = _make_kfold(nFold, shuffle_flag, random_seed, task_type, legacy_mode)
    lower_better = _lower_is_better(metric, task_type, legacy_mode)
    
    # Get all outer fold splits
    outer_fold_splits = list(_split(kf5, feature_df, score_df))
    
    all_fold_performances = []
    
    if verbose:
        print(f"\n============================== Evaluating Features Across Folds =====================================\n")
        print(f"Evaluating {nFold} outer folds, each on {nFold-1} other folds with {nFold} inner folds each.\n")
    
    # For each outer fold i
    for fold_i_idx in range(nFold):
        selected_features_i = selectedFeatures[fold_i_idx]
        
        if verbose:
            print(f"\nEvaluating Fold {fold_i_idx + 1} features: {selected_features_i}")
        
        performance_list = []
        
        # For each other outer fold j (N-1 folds)
        for fold_j_idx in range(nFold):
            if fold_j_idx == fold_i_idx:
                continue  # Skip the same fold
            
            # Get fold j's data
            fold_j_train_indices = outer_fold_splits[fold_j_idx][0]
            fold_j_data = feature_df.iloc[fold_j_train_indices]
            fold_j_scores = score_df.iloc[fold_j_train_indices]
            
            if len(specialist_features) != 0:
                fold_j_specialist = specialist_features.iloc[fold_j_train_indices]
            
            # Split fold j's data into N inner folds
            kf5_inner = _make_kfold(nFold, shuffle_flag, random_seed, task_type, legacy_mode)
            
            for inner_fold in _split(kf5_inner, fold_j_data, fold_j_scores):
                inner_train_indices = inner_fold[0]
                inner_val_indices = inner_fold[1]
                
                # Training data for this inner fold
                inner_train_data = fold_j_data.iloc[inner_train_indices]
                inner_train_scores = fold_j_scores.iloc[inner_train_indices]
                
                # Validation data for this inner fold
                inner_val_data = fold_j_data.iloc[inner_val_indices]
                inner_val_scores = fold_j_scores.iloc[inner_val_indices]
                
                # Prepare features (selected_features_i from fold i)
                df_feature_train = inner_train_data[selected_features_i]
                df_feature_val = inner_val_data[selected_features_i]
                
                # Handle specialist features; balance the training part only (unless legacy_mode)
                has_spec = len(specialist_features) != 0
                df_feature_train, inner_train_scores, df_feature_val, inner_val_scores = _prepare_fold(
                    df_feature_train, inner_train_scores, df_feature_val, inner_val_scores,
                    fold_j_specialist.iloc[inner_train_indices] if has_spec else None,
                    fold_j_specialist.iloc[inner_val_indices] if has_spec else None, balance, legacy_mode)
                
                # Train and evaluate
                if model_name == 'consensus':
                    predictions = []
                    for one_model in model:
                        model_ = model[one_model]
                        model_.fit(df_feature_train, inner_train_scores.values.ravel())
                        y_pred = model_.predict(df_feature_val)
                        predictions.append(y_pred)
                    
                    if task_type == 'regression':
                        consensus_pred = [(a+b+c)/3 for a,b,c in zip(predictions[0], predictions[1], predictions[2])]
                    elif task_type == 'classification':
                        consensus_pred = _majority_vote(predictions)
                    
                    performance = loss_estimation(metric, inner_val_scores, consensus_pred)
                else:
                    model.fit(df_feature_train, inner_train_scores.values.ravel())
                    y_pred = model.predict(df_feature_val)
                    performance = loss_estimation(metric, inner_val_scores, y_pred)
                
                performance_list.append(performance)
        
        # Calculate mean and std for fold i
        mean_performance = np.mean(performance_list)
        std_performance = np.std(performance_list)
        
        all_fold_performances.append({
            'fold_idx': fold_i_idx,
            'mean': mean_performance,
            'std': std_performance,
            'features': selected_features_i.copy()
        })
        
        if verbose:
            print(f"  Fold {fold_i_idx + 1} mean {metric}: {mean_performance:.4f} (std: {std_performance:.4f})")
    
    # Select best fold based on the metric's direction
    if not lower_better:
        # Higher is better
        best_fold_info = max(all_fold_performances, key=lambda x: x['mean'])
        if verbose:
            print(f"\nBest fold: Fold {best_fold_info['fold_idx'] + 1} with mean {metric}: {best_fold_info['mean']:.4f} (std: {best_fold_info['std']:.4f})")
    else:  # regression
        # Lower is better
        best_fold_info = min(all_fold_performances, key=lambda x: x['mean'])
        if verbose:
            print(f"\nBest fold: Fold {best_fold_info['fold_idx'] + 1} with mean {metric}: {best_fold_info['mean']:.4f} (std: {best_fold_info['std']:.4f})")
    
    return best_fold_info['features'], best_fold_info['fold_idx'], all_fold_performances

def inference(final_features, nFold, feature_df, score_df, shuffle_flag, random_seed, specialist_features, balance, model_name, model, metric, task_type, probability, legacy_mode=False):
    kf5 = _make_kfold(nFold, shuffle_flag, random_seed, task_type, legacy_mode)
    valPerformanceByFold = []
    actual_score = []
    predicted_score = []
    subjects = []
    predicted_probs = []
    
    # Generating subject IDs (sub1, sub2, etc.)
    subject_ids = ['sub' + str(i+1) for i in range(len(feature_df))]
    
    for infer_fold in _split(kf5, feature_df, score_df):
        train_val_df = feature_df.iloc[infer_fold[0]]
        test_df = feature_df.iloc[infer_fold[1]]
        
        # Getting the subject IDs for the test set
        test_subjects = [subject_ids[i] for i in infer_fold[1]]
        
        if len(specialist_features) != 0:
            train_specialist = specialist_features.iloc[infer_fold[0]]
            test_specialist = specialist_features.iloc[infer_fold[1]]
        
        # Training
        df_s = score_df.iloc[infer_fold[0]]
        df_f = train_val_df[final_features]
        
        # Validation
        df_val_s = score_df.iloc[infer_fold[1]]
        df_val_f = test_df[final_features]
        
        if len(specialist_features) != 0:
            df_f = pd.concat([train_specialist, df_f], axis=1)
            df_val_f = pd.concat([test_specialist, df_val_f], axis=1)
        
        # FIBE <= 1.0 ignored `balance` at inference; now the training part is balanced as during selection
        if balance and not legacy_mode:
            df_f, df_s = balanceData(df_f, df_s)
        
        if model_name == 'consensus':
            predictions = []
            probabilities = []
            
            for one_model in model:
                model_ = model[one_model]
                
                # Fit data to a model with the selected features and predict
                model_.fit(df_f, df_s.values.ravel())
                y_pred = model_.predict(df_val_f)
                predictions.append(y_pred)
                
                if probability == True:
                    y_pred_proba = model_.predict_proba(df_val_f)
                    prob_class_1 = y_pred_proba[:, 1] # probability of class 1
                    probabilities.append(prob_class_1)
                    
            if probability == True:
                # Averaging the probabilities from the 3 models
                consensus_prob = [(a+b+c)/3 for a,b,c in zip(probabilities[0], probabilities[1], probabilities[2])]
                predicted_probs.append(consensus_prob)
            
            if task_type == 'regression':
                consensus_pred = [(a+b+c)/3 for a,b,c in zip(predictions[0], predictions[1], predictions[2])]
            elif task_type == 'classification':
                consensus_pred = _majority_vote(predictions)
                   
            # Calculating the performance for the validation set
            performance = loss_estimation(metric, df_val_s, consensus_pred)
                
            # Saving the actual, predicted scores, and subject IDs
            actual_score.append(df_val_s.values.ravel().tolist())
            predicted_score.append(consensus_pred)
            subjects.append(test_subjects)
            
            valPerformanceByFold.append(performance)
        else:
            # Fitting data to a model with the selected features and predict
            model.fit(df_f, df_s.values.ravel())
            y_pred = model.predict(df_val_f)
            
            if probability == True and task_type == 'classification':
                y_pred_proba = model.predict_proba(df_val_f)
                prob_class_1 = y_pred_proba[:, 1]  # probability of class 1
                predicted_probs.append(prob_class_1)
                
            # Calculating the performance for the validation set
            valPerformanceByFold.append(loss_estimation(metric, df_val_s, y_pred))
            actual_score.append(df_val_s.values.ravel().tolist())
            predicted_score.append(y_pred.tolist())
            subjects.append(test_subjects)
        
    # Flattening the lists of actual scores, predicted scores, and subject IDs
    actual = [item for sublist in actual_score for item in sublist]
    predicted = [round(item, 2) for sublist in predicted_score for item in sublist]
    subjects = [item for sublist in subjects for item in sublist]
    
    if probability == True:
        predicted_probs = [round(item, 2) for sublist in predicted_probs for item in sublist]
        return subjects, actual, [predicted]+[predicted_probs], valPerformanceByFold
    else:
        return subjects, actual, predicted, valPerformanceByFold

def inference_additional(final_features, feature_df, score_df, specialist_features, inference_data_df, inference_score_df, model_name, model, metric, task_type, probability, balance=False, legacy_mode=False):
    valPerformanceByFold = []
    actual_score = []
    predicted_score = []
    subjects = []
    predicted_probs = []
    
    probabilities = []
    # Training data: the whole discovery cohort with the selected features
    if len(specialist_features) != 0:
        df_val_f = pd.concat([specialist_features, feature_df[final_features]], axis=1)
    else:
        df_val_f = feature_df[final_features]
    train_scores = score_df
    if balance and not legacy_mode:
        df_val_f, train_scores = balanceData(df_val_f, score_df)
 
    specialist_features = pd.DataFrame(specialist_features)
    specialist_feature_names = list(specialist_features.columns)
    all_column_names = specialist_feature_names + final_features

    inference_data_df2 = inference_data_df[all_column_names].copy()

    # Extracting subject IDs (e.g., sub1, sub2, sub3,...)
    inference_subjects = ["sub" + str(i + 1) for i in range(len(inference_data_df))]
    
    if model_name == 'consensus':
        predictions = []
        for one_model in model:
            model_ = model[one_model]
            
            # Fit data to a model with the selected features and predict
            model_.fit(df_val_f, train_scores.values.ravel())
            y_pred = model_.predict(inference_data_df2)
            predictions.append(y_pred)
            
            if probability == True:
                y_pred_proba = model_.predict_proba(inference_data_df2)
                prob_class_1 = y_pred_proba[:, 1] # probability of class 1
                probabilities.append(prob_class_1)
        
        if probability == True:
            # Averaging the probabilities from the 3 models
            consensus_prob = [(a+b+c)/3 for a,b,c in zip(probabilities[0], probabilities[1], probabilities[2])]
            predicted_probs.append(consensus_prob)
        
        if task_type == 'regression':
            consensus_pred = [(a+b+c)/3 for a,b,c in zip(predictions[0],predictions[1],predictions[2])]
        elif task_type == 'classification':
            consensus_pred = _majority_vote(predictions)
        
        # Calculate the performance for the inference cohort (FIBE <= 1.0 referred to an undefined df_val_s here)
        performance = loss_estimation(metric, inference_score_df, consensus_pred)
            
        # Save the actual and prediction scores
        actual_score.append(inference_score_df.values.ravel().tolist())
        predicted_score.append(consensus_pred)
        subjects.append(inference_subjects)
        
        valPerformanceByFold.append(performance)
    else:
        # Fit data to a model with the selected features and predict
        model.fit(df_val_f, train_scores.values.ravel())
        y_pred = model.predict(inference_data_df2)
        
        if probability == True and task_type == 'classification':
            y_pred_proba = model.predict_proba(inference_data_df2)
            prob_class_1 = y_pred_proba[:, 1]  # probability of class 1
            predicted_probs.append(prob_class_1)
            
        # Calculate the mean absolute error for the validation set
        valPerformanceByFold.append(loss_estimation(metric, inference_score_df, y_pred))
        
        actual_score.append(inference_score_df.values.ravel().tolist())
        predicted_score.append(y_pred.tolist())
        subjects.append(inference_subjects)
        
    # Flatten the lists of actual scores, predicted scores, and subject IDs
    actual = [item for sublist in actual_score for item in sublist]
    predicted = [round(item, 2) for sublist in predicted_score for item in sublist]
    subjects = [item for sublist in subjects for item in sublist]

    if probability == True:
        predicted_probs = [round(item, 2) for sublist in predicted_probs for item in sublist]
        return subjects, actual, [predicted]+[predicted_probs], valPerformanceByFold
    else:
        return subjects, actual, predicted, valPerformanceByFold

        
def _majority_vote(predictions):
    """Majority vote over the consensus models' predictions (any class labels; same as before for 0/1)."""
    return [Counter(votes).most_common(1)[0][0] for votes in zip(*predictions)]


def _binary_counts(true_values, predicted_values):
    """tn, fp, fn, tp with the class labels of the whole target, so a fold that holds one class does not crash."""
    if _BINARY_LABELS is not None:
        labels = list(_BINARY_LABELS)
    else:
        labels = sorted(np.unique(np.concatenate([true_values, predicted_values])))
        if len(labels) == 1:
            labels = [0, 1] if labels[0] in (0, 1) else [labels[0], labels[0]]
    neg, pos = labels[0], labels[-1]
    t, p = true_values, predicted_values
    tp = np.sum((t == pos) & (p == pos)); fn = np.sum((t == pos) & (p != pos))
    tn = np.sum((t == neg) & (p == neg)); fp = np.sum((t == neg) & (p != neg))
    return tn, fp, fn, tp


def loss_estimation(metric, true_values, predicted_values):
    true_values = np.array(true_values).ravel()
    predicted_values = np.array(predicted_values).ravel()
        
    if metric == 'MAE':
        return mean_absolute_error(true_values, predicted_values)
    elif metric == 'MAPE':
        true_values_no_zero = np.where(true_values == 0, 1e-10, true_values)
        return np.mean(np.abs((true_values - predicted_values) / true_values_no_zero)) * 100
    elif metric == 'RMSE':
        return float(np.sqrt(mean_squared_error(true_values, predicted_values)))
    elif metric == 'Accuracy':
        return accuracy_score(true_values, predicted_values)
    elif metric == 'balanced_accuracy':
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')   # a validation fold holding one class: score = recall of that class
            return balanced_accuracy_score(true_values, predicted_values)
    elif metric == 'binaryROC':
        tn, fp, fn, tp = _binary_counts(true_values, predicted_values)
        epsilon = 1e-7
        sensitivity = round(tp / (tp + fn + epsilon), 2)
        specificity = round(tn / (tn + fp + epsilon), 2)
        return ((1-sensitivity) ** 2) + ((1-specificity) ** 2)
    elif metric == 'F1-score':
        tn, fp, fn, tp = _binary_counts(true_values, predicted_values)
        epsilon = 1e-7
        precision = tp / (tp + fp + epsilon)
        recall = tp / (tp + fn + epsilon)
        f1_score = 2 * (precision * recall) / (precision + recall + epsilon)
        return round(f1_score, 2)
    else:
        raise ValueError("Unknown metric")
    
def balanceData(data, target):
    # Concatenate them for easier manipulation
    df = pd.concat([target, data], axis=1)
    df.columns = ['groundTruth'] + list(data.columns)

    # Determine which class is the majority and which is the minority
    class_counts = df['groundTruth'].value_counts()
    majority_class = class_counts.idxmax()
    minority_class = class_counts.idxmin()

    # Separate majority and minority classes
    df_majority = df[df['groundTruth'] == majority_class]
    df_minority = df[df['groundTruth'] == minority_class]

    # Upsample minority class
    df_minority_upsampled = resample(df_minority, replace=True, n_samples=df_majority.shape[0], random_state=123) 

    # Combine majority class with upsampled minority class
    df_upsampled = pd.concat([df_majority, df_minority_upsampled])

    # Separate features and target from the balanced dataframe
    feature_balanced = df_upsampled.drop('groundTruth', axis=1)
    class_balanced = df_upsampled['groundTruth']
    
    return feature_balanced, class_balanced
