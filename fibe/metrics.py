"""Performance metrics used by FIBE.

`score()` returns one number for the metric that drives forward inclusion / backward elimination.
`summary_metrics()` returns the full set reported per fold (classification: balanced accuracy, accuracy,
sensitivity, specificity; regression: MAE, MAPE, RMSE, Pearson r).
"""
import numpy as np
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, mean_absolute_error

CLASSIFICATION_METRICS = ('balanced_accuracy', 'accuracy', 'f1', 'binaryROC')
REGRESSION_METRICS = ('MAE', 'MAPE')

# Accepted spellings from FIBE v1
METRIC_ALIASES = {'Accuracy': 'accuracy', 'F1-score': 'f1', 'balanced-accuracy': 'balanced_accuracy',
                  'mae': 'MAE', 'mape': 'MAPE', 'BA': 'balanced_accuracy'}

# Metrics where a lower value is better (binaryROC is a squared distance to the perfect classifier)
LOWER_IS_BETTER = ('MAE', 'MAPE', 'binaryROC', 'mae', 'mape', 'rmse')


def normalise_metric(metric, task):
    """Default metric per task and v1 spellings mapped to v2 names; raises for a metric of the wrong task."""
    if metric is None:
        return 'balanced_accuracy' if task == 'classification' else 'MAE'
    metric = METRIC_ALIASES.get(metric, metric)
    allowed = CLASSIFICATION_METRICS if task == 'classification' else REGRESSION_METRICS
    if metric not in allowed:
        raise ValueError(f"metric '{metric}' is not available for {task}; choose from {allowed}")
    return metric


def binary_confusion(y_true, y_pred):
    """2x2 confusion counts (tn, fp, fn, tp), also when a fold holds a single class.
    Labels are [0, 1] for 0/1 targets, otherwise the two observed labels (the larger one is 'positive')."""
    labels = np.union1d(np.ravel(y_true), np.ravel(y_pred))
    if set(labels.tolist()) <= {0, 1}:
        labels = [0, 1]
    elif len(labels) != 2:
        raise ValueError(f"f1 / binaryROC / sensitivity need a binary target; found labels {labels.tolist()}")
    return confusion_matrix(np.ravel(y_true), np.ravel(y_pred), labels=list(labels)).ravel()


def score(metric, y_true, y_pred):
    """Value of `metric` for one validation split (higher is better except MAE, MAPE and binaryROC)."""
    y_true = np.asarray(y_true).ravel()
    y_pred = np.asarray(y_pred).ravel()
    if metric == 'MAE':
        return mean_absolute_error(y_true, y_pred)
    if metric == 'MAPE':
        nz = np.where(y_true == 0, 1e-10, y_true)
        return np.mean(np.abs((y_true - y_pred) / nz)) * 100
    if metric == 'accuracy':
        return accuracy_score(y_true, y_pred)
    if metric == 'balanced_accuracy':
        return balanced_accuracy_score(y_true, y_pred)
    if metric == 'binaryROC':
        tn, fp, fn, tp = binary_confusion(y_true, y_pred)
        eps = 1e-7
        sens = round(tp / (tp + fn + eps), 2)
        spec = round(tn / (tn + fp + eps), 2)
        return (1 - sens) ** 2 + (1 - spec) ** 2
    if metric == 'f1':
        tn, fp, fn, tp = binary_confusion(y_true, y_pred)
        eps = 1e-7
        precision = tp / (tp + fp + eps)
        recall = tp / (tp + fn + eps)
        return round(2 * precision * recall / (precision + recall + eps), 2)
    raise ValueError(f"unknown metric '{metric}'")


def classification_summary(y_true, y_pred):
    y_true = np.asarray(y_true).ravel()
    y_pred = np.asarray(y_pred).ravel()
    if len(np.union1d(y_true, y_pred)) > 2:   # multi-class: no sensitivity / specificity
        return {'balanced_accuracy': balanced_accuracy_score(y_true, y_pred), 'accuracy': accuracy_score(y_true, y_pred)}
    tn, fp, fn, tp = binary_confusion(y_true, y_pred)
    return {
        'balanced_accuracy': balanced_accuracy_score(y_true, y_pred) if len(np.unique(y_true)) > 1 else np.nan,
        'accuracy': accuracy_score(y_true, y_pred),
        'sensitivity': tp / (tp + fn) if (tp + fn) else np.nan,
        'specificity': tn / (tn + fp) if (tn + fp) else np.nan,
    }


def regression_summary(y_true, y_pred):
    yt = np.asarray(y_true, float).ravel()
    yp = np.asarray(y_pred, float).ravel()
    nz = np.where(yt == 0, 1e-10, yt)
    r = np.corrcoef(yt, yp)[0, 1] if len(yt) > 2 and np.std(yt) > 0 and np.std(yp) > 0 else np.nan
    return {'mae': float(mean_absolute_error(yt, yp)), 'mape': float(np.mean(np.abs((yt - yp) / nz)) * 100),
            'rmse': float(np.sqrt(np.mean((yt - yp) ** 2))), 'r': float(r)}


def summary_metrics(task, y_true, y_pred):
    return regression_summary(y_true, y_pred) if task == 'regression' else classification_summary(y_true, y_pred)
