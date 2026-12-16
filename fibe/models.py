"""Model factory and prediction helpers.

A FIBE model is either one scikit-learn estimator or, for model_name='consensus', a dict of three estimators:
classification = random forest + Gaussian SVC + linear SVC (majority vote),
regression     = regression forest + Gaussian SVR + linear SVR (mean prediction).
Hyper-parameters are those of FIBE v1, so results stay comparable.
"""
import numpy as np
import sklearn
from sklearn.base import clone
from sklearn.ensemble import (AdaBoostClassifier, AdaBoostRegressor, RandomForestClassifier,
                              RandomForestRegressor)
from sklearn.svm import SVC, SVR

CLASSIFIERS = ('linearSVC', 'gaussianSVC', 'RandomForest', 'AdaBoostDT', 'AdaBoostSVC', 'consensus')
REGRESSORS = ('linearSVR', 'gaussianSVR', 'RegressionForest', 'AdaBoostDT', 'AdaBoostSVR', 'consensus')
CLASS_WEIGHT_MODELS = ('linearSVC', 'gaussianSVC', 'RandomForest', 'consensus')

_SK_MAJOR_MINOR = tuple(int(p) for p in sklearn.__version__.split('.')[:2])


def _adaboost(cls, base):
    # 'estimator' replaced 'base_estimator' in scikit-learn 1.2; AdaBoostClassifier's 'algorithm' was removed in 1.8
    if _SK_MAJOR_MINOR < (1, 2):
        kw = {'base_estimator': base}
    else:
        kw = {'estimator': base}
    if cls is AdaBoostClassifier and base is not None and _SK_MAJOR_MINOR < (1, 6):
        kw['algorithm'] = 'SAMME'
    return cls(n_estimators=50, learning_rate=1.0, random_state=42, **kw)


def default_model_name(task):
    return 'linearSVC' if task == 'classification' else 'linearSVR'


def make_model(task, model_name=None, class_weight=None):
    """Return an unfitted estimator, or a dict of three estimators for 'consensus'."""
    model_name = model_name or default_model_name(task)
    if task == 'regression':
        if model_name not in REGRESSORS:
            raise ValueError(f"model_name '{model_name}' is not a regression model; choose from {REGRESSORS}")
        if model_name == 'linearSVR':
            return SVR(kernel='linear', C=1.0, epsilon=0.2)
        if model_name == 'gaussianSVR':
            return SVR(kernel='rbf', C=1.0, gamma='scale')
        if model_name == 'RegressionForest':
            return RandomForestRegressor(n_estimators=100, random_state=42, max_depth=5)
        if model_name == 'AdaBoostDT':
            return _adaboost(AdaBoostRegressor, None)
        if model_name == 'AdaBoostSVR':
            return _adaboost(AdaBoostRegressor, SVR())
        return {"Regression Forest": RandomForestRegressor(n_estimators=100, random_state=42, max_depth=5),
                "Gaussian SVR": SVR(kernel='rbf', C=1.0, gamma='scale'),
                "Linear SVR": SVR(kernel='linear', C=1.0, epsilon=0.2)}

    if model_name not in CLASSIFIERS:
        raise ValueError(f"model_name '{model_name}' is not a classification model; choose from {CLASSIFIERS}")
    if class_weight is not None and model_name not in CLASS_WEIGHT_MODELS:
        raise ValueError(f"class_weight is not available for {model_name}; use balance=True (upsampling) instead")
    cw = {'class_weight': class_weight}
    if model_name == 'linearSVC':
        return SVC(kernel='linear', C=1.0, **cw)
    if model_name == 'gaussianSVC':
        return SVC(kernel='rbf', C=1.0, gamma='scale', **cw)
    if model_name == 'RandomForest':
        return RandomForestClassifier(n_estimators=100, random_state=42, max_depth=5, **cw)
    if model_name == 'AdaBoostDT':
        return _adaboost(AdaBoostClassifier, None)
    if model_name == 'AdaBoostSVC':
        return _adaboost(AdaBoostClassifier, SVC())
    return {"Random Forest": RandomForestClassifier(n_estimators=100, random_state=42, max_depth=5, **cw),
            "Gaussian SVC": SVC(kernel='rbf', C=1.0, gamma='scale', **cw),
            "Linear SVC": SVC(kernel='linear', C=1.0, **cw)}


def members(model):
    """The estimators of a model (one, or three for consensus)."""
    return list(model.values()) if isinstance(model, dict) else [model]


def _final_estimator(est):
    return est.steps[-1][1] if hasattr(est, 'steps') else est


def _probability_estimator(est):
    """An estimator with predict_proba. SVCs get Platt scaling (5-fold, as SVC(probability=True) does);
    from scikit-learn 1.9 this goes through CalibratedClassifierCV because SVC(probability=True) is deprecated."""
    final = _final_estimator(est)
    if not isinstance(final, SVC):
        return clone(est)
    if _SK_MAJOR_MINOR < (1, 9):
        e = clone(est)
        if hasattr(e, 'steps'):
            e.steps[-1][1].set_params(probability=True)
        else:
            e.set_params(probability=True)
        return e
    from sklearn.calibration import CalibratedClassifierCV
    if hasattr(est, 'steps'):
        e = clone(est)
        e.steps[-1] = (e.steps[-1][0], CalibratedClassifierCV(clone(final), method='sigmoid', cv=5, ensemble=False))
        return e
    return CalibratedClassifierCV(clone(est), method='sigmoid', cv=5, ensemble=False)


def _vote(preds):
    """Majority vote of the consensus members (0/1 targets: positive if at least 2 of 3 say so)."""
    P = np.vstack(preds)
    labels = np.unique(P)
    if set(labels.tolist()) <= {0, 1}:
        return (P.sum(axis=0) > P.shape[0] / 2).astype(int)
    out = []
    for col in P.T:
        vals, counts = np.unique(col, return_counts=True)
        out.append(vals[np.argmax(counts)])
    return np.array(out)


def fit_members(model, X_train, y_train, task, probability=False):
    """Fit every member of `model` (one estimator or the consensus three) on the training rows.
    Returns {'predict': [fitted estimators], 'proba': [fitted probability estimators] or None}."""
    fitted = {'predict': [], 'proba': [] if (probability and task == 'classification') else None}
    for est in members(model):
        fitted['predict'].append(clone(est).fit(X_train, y_train))
        if fitted['proba'] is not None:
            fitted['proba'].append(_probability_estimator(est).fit(X_train, y_train))
    return fitted


def predict_members(fitted, X, task):
    """Predictions (vote / mean for consensus) and mean probability of class 1 (or None)."""
    preds = [np.asarray(m.predict(X)) for m in fitted['predict']]
    if len(preds) == 1:
        pred = preds[0]
    elif task == 'regression':
        pred = np.mean(np.vstack(preds), axis=0)
    else:
        pred = _vote(preds)
    prob = None
    if fitted.get('proba'):
        prob = np.mean(np.vstack([m.predict_proba(X)[:, 1] for m in fitted['proba']]), axis=0)
    return pred, prob


def fit_predict(model, X_train, y_train, X_test, task, probability=False):
    """Fit on the training split and predict the test split.

    Returns (predictions, probabilities_of_positive_class or None). Consensus: majority vote (classification) or mean
    (regression); probabilities are averaged over the three members. Predictions never depend on `probability`.
    """
    return predict_members(fit_members(model, X_train, y_train, task, probability), X_test, task)
