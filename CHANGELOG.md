# Changelog

## 1.1.0 (2026-12) — legacy maintenance release
The algorithm and all voting methods are unchanged. `legacy_mode=True` reproduces 1.0 exactly (checked with `tests/compare_v1.py`).

### Correctness fixes (on by default; off with `legacy_mode=True`)
- `balanceData` was applied to validation folds as well as training folds during selection and best-fold evaluation. Upsampled validation folds inflate and distort the scores. Now only training folds are balanced.
- Classification uses `StratifiedKFold` (outer, inner and inference folds), so every fold keeps the class ratio.
- Every model is wrapped in `Pipeline(StandardScaler, model)`, fitted inside each training fold. SVMs are scale-sensitive, and `MinMaxScaler` was imported but never used. Tree models are unaffected.
- `binaryROC` (distance from the ideal ROC corner) was maximised because direction was set by task type. Now the metric's own direction is used everywhere (FI/BE and best-fold).
- `inference()` and `inference_additional()` ignored `balance=True`. The training part is now balanced as during selection.

### Crash fixes
- `'best-fold'` voting crashed (`final_features` undefined): the call to `evaluate_features_across_folds` had been dropped.
- F1-score and binaryROC crashed when a fold held one class. Class labels now come from the whole target.
- `inference_additional` consensus path used undefined `df_val_s` and `probabilities`.
- With an additional inference cohort, strict/loose/conditional voting iterated over a `Counter` of names (so over characters). The conditional-union branch passed `final_features` instead of `union_list`. Fixed features were prepended twice for weighted/union/2-stage/best-fold.
- An empty vote set (possible with strict/loose/conditional) crashed inference. It now falls back to the most frequently selected feature(s), with a warning that is written to the log.
- Backward elimination crashed (`np.max` of an empty list) once a list was reduced to one feature.
- Forward inclusion could re-add an already selected feature once all candidates were in the list.
- `AdaBoostSVC` crashed on scikit-learn ≥ 1.6 (`algorithm=` removed).
- `score_df.nunique()[0]` crashed when the target was a pandas Series. Series targets are now accepted.
- `SVC(probability=True)` is deprecated in scikit-learn 1.9. It is replaced by `CalibratedClassifierCV(SVC(), ensemble=False)` there. `RandomForest` with `probability=True` now works.
- Consensus majority vote works for any pair of class labels, not only 0/1.

### Data curation (FIBE 2)
- `data_cleaning=True` now runs `curate()` from FIBE 2.0.0 (`fibe_curation.py`, copied unchanged). Its rules use the feature table only, never the outcome. It codes text as numbers: yes/no, 'unknown' tokens, ordered labels kept in order, rare levels pooled. It reads messy numbers (decimal commas, units, '<0.1'). It drops features with > 40% missing values, binary features with majority/minority >= 10 (the 1.0 thresholds), and constant, date, free-text and duplicate columns. Every decision is saved to `curation_report.csv`, `curation_mappings.csv` and `curation_data.csv`, and summarised in the run log. Fixed features named in `fixed_features` are never dropped. Options are passed through `curation_options`.
- No imputation on the whole table any more. `FoldPreprocessor` from FIBE 2 (`fibe_preprocessing.py`) sits in front of every model. It fills missing values with the training-fold median (continuous) or mode (binary) and standardises continuous features only, so 0/1 flags stay 0/1. It is learned on each training split. This replaces the plain StandardScaler of the first 1.1 draft. Options are passed through `preprocess_options`.
- The additional inference cohort is coded with the discovery cohort's mappings (`apply_curation`). Unseen labels go to 'Other' where the discovery coding pooled levels, otherwise to missing.
- Rows without an outcome value are left out (logged). Infinite values become missing. Non-numeric features without `data_cleaning` give a clear error.
- `legacy_mode=True` keeps the 1.0 `data_curation()`. Two crashes in its log writer are fixed: continuous imputations were logged with 3 fields instead of 4, and there was no CSV fallback without openpyxl. The curated data are unchanged.

### Reported performance on a reshuffled partition
- The final feature set is now scored on folds reshuffled with `eval_seed` (default `random_seed + 2000`), not on the outer folds that selected it. This applies to `validationPerformance`, the predictions and the run-log metrics. `eval_seed`, `random_seed` and the stage-2 seed are all written to the run log. Selection itself is unchanged. With `legacy_mode=True` the selection folds are reused, as in 1.0.

### Saved model and run files
- `save_model=True` (default) fits the final feature set on all rows and saves `model_final.joblib` and `model_final_card.txt`. The card lists the features, training ranges, cross-validated performance, seeds and versions. `fibe_model.load_model(path).predict(new_df)` takes raw columns when `data_cleaning=True` was used and codes them with the stored mappings. Missing values are filled with the training medians / modes, and out-of-range values are flagged. Probabilities are returned, and `threshold=` classifies by your own cut-off. On test data the saved model gives exactly the predictions `fibe()` made for the additional cohort (`tests/test_model.py`).
- `predictions.csv` (subject, row, fold, actual, predicted, probability) and `fold_scores.csv` (all metrics per fold) are written with the run log. The log now also lists the folder's files and a data fingerprint (SHA-256 of features and outcome).

### Documentation
- README rewritten: contents list, install, quick start, how 1.1 works, voting methods with a worked example, parameter tables, returned values and saved files, prediction, reproducing 1.0, and 1.1 compared with FIBE 2. The original schematic `figure/figure_v2.png` stays at the top.
- New diagrams `docs/fibe_workflow.svg` and `docs/fibe_voting.svg`, drawn by the scripts in `docs/figure_source/`. The voting example is computed with the package's own rules.

### Repeatability
- 2-stage selection used `list(set(...))`, whose order changes between Python sessions (string hash seed) and changes stage-2 results. It is now order-preserving.
- New `random_seed` argument (default 99, as before).

### Additions
- `metric='balanced_accuracy'` (aliases `'Balanced Accuracy'`, `'BA'`) and `metric='RMSE'`.
- Run log (`save_log=True` by default): `fibe_run_log.txt` and `fibe_run_log.json` record all parameters (defaults filled in), package versions, data shape and class counts, every fold's feature list (both stages), vote counts, feature weights, voting notes, final features, per-fold scores and pooled out-of-fold metrics (accuracy, balanced accuracy, sensitivity, specificity, PPV, NPV, F1, AUROC; MAE, RMSE, MAPE). `fibe_console.log` copies the console output.

### Housekeeping
- `main.py`: `load_boston` (removed in scikit-learn 1.2) replaced by `load_diabetes`; invalid `voting_strictness='both'` replaced.
- `requirements.txt` listed an unrelated environment (torch 1.4, monai, an IQ_prediction git package). Now numpy, pandas, scikit-learn.
- Removed `fibe_function_backup.py`, `__pycache__/` and `.ipynb_checkpoints/`; added `.gitignore`.
- Not changed in this release: `fibe_training_only.py` and `fibe_mlp.py` (older variants, still carry the 1.0 issues).

### Known limitations (unchanged)
- Reshuffling the reporting folds does not remove selection optimism: every row was used to choose the features. On pure-noise data (8 seeds, true balanced accuracy 0.5) the reported balanced accuracy averaged 0.541 on the selection folds and 0.564 on reshuffled folds. An unbiased estimate needs nested evaluation, where features are selected without the rows they are scored on.
- Ties in forward inclusion/backward elimination are broken by column order. Ties are common with Accuracy on small folds.
