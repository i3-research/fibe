# Changes

## 2.0.1 (December 2026)

* `fibe()` scores the final set on new partitions that played no part in the selection. `eval_repeats` defaults to 1 (0 = off), and `eval_seed` defaults to `random_seed + 2000`, the same as FIBE 1.1. The result is `resampled_performance` / `resampled_performance.csv`, one row per partition with its seed. `summary.txt` shows it next to the selection-fold performance, and `load_run()` reads it back. Selection is unchanged: `tests/test_reference.py` still matches the development version exactly.
* `fibe_console.log` in `output_dir` keeps everything printed during the run (`log_console=True`; `--no-console-log`).
* Command line: `--eval-repeats`, `--eval-seed`, `--no-console-log`.

## 2.0.0 (December 2026)

FIBE 2 is a restructured release of the development version used for the HIE outcome study (lab dev branch,
October-November 2026). With the same settings it reproduces that version exactly (`tests/test_reference.py`).
The full per-change record of the development work (C00-C29, with how each change was checked) is kept in the
lab's development repository (`dev_notes/CHANGELOG.md`).

### Voting: one method instead of nine

Removed: `voting_strictness` = `strict`, `loose`, `weighted`, `union`, `conditional`,
`2-stage-selection-with-union`, `2-stage-selection-with-weighted-voting`,
`2-stage-selection-with-stage2-weighted-voting`, `best-fold`.

Added: stability-rank ranking (frequency x normalised position over the fold lists) + top-k table on the run's
own outer folds + `k_rule` (`forward` default, `within`, `1se`, `argmax`, `fixed`). `pool_runs()` pools several
seeds. `legacy_weighted_vote()` reproduces FIBE 1 'weighted' for comparisons only.

Reasons (100-seed studies, HIE cohort): the weighted vote returned a different set in 98-100 of 100 seeds;
its threshold equals the longest fold list, so one long list changes the result, and every fold's first feature
always passes. Count votes (strict / loose) depend on N and discard order; union grows with N; two-stage and
best-fold re-use the same rows for selection and choice.

### Preprocessing and curation

* `data_cleaning=True` / `data_curation()` replaced by `curate()` (separate step, full report) and the
  `preprocess` option of `fibe()`.
* Imputation (median / mode) and scaling (standard, continuous features only) are fitted inside every training
  split. FIBE 1 imputed the whole table before cross-validation and did not scale SVM inputs.
* Target-free drop rules before selection: missingness > 40 %, binary majority/minority >= 10 (FIBE 1
  data_curation thresholds), listed features. Fixed features are never dropped.
* Rows without a target are left out (never imputed). Two text labels are coded 0/1 (logged).
* `curate()`: numeric (ordinal) columns are no longer renumbered; keyword dropping matches whole words and is off
  by default; the input is not modified; yes/no and 'unknown' handling ignore case and spaces; free-text columns
  are dropped by content (many distinct values); optional one-hot coding; correlated pairs reported.
* Messy exports: a column is numeric when >= 90 % of values are numbers (stray text and spreadsheet errors become
  missing and are reported), decimal commas, a common unit and censored values ('<0.1') are read; numeric columns
  are never dropped for having many distinct values. Specific drop reasons for unusable text (date, free text,
  many categories, unreadable numbers). Warnings for missing-value codes (-999 ...), infinite values and ID-like
  number columns; `numeric_missing_codes`, `decimal`, `censored` options (also on the command line).
* `fibe()` sets infinite values to missing and warns about ID-like columns.
* After a test on the raw HIE export (532 x 6,119): letter-suffixed codes ('1A', '2B') are categories, not
  numbers with a unit (the MRI NRN pattern had been dropped); labels that start with a number keep their order;
  year-month dates are recognised; exact duplicate columns are dropped; rare text levels (< 5) become missing;
  `drop_patterns` (regex) and `--coding-only`; warnings for frequency-coded text categories, ID columns named
  like IDs, and whole-number site / group codes.
* Checked on 14 public clinical datasets (lifelines) so that the rules do not fit one export: ordered labels are
  recognised (Roman numerals, 'Grade 1', 'Stage IV', none < mild < moderate < severe and other known scales) and
  never pooled; year-month dates are dates, not two numbers; a column that is mostly dates is a date column;
  values with two numbers ('120/80') get their own reason; censored values default to the limit
  (`censored='limit'`), so heavily censored lab values are no longer dropped as missing; rare levels are pooled
  into 'Other' instead of set to missing; every pooling is reported; 'none' is no longer a missing-value token; the
  ID warning needs a dense range counting up with the rows (or an ID-like name), so measurements such as
  gestational age in days are not flagged; more site / device words ('inst', 'batch', 'scanner', ...).
* `combine_columns`: a column from several sources in priority order (e.g. histologic chorioamnionitis, else
  clinical, as agreed in the group; reproduces the lab's coding for all 429 infants).

### Defaults

| Setting | FIBE 1 | FIBE 2 |
|---|---|---|
| classification metric | Accuracy | balanced_accuracy |
| class weights | none | 'balanced' (SVC, random forest, consensus) |
| folds | KFold | StratifiedKFold (classification) |
| task when not given | regression | classification if the target has two values |
| preprocessing | none | in-fold impute + scale, drop rules 0.40 / 10 |

FI/BE search settings (`nFold` 5, `maxIter` 3, `tolerance` 0.05, `maxFeatures` 3) and the model
hyper-parameters are unchanged; `random_seed` still defaults to 99.

### Bugs fixed (FIBE 1, commit cb7cf74f)

* `balance=True` upsampled validation folds too; now training splits only, also in the final model.
* `best-fold` crashed (its evaluation call had been lost).
* `binaryROC` is a distance to the perfect classifier but was maximised; now minimised.
* F1-score and binaryROC crashed on folds with a single class.
* Two-stage voting gave different results between Python sessions (set order).
* External-cohort inference: undefined variables in the consensus path, `union` passed the wrong list,
  fixed features were added twice, strict/loose iterated a Counter as lists.
* Backward elimination could crash with an empty candidate list after removing down to one feature.
* `balance=True` with a named target column crashed.
* `probability=True` failed for random forest / AdaBoost. SVC probabilities now use 5-fold Platt scaling through
  `CalibratedClassifierCV` on scikit-learn >= 1.9 (`SVC(probability=True)` is deprecated there); predicted
  classes never depend on `probability`.
* AdaBoost works on current scikit-learn (`algorithm` argument removed in 1.8).

### Saving, resuming and reuse

* Each outer fold is checkpointed as it finishes (`<output_dir>/checkpoints`); rerunning the same call continues
  an interrupted run. Checkpoints are only reused for the same data (SHA-256 fingerprint) and search settings.
* Everything is saved: settings, run info (versions, times, fingerprint, class counts), fold lists, the full FI/BE
  search trace, fold of every subject, ranking, top-k table and the out-of-fold predictions of every top-k set,
  forward path, final predictions and scores, preprocessing log, and the final model. `save_data=True` adds the
  analysed table.
* `load_run(folder)` reads every saved table back; `load_run(folder, X, y)` also allows re-scoring, refitting and
  pooling, and warns when the table differs from the one the run was made with.
* `evaluate()`, `compare()` and `evaluate_resampled()` (new partitions) score other feature sets without rerunning.
* `fit_model()` fits any feature set on all rows; `FibeModel.save()` / `load_model()` / `predict()` with
  in-model imputation and scaling, out-of-range warnings, target labels, probability threshold and a model card.
* Command line: `evaluate`, `fit-model`, `predict`; `run --no-resume --save-data --no-model`.
* Diagrams: `docs/fibe_workflow.svg`, `docs/fibe_modules.svg` (sources in `docs/figure_source`).

### Interface

* Returns a `FibeResult` (features, fold_lists, ranking, topk, forward_path, performance, predictions, ...)
  instead of a 6-item tuple; `as_v1_tuple()` for old scripts. `save()` / `load_run()`.
* Renamed: `inference_data_df` -> `external_features`, `inference_score_df` -> `external_target`
  (old names still accepted with a warning).
* Removed arguments raise an error that says what replaces them: `voting_strictness`, `voting_options`,
  `data_cleaning`, `columns_names` (pass a DataFrame or `feature_names`), `save_intermediate` (`output_dir`),
  `scale` (part of `preprocess`).
* Package layout (`fibe/`), command line (`python -m fibe`, `fibe.bat`), `setup_env.bat`, tests, examples.
* `fibe_mlp.py` and `fibe_training_only.py` of FIBE 1 are not part of FIBE 2.

### Known limitation, unchanged for reproducibility

Within one outer fold, a feature removed by backward elimination can in principle return when the next forward
round adds nothing, because the forward step restores its best list from before elimination. It did not occur in
80 test fold searches; it is kept as is so that results match the published analyses.

## 1.x

FIBE 1 by Mohammad Arafat Hussain and Yangming Ou (2023-2025), data curation by Ankush Kesri (2024):
https://github.com/i3-research/fibe, commit cb7cf74f.
