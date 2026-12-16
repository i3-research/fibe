# FIBE: Forward Inclusion Backward Elimination feature selection (version 1.1)

Feature selection for small clinical and imaging datasets, for classification and regression. FIBE runs
forward inclusion / backward elimination (FI/BE) inside nested cross-validation and combines the feature lists of
the outer folds by voting.

**Version 1.1 is the maintenance release of the original FIBE.** It keeps the algorithm and all nine voting methods.
It fixes the known errors and adds the following:
- data curation and in-fold imputation from FIBE 2
- a full run log
- saved models
- reported performance on reshuffled folds

`legacy_mode=True` reproduces FIBE 1.0 exactly. FIBE 2, with stability-rank voting, is on the
[`fibe-v2`](https://github.com/i3-research/fibe/tree/fibe-v2) branch.

<!-- Zenodo DOI badge: add here after the first GitHub release has been archived by Zenodo -->

![FIBE Algorithm Schematic](figure/figure_v2.png?raw=true "FIBE Algorithm")

*Nested cross-validation in FIBE. The data are split into N outer folds. In each outer iteration, FI/BE runs with
N inner folds on the feature-selection part and returns one selected feature set. Voting combines the N sets into
the final feature set, which is then validated across the folds.*

## Contents

1. [What's new in 1.1](#1-whats-new-in-11)
2. [Install](#2-install)
3. [Quick start](#3-quick-start)
4. [How FIBE 1.1 works](#4-how-fibe-11-works)
5. [Voting methods](#5-voting-methods)
6. [Parameters](#6-parameters)
7. [Returned values and saved files](#7-returned-values-and-saved-files)
8. [Predicting new subjects](#8-predicting-new-subjects)
9. [Reproducing FIBE 1.0 results](#9-reproducing-fibe-10-results)
10. [FIBE 1.1 and FIBE 2](#10-fibe-11-and-fibe-2)
11. [Examples and tests](#11-examples-and-tests)
12. [Citation, contact, license](#12-citation-contact-license)

## 1. What's new in 1.1

| Area | FIBE 1.0 | FIBE 1.1 |
|---|---|---|
| Class balancing (`balance=True`) | training **and validation** folds resampled | training folds only |
| Classification folds | plain K-fold | stratified (same class ratio in every fold) |
| Missing values, scaling | imputed on the whole table before CV (`data_cleaning`); SVM inputs not scaled | median / mode imputation and scaling of continuous features **inside each training fold** |
| Data curation | `data_curation()` | FIBE 2 `curate()` with a report of every decision; outcome never used |
| `binaryROC` | maximised (wrong direction) | minimised |
| Metrics | Accuracy, F1, binaryROC; MAE, MAPE | + `balanced_accuracy`, + `RMSE`; all metrics reported in the log |
| Reported performance | on the folds that selected the features | on a reshuffled partition (`eval_seed`), seed logged |
| Record of the run | printed output | `fibe_run_log.txt/.json`, `fibe_console.log`, `predictions.csv`, `fold_scores.csv` |
| Final model | not saved | `model_final.joblib` + model card; `load_model().predict()` |
| Crashes fixed | | `best-fold`, single-class folds (F1/binaryROC), additional cohort with consensus or strict/loose voting, empty vote, BE down to one feature, `AdaBoostSVC` on scikit-learn ≥ 1.6, Series targets |

The full list is in [CHANGELOG.md](CHANGELOG.md). The original code is tagged `v1.0`.

## 2. Install

```bash
git clone https://github.com/i3-research/fibe.git
cd fibe
pip install -r requirements.txt      # numpy, pandas, scikit-learn (openpyxl optional)
```

Run your scripts from the repository folder, or add it to `PYTHONPATH`. Tested with Python 3.13, numpy 2.5,
pandas 3.0 and scikit-learn 1.9; scikit-learn ≥ 1.0 is required.

## 3. Quick start

```python
import pandas as pd
from fibe_functions import fibe
from fibe_model import load_model

data = pd.read_csv('my_cohort.csv')
y = data.pop('outcome')                      # 0/1 outcome
X = data.drop(columns=['studyID'])

final_features, subjects, actual, predicted, fold_scores, weights = fibe(
    X, y,
    task_type='classification',
    metric='balanced_accuracy',              # recommended for imbalanced outcomes
    data_cleaning=True,                      # code text / categories, drop unusable features (report saved)
    probability=True,                        # also return probabilities of class 1
    output_dir='results/run_01')             # log, predictions, curation report and model go here

print(final_features)

# later: predict new subjects from their raw columns
model = load_model('results/run_01/model_final.joblib')
model.predict(new_patients)                  # predicted, probability, warnings
```

Open `results/run_01/fibe_run_log.txt` for the full record of the run.

## 4. How FIBE 1.1 works

![How FIBE 1.1 works](docs/fibe_workflow.svg)

1. **Curation (optional, `data_cleaning=True`).** Text, yes/no answers and categories are coded as numbers, and
   ordered labels keep their order. Features with more than 40 % missing values, binary features with a
   majority:minority ratio of 10 or more, and constant, date, free-text and duplicate columns are dropped. The
   outcome is never used. Every decision is written to `curation_report.csv`.
2. **In-fold preprocessing.** Each model is a pipeline: missing values are filled with the training-fold median
   (continuous) or mode (binary), then continuous features are standardised. These values are learned again on
   every training split, so no information leaks from the rows a model is tested on.
3. **Nested cross-validation** (figure at the top). In each of the N outer folds, FI/BE runs with N inner folds on
   the training part:
   - **Forward inclusion** adds the feature that most improves the inner-CV score. A feature within `tolerance`
     of the best score can still be added, up to `maxFeatures` in a row.
   - **Backward elimination** removes a feature when that improves the score.
   - The two steps alternate for up to `maxIter` rounds.
   - Each outer fold gives one ordered feature list.
4. **Voting** combines the N lists into the final set (next section). Fixed features are always added in front.
5. **Reported performance.** The final set is refitted and scored on a new partition of the data (`eval_seed`,
   default `random_seed + 2000`), not on the folds that chose it. The scores reported are:
   - classification: accuracy, balanced accuracy, sensitivity, specificity, PPV, NPV, F1 and AUROC
   - regression: MAE, RMSE and MAPE
6. **Saving.** The run log, predictions and fold scores are written to `output_dir`. The final set is fitted on all
   rows and saved as `model_final.joblib`.

All rows were used to choose the features, so the reported scores are still somewhat optimistic. Confirm a model on
an external cohort (`inference_data_df`) before relying on it.

## 5. Voting methods

![FIBE voting methods](docs/fibe_voting.svg)

| `voting_strictness` | Final feature set |
|---|---|
| `'weighted'` (default) | Each feature gets `Km − position` from every list that contains it, where `Km` is the length of the longest list. It is kept if its summed weight is ≥ `Km`, or if it was chosen in ≥ 0.6 N folds. |
| `'strict'` | Features chosen in ≥ 0.6 N folds |
| `'loose'` | Features chosen in ≥ 0.4 N folds |
| `'union'` | Every feature any fold chose, most frequent first |
| `'conditional'` | Strict, if it keeps at least 2/3 of the mean list length. Otherwise loose, or union if loose keeps ≤ 2 features and the mean list length is > 4. |
| `'best-fold'` | Each fold's list is scored with N-fold CV on each of the other N − 1 outer folds; the list with the best mean score is kept |
| `'2-stage-selection-with-union'` | FI/BE runs again on the union of the stage-1 lists with new folds (`random_seed + 1000`); the union of the stage-2 lists is kept |
| `'2-stage-selection-with-weighted-voting'` | As above; weighted vote over all 2N lists of both stages |
| `'2-stage-selection-with-stage2-weighted-voting'` | As above; weighted vote over the N stage-2 lists |

Because the weighted threshold equals the longest list, one long fold list raises the bar for every feature. A
fold's first feature always gets weight `Km`, so it always passes. `Notes on weighted voting.txt` has more detail.

## 6. Parameters

`fibe(feature_df, score_df, ...)`. Every argument after the first two is optional.

**Data**

| Parameter | Default | Description |
|---|---|---|
| `feature_df` | (required) | Features: DataFrame, NumPy array or list of rows (rows = subjects) |
| `score_df` | (required) | Outcome: Series, one-column DataFrame, array or list. Rows with a missing outcome are left out. |
| `columns_names` | None | Feature names when `feature_df` is an array or list |
| `fixed_features` | None | Features always in the model, which FI/BE never adds or removes: a list of names in `feature_df`, or a separate DataFrame |
| `data_cleaning` | False | Curate the raw table first (section 4, step 1). With `legacy_mode=True`, the 1.0 `data_curation()` runs instead. |
| `curation_options` | None | Extra arguments for `curate()`, e.g. `{'drop_features': ['studyID'], 'max_missing': 0.3, 'category_maps': {...}, 'combine_columns': {...}}`. See `fibe_curation.curate`. |
| `preprocess_options` | None | In-fold preprocessing: `'continuous_impute'` (`'median'` / `'mean'`), `'scaling'` (`'standard'` / `'minmax'` / None), `'add_indicator'` (missing-value indicators) |

**Task and model**

| Parameter | Default | Description |
|---|---|---|
| `task_type` | `'regression'` | `'regression'` or `'classification'` |
| `model_name` | linear SVM | Regression: `'linearSVR'`, `'gaussianSVR'`, `'RegressionForest'`, `'AdaBoostDT'`, `'AdaBoostSVR'`, `'consensus'`. Classification: `'linearSVC'`, `'gaussianSVC'`, `'RandomForest'`, `'AdaBoostDT'`, `'AdaBoostSVC'`, `'consensus'`. Consensus combines the linear SVM, Gaussian SVM and random forest. |
| `metric` | `'Accuracy'` / `'MAE'` | Score optimised by FI/BE. Classification: `'Accuracy'`, `'balanced_accuracy'`, `'F1-score'` (higher is better), `'binaryROC'` (lower is better). Regression: `'MAE'`, `'MAPE'`, `'RMSE'` (lower is better). |
| `balance` | False | Binary classification: upsample the minority class in every training fold |
| `probability` | False | Classification: also return the probability of class 1 |

**FI/BE search and voting**

| Parameter | Default | Description |
|---|---|---|
| `voting_strictness` | `'weighted'` | One of the nine methods in section 5 |
| `nFold` | 5 | Outer and inner folds |
| `maxIter` | 3 | FI/BE rounds per outer fold |
| `tolerance` | 0.05 | Relative score tolerance for forward inclusion |
| `maxFeatures` | 3 | Features that may be added in a row within the tolerance |

**Seeds and reproducibility**

| Parameter | Default | Description |
|---|---|---|
| `random_seed` | 99 | Folds used for selection; stage 2 of the 2-stage methods uses `random_seed + 1000` |
| `eval_seed` | `random_seed + 2000` | Folds on which the final set's performance is reported |
| `legacy_mode` | False | Reproduce FIBE 1.0 exactly (section 9) |

**Output**

| Parameter | Default | Description |
|---|---|---|
| `output_dir` | None | Folder for all files; None = `./fibe_runs/run_<date_time>/` |
| `save_log` | True | Write `fibe_run_log.txt` / `.json`, `predictions.csv`, `fold_scores.csv` |
| `log_console` | True | Also save everything printed to `fibe_console.log` |
| `save_model` | True | Fit the final set on all rows and save `model_final.joblib` + `model_final_card.txt` |
| `save_intermediate` | False | Also save the intermediate FI/BE results of every fold |
| `inference_data_df`, `inference_score_df` | None | Additional (external) cohort, predicted by the final set fitted on all rows; coded with the same curation mappings |
| `verbose` | True | Print FI/BE progress |

## 7. Returned values and saved files

`fibe()` returns `final_features, subjectList, actualScore, predictedScore, validationPerformance, dfw`:

| Value | Content |
|---|---|
| `final_features` | Final feature list (fixed features first) |
| `subjectList` | Subject IDs (`sub1`, `sub2`, ... = row order) in the order of the predictions |
| `actualScore` | Actual outcome of each subject; the last element holds the additional cohort, if given |
| `predictedScore` | Out-of-fold predictions; `[predicted, probabilities]` with `probability=True`. The last element holds the additional cohort. |
| `validationPerformance` | `metric` of the final set in each of the `eval_seed` folds (+ the additional cohort) |
| `dfw` | Feature weights (weighted, union); `[stage 1, stage 2]` for the 2-stage methods; else None |

Files in `output_dir`:

| File | Content |
|---|---|
| `fibe_run_log.txt` | Readable record of the run. It holds:<br>• FIBE and package versions, start and end time<br>• data size, class counts and data fingerprint<br>• every parameter, with defaults filled in, and all seeds<br>• every fold's feature list, vote counts and weights<br>• the final features and all metrics |
| `fibe_run_log.json` | The same, machine-readable |
| `fibe_console.log` | Everything printed during the run |
| `predictions.csv` | subject, row, fold, actual, predicted (and probability) |
| `fold_scores.csv` | Every metric of the final set in each fold |
| `curation_report.csv`, `curation_mappings.csv`, `curation_data.csv` | With `data_cleaning=True`: one row per input column with the action and reason, the code of every label, the coded table |
| `model_final.joblib`, `model_final_card.txt` | Final model and its card (features, training ranges, CV performance, seeds, versions) |

## 8. Predicting new subjects

```python
from fibe_model import load_model

m = load_model('results/run_01/model_final.joblib')
print(m.card())
pred = m.predict(new_df)                   # columns: predicted, probability (classification), warnings
pred = m.predict(new_df, threshold=0.35)   # classify by your own probability cut-off
```

When the model was trained with `data_cleaning=True`, `new_df` can hold the raw columns: they are coded with the
training cohort's mappings. Missing values are filled with the training medians / modes. Values outside the training
range are flagged in `warnings`. The model holds no patient rows. Open only model files you trust: like any pickle
file, a `.joblib` file can run code when loaded.

## 9. Reproducing FIBE 1.0 results

`legacy_mode=True` switches every 1.0 behaviour back on:
- unstratified folds
- validation folds balanced when `balance=True`
- no in-fold imputation or scaling
- `binaryROC` maximised
- performance reported on the selection folds
- the 1.0 `data_curation()`

With the same data and settings, it returns exactly what FIBE 1.0 returned (checked by `tests/compare_v1.py`). The
crash fixes, the run log and the saved model still apply. The original code is tagged `v1.0`.

## 10. FIBE 1.1 and FIBE 2

| | FIBE 1.1 (this branch) | FIBE 2 (`fibe-v2` branch) |
|---|---|---|
| Voting | 9 methods; weighted by default | Stability-rank ranking + top-k table + `k_rule` |
| Stability across seeds | weighted vote often changes with the seed | designed for stable sets; `pool_runs()` pools several seeds |
| Curation and in-fold preprocessing | same code as FIBE 2 | `curate()`, `FoldPreprocessor` |
| Reported performance | one reshuffled partition (`eval_seed`) | `eval_repeats` new partitions (default 1) + `evaluate_resampled()` |
| Saved model, run log | yes | yes, plus search trace, checkpoints, `load_run()`, command line |
| Use it for | reproducing or extending 1.0 analyses | new analyses |

## 11. Examples and tests

`main.py` runs classification and regression examples on scikit-learn datasets. They cover fixed features,
balancing and several voting methods.

| Command | Checks |
|---|---|
| `python tests/smoke_test.py` | Every voting method, metric and model option on synthetic data |
| `python tests/test_curation.py` | Curation of a messy raw table; in-fold imputation; additional cohort coded like the training data |
| `python tests/test_model.py` | The saved model reproduces `fibe()`'s own predictions from raw columns; files written |
| `python tests/check_eval_seed.py` | Selection unchanged by `eval_seed`; reported folds differ |
| `python tests/compare_v1.py <v1.0 checkout> .` | `legacy_mode=True` gives exactly the FIBE 1.0 results |

The diagrams are drawn by the scripts in `docs/figure_source/`.

## 12. Citation, contact, license

If you use this software, please cite:

```
Forward Inclusion Backward Elimination (FIBE) Algorithm, version 1.1.
Copyright (c) Yangming Ou, Boston Children's Hospital / Harvard Medical School, 2023-2026.
https://github.com/i3-research/fibe
```

<!-- Add the Zenodo DOI here once the release is archived -->

Contact:
- Prof. Yangming Ou, PhD (Yangming.Ou@childrens.harvard.edu)
- Mohammad Arafat Hussain, PhD (Mohammad.Hussain@childrens.harvard.edu)

See the copyright notice in the source code files for licensing information.
