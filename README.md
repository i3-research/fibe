# FIBE 2: Forward Inclusion Backward Elimination with stability-rank voting

Feature selection for small clinical and imaging datasets, for classification and regression. FIBE searches
feature lists by forward inclusion / backward elimination inside nested cross-validation, then combines the lists
of the outer folds into one small, stable feature set.

Code by Mohammad Arafat Hussain, Ankush Kesri and Yangming Ou, Boston Children's Hospital, Harvard Medical School.

**FIBE 2 replaces the voting step of FIBE 1.** The rules `strict`, `loose`, `weighted`, `union`, `conditional`,
`2-stage-*` and `best-fold` are gone; every run now ranks features by how consistently and how early the outer folds
select them, and keeps a ranked feature only if it improves out-of-fold performance. See
[What changed from FIBE 1](#11-what-changed-from-fibe-1) and `CHANGES.md`.

## Contents

1. [Install](#1-install)
2. [Quick start](#2-quick-start)
3. [How FIBE works](#3-how-fibe-works)
4. [`fibe()` parameters](#4-fibe-parameters)
5. [Results and saved files](#5-results-and-saved-files)
6. [Reusing a run: other feature sets, saved models, prediction](#6-reusing-a-run-other-feature-sets-saved-models-prediction)
7. [Data curation](#7-data-curation)
8. [Recommended workflow](#8-recommended-workflow)
9. [Command line](#9-command-line)
10. [Package layout](#10-package-layout)
11. [What changed from FIBE 1](#11-what-changed-from-fibe-1)
12. [Tests](#12-tests)
13. [Citation, contact, license](#13-citation-contact-license)

## 1. Install

Python 3.9 or newer. Dependencies: numpy, pandas, scikit-learn (openpyxl for Excel files).

**Any system**

```
git clone https://github.com/i3-research/fibe.git
cd fibe
pip install -e .
```

**Windows, local environment** (same as Meshlytics): run once from a Command Prompt or Anaconda Prompt

```
cd /d E:\Projects\FIBE\fibe
setup_env.bat
```

This creates `.venv\` in the folder and installs FIBE there. Afterwards `fibe.bat` runs the command line
(`fibe -h`), and Python scripts run with `.venv\Scripts\python.exe your_script.py`.

## 2. Quick start

```python
import pandas as pd
from fibe import fibe

df = pd.read_csv('cohort.csv')
X = df.drop(columns=['outcome'])      # numeric features; missing values are fine
y = df['outcome']                     # 0/1 (or two text labels), or a continuous score

res = fibe(X, y, task_type='classification', model_name='consensus', random_seed=1, output_dir='results/seed_001')

res.features        # final feature list
res.ranking         # every selected feature, ranked by stability
res.topk            # out-of-fold performance of the top 1, 2, 3, ... ranked features
res.performance     # mean and SD of balanced accuracy, accuracy, sensitivity, specificity
res.predictions     # out-of-fold prediction for every subject

res.compare({'top 3': res.ranking['feature'][:3].tolist(), 'final': res.selected})   # other sets, no rerun
res.fit_model().save('model.joblib')                                                  # model for new subjects
```

A raw table with text codes, 'unknown' entries or identifiers goes through `curate()` first (section 7).
Runnable examples on public scikit-learn data are in `examples/`.

## 3. How FIBE works

![How FIBE 2 works](docs/fibe_workflow.svg)

(The original FIBE 1 schematic of the nested folds is `docs/fibe_schematic.png`.)

The data are split into N outer folds (default 5). In each outer fold FIBE works on the training part only:

1. **Forward inclusion.** Starting from nothing (or from the fixed features), every remaining feature is tried;
   the one that gives the best inner N-fold cross-validated score is added. A feature that is not better than the
   best score so far, but within `tolerance` of it, may still be added, up to `maxFeatures` such features in a row.
2. **Backward elimination.** Each selected feature is removed in turn; a removal that improves the score is kept.
3. Steps 1 and 2 repeat up to `maxIter` times or until the list stops changing.

This gives N ordered feature lists, one per outer fold. Voting turns them into one set.

**Stability-rank score.** In a list of length L, the feature in position r (1 = first) scores (L - r + 1) / L;
a feature that the fold did not select scores 0. The score of a feature is the mean over the N lists, so it is
*how often* a feature is selected times *how early*. Example with three lists:

| Lists | A | B | C | D |
|---|---|---|---|---|
| [A B C D], [A C], [B A D] | (1 + 1 + 2/3)/3 = **0.889** | (3/4 + 0 + 1)/3 = **0.583** | (1/2 + 1/2 + 0)/3 = **0.333** | (1/4 + 0 + 1/3)/3 = **0.194** |

No threshold is involved. (FIBE 1 'weighted' voting used a threshold equal to the longest list, so one long fold
list changed which features passed, and every fold's first feature always passed.)

**Top-k table.** Each prefix of the ranking (top 1, top 2, ...) is refitted and scored on the run's own outer
folds, the same partitions FIBE reports performance on.

**Choosing k (`k_rule`).**

| Rule | Keeps |
|---|---|
| `forward` (default) | Walks down the ranking and adds a feature only if the set improves (classification: mean of accuracy and balanced accuracy; regression: MAE). Stops after `patience` (3) features in a row that do not help. Redundant features (e.g. Apgar 1 min once Apgar 5 min is in) are skipped. |
| `within` | Smallest k whose accuracy and balanced accuracy are both within `tol` (0.02) of the best k |
| `1se` | Smallest k within one standard error of the best k |
| `argmax` | k with the best score |
| `fixed` | `k` features, chosen by you |

The out-of-fold performance of the final set is computed on the same folds that selected it, so it is somewhat
optimistic. `fibe()` therefore also scores it on `eval_repeats` new partitions (default 1, seed `random_seed + 2000`)
and reports both in `summary.txt`. All rows were still used for selection, so for a paper use more repeats
(`res.evaluate_resampled(n_repeats=20)`) or a held-out set (section 8).

**Preprocessing without leakage.** Imputation (median for continuous, mode for binary features) and scaling
(standard, continuous features only) are fitted on the training rows of every split, at every level, and only
applied to the validation rows. Dropping features with too much missingness or a very rare binary value uses the
feature table only (never the outcome) and happens once, before any split.

### Why FIBE 2

In a 100-seed study on the lab's HIE cohort (429 infants, 37-50 candidate features, consensus model):

| | FIBE 1 weighted vote | FIBE 2 stability rank + forward |
|---|---|---|
| Stability of the final set over seeds (Nogueira Phi, 0-1) | 0.36-0.44 (98-100 different sets in 100 seeds) | 0.56-0.57 |
| Median number of features | 9 | 4 |
| Accuracy on fresh partitions | reference | within 0.003 |

For Bayley-III regression (cognitive / language / motor) the forward rule gave 6 / 7 / 5 features instead of
9 / 9 / 7, with stability 0.63 / 0.79 / 0.62 instead of 0.60 / 0.68 / 0.58 and equal or lower MAE.

## 4. `fibe()` parameters

`fibe(feature_df, score_df, **options)`. Only the data are required.

**Data**

| Option | Default | Meaning |
|---|---|---|
| `feature_df` | | DataFrame of numeric features, one row per subject (array + `feature_names` also work) |
| `score_df` | | Target: Series, one-column DataFrame, array or list. Rows with a missing target are left out |
| `fixed_features` | None | Feature names always in the model; FI/BE never adds or removes them |
| `preprocess` | `'default'` | `{'max_missing': 0.40, 'max_imbalance_ratio': 10, 'continuous_impute': 'median', 'scaling': 'standard'}`. A dict changes single keys; more keys: `drop_features`, `min_minority_count`, `add_indicator`, `binary_columns`. A rule set to None is off. `preprocess=None`: no preprocessing (complete data only) |

**Task and model**

| Option | Default | Meaning |
|---|---|---|
| `task_type` | from target | `'classification'` (target with 2 values) or `'regression'` |
| `model_name` | `linearSVC` / `linearSVR` | Classification: `linearSVC`, `gaussianSVC`, `RandomForest`, `AdaBoostDT`, `AdaBoostSVC`, `consensus` (random forest + Gaussian SVC + linear SVC, majority vote). Regression: `linearSVR`, `gaussianSVR`, `RegressionForest`, `AdaBoostDT`, `AdaBoostSVR`, `consensus` (mean of three) |
| `metric` | `balanced_accuracy` / `MAE` | Score FI/BE optimises. Classification: `balanced_accuracy`, `accuracy`, `f1`, `binaryROC`; regression: `MAE`, `MAPE` |
| `class_weight` | `'auto'` | `'balanced'` for SVC, random forest and consensus classification; None to switch off |
| `balance` | False | Upsample the minority class in every training split instead (validation rows never resampled) |
| `stratify` | True | Stratified folds (classification) |

**FI/BE search** (meaning as in FIBE 1)

| Option | Default | Meaning |
|---|---|---|
| `nFold` | 5 | Outer and inner folds |
| `maxIter` | 3 | Forward/backward rounds per outer fold |
| `tolerance` | 0.05 | Relative tolerance for adding a feature that is not better than the best so far |
| `maxFeatures` | 3 | How many such tolerated features in a row |
| `random_seed` | 99 | Sets every partition. Same seed, same data, same settings = same result |

**Voting**

| Option | Default | Meaning |
|---|---|---|
| `k_rule` | `'forward'` | `forward`, `within`, `1se`, `argmax`, `fixed` (section 3) |
| `k` | None | Number of features for `k_rule='fixed'` |
| `gain_metric` | `'mean'` / `'mae'` | Forward rule score: `mean` (of accuracy and balanced accuracy), `balanced_accuracy`, `accuracy`, `both`; regression `mae`, `mape`, `r` |
| `min_gain` | 0.0 | Gain a feature must exceed (or `'se'` = its fold-to-fold standard error) |
| `patience` | 3 | Stop after this many skipped features in a row |
| `max_features` | None | Upper limit on kept ranked features |
| `tol` | 0.02 | For `k_rule='within'` |

**Output**

| Option | Default | Meaning |
|---|---|---|
| `probability` | False | Add the predicted probability of class 1 to the predictions |
| `external_features`, `external_target` | None | External cohort: predicted by the final model fitted on all rows |
| `output_dir` | None | Save the run to this folder (section 5), with per-fold checkpoints |
| `resume` | True | Continue an interrupted run from its checkpoints in `output_dir` |
| `save_model` | True | Also save the final set fitted on all rows (`model_final.joblib`) |
| `save_data` | False | Also save the analysed table (`data_used.csv`) |
| `verbose` | 1 | 0 silent, 1 progress, 2 every FI/BE step |
| `log_console` | True | With `output_dir`: also copy everything printed to `fibe_console.log` |
| `eval_repeats` | 1 | Score the final set on this many new partitions that played no part in the selection (0 = off) |
| `eval_seed` | `random_seed + 2000` | Seed of the first new partition (then +1, +2, ...); saved with each result |

## 5. Results and saved files

`fibe()` returns a `FibeResult`:

| Attribute | Content |
|---|---|
| `features` | Final feature list (fixed features first); `selected` without the fixed features |
| `fold_lists` | The N ordered FI/BE lists |
| `search_trace` | Every candidate set the FI/BE search scored, in every outer fold: round, forward/backward step, candidate, inner-CV score, chosen or not, why the search stopped |
| `folds` | Outer test fold of every subject |
| `ranking` | rank, feature, n_lists_selected, selection_frequency, mean_norm_position, stability_score, positions |
| `topk` | k, features, added, mean_* and se_* of every metric for each top-k set |
| `topk_predictions` | Out-of-fold predictions of every top-k set (for ROC curves or calibration of any k later) |
| `forward_path` | Each forward-rule step: candidate, added / skipped, scores, gain |
| `k` | Number of ranked features kept |
| `performance` | {metric: {mean, sd}} of the final set over the outer folds |
| `fold_scores` | Per-fold metrics (`fibe_metric` = the metric FI/BE used) |
| `predictions` | subject, fold, actual, predicted (and probability) |
| `external` | Predictions and scores of the external cohort |
| `preprocessing_log` | Features dropped before selection and why; rows without a target; target coding |
| `run_info` | Start / end time, run time, package versions, data fingerprint, sizes, class counts, resumed folds |
| `settings` | Every setting used |

With `output_dir` (or `res.save(folder)`) everything is written to one folder, so nothing has to be recomputed
later:

| File | Content |
|---|---|
| `summary.txt` | Settings, k, final features, performance (selection folds and new partitions, with their seeds), run time |
| `fibe_console.log` | Everything printed during the run (appended if the folder is reused) |
| `resampled_performance.csv` | The final set on `eval_repeats` new partitions: one row per partition with its `seed` |
| `results.xlsx` | The main tables as sheets |
| `settings.json`, `run_info.json` | Every setting; versions, times, data fingerprint |
| `fold_lists.json`, `search_trace.csv`, `folds.csv` | FI/BE result, the full search history, fold of each subject |
| `ranking.csv`, `topk.csv`, `topk_predictions.csv`, `forward_path.csv` | Voting |
| `predictions.csv`, `fold_scores.csv`, `performance.csv`, `external_predictions.csv` | Final set |
| `preprocessing_log.json` | Dropped features and why, rows without a target, target coding |
| `model_final.joblib`, `model_final_card.txt` | Final set fitted on all rows, ready for prediction (`save_model=False` to skip) |
| `checkpoints/fold_k.json` | Each outer fold as soon as it finishes (list + its search trace) |
| `data_used.csv` | Only with `save_data=True`: the analysed table (after the drop rules, before imputation). Off by default because it holds patient data; the fingerprint in `run_info.json` identifies the table instead |

**Long runs are resumable.** The FI/BE search is the slow part (one consensus seed on 429 subjects x 50
features takes about 50 minutes). Each outer fold is checkpointed when it finishes; if the run stops (cluster time
limit, closed laptop), starting the same call again with the same `output_dir` skips the finished folds. A
checkpoint is reused only when the data fingerprint and every setting that affects the search are identical;
otherwise that fold is searched again. `resume=False` (`--no-resume`) ignores checkpoints.

## 6. Reusing a run: other feature sets, saved models, prediction

None of the following repeats the FI/BE search. They work on a result in memory, or on a saved run read back with
`load_run(folder, X, y)` (the same table it was made with; a different table is reported through the fingerprint).
`load_run(folder)` without data still gives every saved table.

```python
from fibe import load_run, load_model

res = load_run('results/seed_001', X, y)

# 1. other feature sets, on the run's own outer folds
res.evaluate(['mri_score', 'sarnat_discharge'])                 # dict: mean / sd / per-fold metrics, predictions
res.compare({'final': res.selected,
             'top 4': res.ranking['feature'][:4].tolist(),
             'paper model': ['mri_score', 'sarnat_discharge', 'apgar5', 'antepartum_haemorrhage']},
            n_repeats=20)                                        # + mean / sd on 20 new partitions

# 2. a less optimistic estimate: new partitions that played no part in the selection
per_partition, summary = res.evaluate_resampled(n_repeats=20)    # default: the final set

# 3. a model for prediction, fitted on all rows (any feature set)
model = res.fit_model(res.ranking['feature'][:4].tolist(), note='4-feature MSDD model')
model.save('msdd_4.joblib')                                      # + msdd_4_card.txt

# 4. later, anywhere
m = load_model('msdd_4.joblib')
m.predict(new_patients)                     # predicted (original labels), probability, warnings
m.predict(new_patients, threshold=0.35)     # your own operating point on the probability
```

What a saved model contains: the fitted estimators together with their imputation and scaling values (new subjects
are processed exactly like the training cohort), the feature list, training ranges, target coding, the
cross-validated performance of that feature set, the package versions and the date. `predict()` checks that the
columns are there, fills missing values with the training medians / modes, and flags values outside the training
range in a `warnings` column. `load_model()` warns when the installed scikit-learn differs from the one used for
training (refit with `fit_model` / `fibe fit-model` in that case). Open only model files you trust: like any pickle
file, a `.joblib` file can run code when loaded.

For SVM-based models the predicted class comes from the SVM decision and the probability from a separately
calibrated copy (Platt scaling), so near 0.5 the two can disagree; pass `threshold=` to classify by probability.

Pooled runs have the same methods: `pooled.fit_model()`, `pooled.evaluate_resampled()`, and `pooled.save()`
also writes `model_pooled.joblib`.

## 7. Data curation

`curate()` turns a raw feature table into numeric features and reports every decision. It never sees the outcome
and does not impute (FIBE imputes inside each training split).

```python
from fibe import curate

cur = curate(raw.drop(columns=['outcome']), drop_features=['studyID', 'lengthOfStay'], keep=['mriScore'])
print(cur.summary())
cur.report          # one row per input column: kind, missing fraction, minority count, action, reason, mapping
cur.save('curated') # curated_data.csv, curated_report.csv / .xlsx, curated_mappings.csv
X = cur.data
```

| Step | Rule (default) |
|---|---|
| Missing values | Text such as `unknown`, `NA`, `n/a`, `null`, `missing`, `?`, empty (not `none`, which is often an answer), and spreadsheet errors (`#DIV/0!`, `#N/A`, `#VALUE!`, `inf`) -> missing (`missing_values=`) |
| Listed / protected | `drop_features` and names matching `drop_patterns` (regular expressions, e.g. `'^20-'` for every follow-up form) are dropped; `keep` columns are never dropped |
| Constant | One recorded value -> dropped |
| Missingness | Missing fraction > `max_missing` (0.40) -> dropped; checked again after numbers are read |
| Numbers | A column is numeric if at least 90 % of its values read as numbers (`numeric_share`); the rest become missing and are listed in `warning`. Decimal commas (`2,35`; `decimal='auto'`), one common unit (`12.1 mm`, `3200 g`; single letters such as the A of `1A` are codes, not units) and censored values (`<0.1`: the limit by default, `censored='missing'` to set them missing) are handled. Two numbers in one value (`120/80`, `2-3`) are dropped as `unreadable_numbers` with the advice to split them. Numeric columns are kept as they are, however many distinct values they have (imaging exports with many decimals are safe), and ordinal scores keep their order |
| Missing-value codes | `numeric_missing_codes=[-999]` sets them to missing. Without it, -999, -99, -9, 999, 9999 that lie clearly apart from a column's other values are reported in `warning` |
| Yes/no | yes/true -> 1, no/false -> 0 |
| Text categories | 2 categories: most common -> 0, other -> 1. More: if the labels carry an order it is used - a leading number (`0 < 1A < 1B < 2A < 2B < 3`), a word and a number or Roman numeral (`Grade 1..3`, `Stage I..IV`, `I/II/III`), or a known scale (none < mild < moderate < severe, low < medium < high, never ... always, strongly disagree ... strongly agree, poor ... excellent); otherwise codes by frequency with a warning (give the order with `category_maps`, e.g. education) or one 0/1 column each (`encoding='onehot'`). For unordered categories, if the two most common hold >= 80 % the rest become 'Other' (`rare_category_share`, the FIBE 1 rule), and levels recorded fewer than 5 times (`min_level_count`) are pooled into 'Other' (or set to missing when too few to pool). Ordered labels are never pooled. Every pooling is listed in `warning` |
| Combined sources | `combine_columns={'chorio': ['histologic', 'clinical']}` takes, row by row, the first recorded value in that order (e.g. histologic where examined, else clinical); the sources are dropped as `combined` and the report counts the values from each |
| Duplicates | A column identical to an earlier kept one (the same variable on two forms) -> dropped, `duplicate` |
| Unusable text | Only text columns: `unreadable_numbers` (mixed units such as mm and cm, ambiguous `1,234`), `date` (incl. year-month such as `2012-08`), `free_text` (more than `max_categories` = 30 values, mostly all different: IDs, notes), `many_categories` (more than 30 repeating levels, e.g. sites; `keep=[...]` codes them anyway) -> dropped with that reason |
| Rare binary | Majority/minority >= `max_imbalance_ratio` (10), or minority < `min_minority_count` -> dropped |
| Report-only checks | `warning`: values set to missing, possible missing-value codes, infinite values, columns that look like ID numbers (all different whole numbers in a narrow range such as 1001-1429, or with a name such as `randomNumber`; voxel counts are not flagged), whole-number site / group codes (`center` = 1..21), text categories coded by frequency. `correlated_with`: pairs with \|Spearman rho\| >= 0.9 (up to 5000 columns) |
| Name keywords | Off by default. `drop_keywords=fibe.curation.ID_DATE_KEYWORDS` drops names containing id, mrn, note(s), comment(s), description, date, timestamp as whole words |
| Imputation | Off. `impute=True` fills with whole-table median/mode, only for use outside FIBE |

`cur.summary()` lists every dropped column with its reason and every warning to check by hand.

**Curate the coding, let `fibe()` apply the drop rules.** The missingness and rare-value rules depend on which
rows are analysed (e.g. only infants with an MRI and an outcome). Either curate those rows, or run
`curate(..., max_missing=None, max_imbalance_ratio=None)` (command line: `--coding-only`) and leave the rules to
`fibe()`, which applies them to the rows it analyses. Curation cannot know when a variable was measured: outcome
and post-outcome variables must be removed by name (`drop_features`, `drop_patterns`).

Tested on a raw clinical export of 532 subjects and 6,119 columns (25 s): of 49 variables that had been coded by
hand for a published analysis, 43 were coded identically (44 with `combine_columns` for a variable recorded in two
places); the others were text categories whose order or grouping is a clinical decision (education levels, race
groups, delivery mode as emergent caesarean yes/no), which is what `category_maps` is for. To keep the rules from
being fitted to that one export they were also checked on 14 public clinical datasets of other kinds (breast
cancer, lupus, lung cancer, transplant, environmental lab values, registries); every case found there is now a test
(`tests/test_fibe.py`).
`fibe()` itself also sets infinite values to missing and warns about ID-like columns when it is given a table
directly.

Changes from the FIBE 1 `data_curation()` (which `fibe(data_cleaning=True)` called):

* imputation moved into the folds (FIBE 1 imputed the whole table before cross-validation: leakage);
* numeric columns are no longer recoded (FIBE 1 renumbered e.g. Sarnat 1/2/3 by frequency, losing the order);
* name keywords match whole words and are opt-in (FIBE 1 matched substrings: 'id' hit 'fluid' and 'acidosis',
  'day' hit 'enteralFeedStartDay');
* the input table is not modified; every decision is in one report; 'unknown' matching ignores case and spaces;
* a list of extra keywords works (FIBE 1 appended the list as one item);
* one stray value such as `#DIV/0!` or 'see note' no longer turns a numeric column into text that is then dropped,
  and decimal commas, units and `<0.1` values are read; numeric columns are never dropped for having many
  distinct values;
* text columns that cannot be used get a specific reason (date, free text, many categories, unreadable numbers),
  and missing-value codes, infinite values and ID-like numbers are flagged.

## 8. Recommended workflow

For small or imbalanced data (e.g. 50-100 outcome events), one partition is not enough: weak features change from
seed to seed because of the limited number of events.

1. **Curate** the raw table (`curate()`), drop outcome-related and subjective variables by hand
   (`drop_features`), and optionally set aside a stratified 20 % hold-out before any selection.
2. **Run 3-5 seeds**, e.g. `model_name='consensus'`, class weights, balanced accuracy, stratified folds
   (the defaults apart from the model). Seeds are independent jobs, so they can run in parallel on a cluster.
3. **Pool** the runs: `pool_runs(runs)` ranks all 3-5 x N fold lists together and averages the top-k table
   over every run's folds.
4. **Choose k**: the forward rule's choice, or your own written criterion applied to `pooled.topk` (decide the
   criterion before looking, e.g. "smallest k within 0.5 balanced-accuracy points of the best").
5. **Report** the final set on the hold-out or on new repeated partitions, and choose the operating point
   (class weights move the decision threshold: more sensitivity or more accuracy) separately from selection.

```python
from fibe import fibe, pool_runs

runs = [fibe(X, y, model_name='consensus', random_seed=s, output_dir=f'results/seed_{s:03d}') for s in (1, 2, 3)]
pooled = pool_runs(runs)
print(pooled.summary())
pooled.topk[['k', 'added', 'mean_balanced_accuracy', 'mean_accuracy', 'sd_between_runs_balanced_accuracy']]
pooled.save('results/pooled')
```

Runs saved earlier (e.g. on a cluster) are reloaded with `load_run(folder, X, y)` and pooled the same way.

Run time grows with features x folds x inner folds x models. One consensus seed on 429 subjects x 50 features
takes about 50 minutes on one core; a linear SVM about 5 minutes.

## 9. Command line

```
fibe -h                     (Windows with setup_env.bat)   or   python -m fibe -h
```

| Command | Purpose | Output |
|---|---|---|
| `curate` | Code and screen a raw table; `-t` sets the outcome column aside (never used) | `curated_data.csv`, `curated_data_with_target.csv`, `curated_report.xlsx` |
| `run` | FIBE for one or more `--seeds`; several seeds are pooled | one folder per seed (`seed_001`, ...) and `pooled\` |
| `pool` | Pool run folders saved earlier | `pooled_ranking.csv`, `pooled_topk.csv`, `pooled_summary.txt`, `model_pooled.joblib` |
| `evaluate` | Score top-k sets or your own list of a saved run (optionally on new partitions) | comparison table (`-o file.csv`) |
| `fit-model` | Fit a prediction model on all rows with any feature set of a saved run | `model.joblib` + card |
| `predict` | Predict new subjects with a saved model | `predictions.csv` |

```
fibe curate -d raw.xlsx -t outcome --drop studyID lengthOfStay -o curated
fibe run -d curated\curated_data_with_target.csv -t outcome --model consensus --seeds 1 2 3 -o results
fibe run -d data.csv -t bayley_cog --task regression --model consensus --seeds 1 -o bayley_cog
fibe pool -d data.csv -t outcome results\seed_* -o results\pooled
fibe evaluate -r results\seed_001 -d data.csv -t outcome --k 2 3 4 5 --features mri sarnat apgar5 --new-partitions 20 -o compare.csv
fibe fit-model -r results\seed_001 -d data.csv -t outcome --k 4 -o msdd_4.joblib
fibe predict -m msdd_4.joblib -d new_patients.csv --index-col studyID -o predictions.csv
```

An interrupted `run` is continued by repeating the same command (checkpoints in each run folder).

Main `run` options: `--task`, `--model`, `--metric`, `--seeds`, `--fixed`, `--drop`, `--max-missing`
(-1 = off), `--max-imbalance` (-1 = off), `--balance`, `--no-class-weight`, `--k-rule`, `--k`, `--probability`,
`--external`, `--index-col`, `--no-resume`, `--save-data`, `--no-model`, `-o`.

## 10. Package layout

![FIBE 2 modules](docs/fibe_modules.svg)

| Module | Role |
|---|---|
| `core.py` | `fibe()`, `FibeResult`, data preparation, checkpoints, saving, `load_run()` |
| `curation.py` | `curate()` and the target-free drop rules |
| `preprocessing.py` | `FoldPreprocessor`: imputation and scaling fitted per training split |
| `models.py` | Model factory (SVM, random forest, AdaBoost, consensus); fit / predict / probabilities |
| `selection.py` | Outer and inner folds, the FI/BE search, the search trace |
| `voting.py` | Stability-rank ranking, forward rule and other k rules |
| `evaluation.py` | Scoring feature sets on a run's folds, new partitions, external cohorts |
| `pooling.py` | `pool_runs()` for several seeds |
| `model.py` | `FibeModel`: fitted model for prediction, save / load |
| `metrics.py` | Metrics |
| `cli.py` | Command line |

The diagrams are drawn by the scripts in `docs/figure_source/`.

## 11. What changed from FIBE 1

| FIBE 1 | FIBE 2 |
|---|---|
| `voting_strictness` = strict, loose, weighted (default), union, conditional, 2-stage-*, best-fold | One method: stability-rank ranking + `k_rule` (forward by default). `legacy_weighted_vote()` is kept for comparisons |
| `data_cleaning=True` imputed the whole table before cross-validation | `curate()` without imputation; in-fold imputation and scaling by default |
| No scaling for SVMs (MinMaxScaler imported but unused) | Standard scaling inside every training split |
| KFold, seed fixed at 99 | Stratified folds by default; `random_seed` option |
| Default metric accuracy | Balanced accuracy (classification), with class weights |
| Returned a 6-item tuple | Returns `FibeResult`; `res.as_v1_tuple()` for old scripts |
| `inference_data_df`, `inference_score_df` | `external_features`, `external_target` |

Bugs fixed (all listed in `CHANGES.md`): validation folds were upsampled with `balance=True`; `best-fold`
crashed; `binaryROC` was maximised though lower is better; F1 and binaryROC crashed on single-class folds;
two-stage results changed between Python sessions; the external-cohort code used undefined variables and added
fixed features twice; backward elimination could crash when it reached a single feature.

With the same settings FIBE 2 gives exactly the results of the development version used for the HIE study
(`tests/test_reference.py`).

## 12. Tests

```
python -m pytest tests -q          or          python tests/test_fibe.py  and  python tests/test_reference.py
```

`test_reference.py` checks that FIBE 2 reproduces the development version exactly; `test_fibe.py` covers
curation, voting, preprocessing, saving and resuming, models and prediction.

## 13. Citation, contact, license

If you use FIBE, please cite:

```
Forward Inclusion Backward Elimination (FIBE) feature selection, version 2.
M. A. Hussain, A. Kesri, Y. Ou. Boston Children's Hospital / Harvard Medical School, 2023-2026.
https://github.com/i3-research/fibe
```

Contact: Yangming Ou, PhD (Yangming.Ou@childrens.harvard.edu); Mohammad Arafat Hussain, PhD
(Mohammad.Hussain@childrens.harvard.edu); Ankush Kesri (Ankush.Kesri@childrens.harvard.edu).

MIT License, see `LICENSE`.
