"""docs/fibe_modules.svg: the modules of the fibe package and how they connect."""
import sys

from svgkit import SVG

W, H = 1040, 780
s = SVG(W, H)
s.text(30, 38, 'FIBE 2 package: modules and how they connect', size=22, bold=True, color='#222')
s.text(30, 60, 'Arrows point from a module to the modules it calls. Grey boxes are files on disk.', size=12.5,
       color='#555')

# ---- entry points
s.box(30, 82, 470, 78, 'plain', 'Python: from fibe import ...', [
    '`curate  fibe  pool_runs  load_run  load_model`',
    'result.evaluate / compare / evaluate_resampled / fit_model'], size=12)
s.box(540, 82, 470, 78, 'plain', 'Command line: python -m fibe  (fibe.bat)', [
    '`curate  run  pool  evaluate  fit-model  predict`', 'cli.py: reads .csv / .xlsx, calls the same functions'], size=12)
s.arrow(775, 160, 600, 196)
s.arrow(400, 160, 470, 196)

# ---- middle row
s.box(30, 196, 230, 128, 'prep', 'curation.py', [
    'curate(): raw table -> numbers', 'drop rules + per-column report', 'apply_drop_rules() (used by core)',
    'never sees the outcome'], size=12)
s.box(290, 196, 460, 128, 'search', 'core.py', [
    'fibe(): checks settings, prepares data, runs the steps below', 'FibeResult: tables + evaluate / compare / fit_model / save',
    'checkpoints per outer fold (resume), data fingerprint', 'load_run(): read a saved run, re-attach the data'],
    size=12)
s.box(780, 196, 230, 128, 'eval', 'pooling.py', [
    'pool_runs(): several seeds', '-> pooled ranking, top-k table,', 'k rule on all runs\' folds,',
    'fit_model of the pooled set'], size=12)
s.arrow(290, 238, 262, 238)
s.arrow(750, 238, 778, 238, )
s.text(752, 228, '', size=1)

# ---- engine row
row_y, bw, gap = 380, 150, 16
mods = [
    ('preprocessing.py', 'prep', ['FoldPreprocessor:', 'impute + scale,', 'fitted per training', 'split (Pipeline step)']),
    ('models.py', 'plain', ['model factory:', 'SVM, RF, AdaBoost,', 'consensus of 3;', 'fit / predict / proba']),
    ('selection.py', 'search', ['outer + inner folds;', 'FI/BE search per', 'outer fold; search', 'trace']),
    ('voting.py', 'vote', ['stability_rank()', 'forward_select()', 'choose_k()', 'legacy_weighted_vote()']),
    ('evaluation.py', 'eval', ['RunContext: score a', 'set on the run\'s folds,', 'top-k, new partitions,', 'external cohort']),
    ('model.py', 'prep', ['FibeModel: fit on all', 'rows, save / load,', 'predict new subjects', '+ warnings']),
]
xs = []
for i, (name, kind, lines) in enumerate(mods):
    x = 30 + i * (bw + gap)
    xs.append(x + bw / 2)
    s.box(x, row_y, bw, 128, kind, name, lines, size=11.5, title_size=13, pad=10)
# core -> engine modules (first five)
for i, cx in enumerate(xs[:5]):
    s.arrow(310 + (i + 0.5) * 420 / 5, 324, cx, row_y - 2)
# pooling -> voting, evaluation ; result -> model
s.path(f'M 895 324 L 895 352 L {xs[4] + 20} 352 L {xs[4] + 20} {row_y - 2}', color='#5B62B0')
s.path(f'M {xs[5]} 324 L {xs[5]} {row_y - 2}', color='#555')
s.text(xs[5] + 6, 352, 'fit_model', size=11, italic=True, color='#555')
# helper row
s.box(30, 548, 980, 46, 'plain', None, [
    'metrics.py  -  balanced accuracy, accuracy, F1, binaryROC, MAE, MAPE; per-fold summaries '
    '(sensitivity, specificity, RMSE, r).  Used by selection.py and evaluation.py.'], size=12, pad=10)
s.text(30, 538, 'model.py, evaluation.py and selection.py all fit models through models.py; '
                'every model is wrapped with preprocessing.py.', size=11.5, italic=True, color='#555')

# ---- files on disk
s.box(30, 626, 640, 132, 'out', 'Run folder  (fibe(output_dir=...)  /  result.save)', [
    'summary.txt  settings.json  run_info.json  preprocessing_log.json  results.xlsx',
    'fold_lists.json  search_trace.csv  folds.csv  checkpoints/fold_k.json',
    'ranking.csv  topk.csv  topk_predictions.csv  forward_path.csv',
    'predictions.csv  fold_scores.csv  performance.csv  external_predictions.csv',
    'model_final.joblib + model_final_card.txt   (data_used.csv only if save_data=True)'], size=12)
s.box(700, 626, 310, 132, 'out', 'Model file  (.joblib)', [
    'fitted estimators with their', 'imputation / scaling values,', 'features, training ranges,',
    'target coding, CV performance,', 'package versions  (+ _card.txt)'], size=12)
s.path('M 420 324 L 420 352 L 20 352 L 20 700 L 28 700', color='#666', dash=True)
s.text(24, 616, 'save / load_run', size=11, italic=True, color='#555', anchor='start')
s.arrow(xs[5], row_y + 128, xs[5], 624, color='#666', dash=True)
s.text(xs[5] - 6, 612, 'save / load_model', size=11, italic=True, color='#555', anchor='end')

open(sys.argv[1], 'w', encoding='utf-8').write(s.render())
