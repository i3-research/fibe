"""docs/fibe_workflow.svg: how one FIBE run works, and how its results are reused."""
import sys

from svgkit import SVG

W, H = 1040, 1205
s = SVG(W, H)
s.text(30, 38, 'How FIBE 2 works', size=22, bold=True, color='#222')
s.text(30, 60, 'One run = one random seed. Every box on the left is computed once; everything on the right reuses the '
               'saved run without repeating the FI/BE search.', size=12.5, color='#555')

L, LW = 30, 620          # left column
cx = L + LW / 2

# 1 raw table
s.box(L, 80, LW, 62, 'data', 'Raw feature table + outcome', ['one row per subject; text codes, "unknown", missing values allowed'])
s.arrow(cx, 142, cx, 162)
# 2 curate
s.box(L, 162, LW, 96, 'prep', 'Curate (optional, outcome never used)', [
    'code text / yes-no / categories as numbers; ordinal numbers kept as they are',
    'drop: listed, constant, > 40 % missing, free text, binary with minority ratio >= 10:1',
    'report: one row per column with the reason (curated_report.xlsx)'], code='curate()')
s.arrow(cx, 258, cx, 278)
# 3 prepare
s.box(L, 278, LW, 96, 'prep', 'Prepare the run', [
    'same target-free drop rules (fixed features always kept); rows without an outcome left out',
    'model = in-fold preprocessing + classifier/regressor (linear SVM, ..., consensus of 3)',
    'data fingerprint (SHA-256) so a saved run can later be matched to its table'], code='fibe()')
s.arrow(cx, 374, cx, 396)

# 4 nested CV container
top = 396
s.box(L, top, LW, 330, 'search', 'Nested cross-validation: N outer folds (seed s)', [], r=10)
s.text(L + 14, top + 46, 'For each outer fold k = 1 .. N, on its training part only:', size=12.5)
# fold strip illustration
fx, fy, fw, fh = L + 20, top + 60, 300, 20
for i in range(5):
    s.add(f'<rect x="{fx}" y="{fy + i * 26}" width="{fw}" height="{fh}" fill="#B5D3A8" stroke="#6F9A5E"/>')
    s.add(f'<rect x="{fx + i * fw / 5}" y="{fy + i * 26}" width="{fw / 5}" height="{fh}" fill="#E7A39A" stroke="#B5584C"/>')
    s.text(fx - 4, fy + i * 26 + 14, f'{i + 1}', size=11, anchor='end', color='#555')
s.text(fx, fy + 5 * 26 + 12, 'green = training part (FI/BE)   red = test part', size=11, color='#555')
# FI/BE steps
bx = L + 345
s.box(bx, top + 58, 260, 152, 'plain', 'FI/BE search', [
    'Forward inclusion: add the feature that', 'gives the best inner N-fold CV score',
    '(within tolerance, max 3 in a row)', 'Backward elimination: drop a feature',
    'if that improves the score', 'repeat up to maxIter rounds'], size=12, title_size=13)
s.text(L + 20, top + 222, '-> one ordered feature list per outer fold:', size=12.5, bold=True)
s.text(L + 345, top + 222, '[A B C D]  [A C]  [B A D] ...', size=12, mono=True)
s.text(L + 20, top + 246, 'Imputation and scaling are refitted on the training rows of every split (outer and inner): '
       'no leakage.', size=11.5, color='#3D8B5A')
s.box(L + 20, top + 268, LW - 40, 48, 'out', None, [
    'saved as each fold finishes: checkpoints/fold_k.json (list + every candidate score) -> an interrupted run',
    'restarted with the same data and settings continues where it stopped'], size=11.5, pad=10)
s.arrow(cx, top + 330, cx, top + 352)

# 5 ranking
y5 = top + 352
s.box(L, y5, LW, 92, 'vote', 'Stability-rank ranking', [
    'position r in a list of length L scores (L - r + 1) / L; not selected = 0; mean over the N lists',
    '= how often x how early.  Example above: A 0.889, B 0.583, C 0.333, D 0.194',
    'no threshold, so one long fold list cannot change the result'], code='ranking.csv')
s.arrow(cx, y5 + 92, cx, y5 + 112)
y6 = y5 + 112
s.box(L, y6, LW, 76, 'eval', 'Top-k table', [
    'top 1, top 2, ... refitted and scored on the run\'s own outer folds',
    '(balanced accuracy, accuracy, sensitivity, specificity / MAE, RMSE, r)'], code='topk.csv')
s.arrow(cx, y6 + 76, cx, y6 + 96)
y7 = y6 + 96
s.box(L, y7, LW, 92, 'vote', 'Choose k (default: forward rule)', [
    'walk down the ranking; keep a feature only if the score improves (mean of accuracy and',
    'balanced accuracy; MAE for regression); stop after 3 unhelpful features in a row',
    'alternatives: within 0.02, 1-SE, best k, fixed k'], code='forward_path.csv')
s.arrow(cx, y7 + 92, cx, y7 + 112)
y8 = y7 + 112
s.box(L, y8, LW, 112, 'out', 'Final feature set and saved run', [
    'out-of-fold predictions and per-fold scores of the final set (same folds as selection: optimistic)',
    'output folder: summary, settings, run_info (versions, time, fingerprint), fold lists, search trace,',
    'ranking, top-k table + its predictions, forward path, predictions, results.xlsx,',
    'model_final.joblib (final set fitted on all rows)'], code='FibeResult')

# ---------------- right column: reuse ----------------
R, RW = 700, 310
s.box(R, 80, RW, 40, 'plain', 'Reuse a saved run (no FI/BE rerun)', [], align='center', title_size=14, pad=12)
items = [
    ('Several seeds', 'pool_runs()', 'eval', ['run 3-5 seeds (cluster jobs);', 'pool all 3-5 x N fold lists into one',
                                              'ranking, top-k table and set']),
    ('Read a run back', 'load_run()', 'out', ['every saved table, without data;', 'with the same X, y: re-score,',
                                               'refit, pool (fingerprint checked)']),
    ('Try other feature sets', 'evaluate()', 'eval', ['any list or top-k on the run\'s folds;',
                                                      'compare() puts several side by side']),
    ('Honest estimate', 'evaluate_resampled()', 'eval', ['score a set on 20 NEW partitions', 'that played no part in selection']),
    ('Model for prediction', 'fit_model()', 'prep', ['fit any set on all rows -> .joblib', 'with its preprocessing, ranges,',
                                                     'CV performance and versions']),
    ('Predict new subjects', 'load_model().predict()', 'prep', ['predicted class / value, probability,',
                                                               'optional cut-off, out-of-range warnings']),
]
y = 140
for title, code, kind, lines in items:
    h = 30 + 17.5 * len(lines) + 8
    s.box(R, y, RW, h, kind, title, lines, size=12, title_size=13)
    s.text(R + 12, y + h + 15, code, size=12, mono=True, color='#444')
    y += h + 30
# connectors from the saved run to the reuse column
gx = (L + LW + R) / 2
s.path(f'M {L + LW} {y8 + 56} L {gx} {y8 + 56} L {gx} 100 L {R - 2} 100', dash=True)
for i, yy in enumerate([150]):
    pass
s.text(gx + 8, y8 + 50, 'saved run', size=11.5, italic=True, color='#555')

open(sys.argv[1], 'w', encoding='utf-8').write(s.render())
