"""docs/fibe_workflow.svg: how one FIBE 1.1 run works, end to end."""
import sys

from svgkit import SVG

W, H = 1040, 985
s = SVG(W, H)
s.text(30, 38, 'How FIBE 1.1 works', size=22, bold=True, color='#222')
s.text(30, 60, 'One call to fibe(). The nested folds of step 4 are drawn in detail in the figure above; the voting '
               'methods of step 5 in the voting figure below.', size=12.5, color='#555')

L, LW = 30, 620
cx = L + LW / 2

s.box(L, 80, LW, 62, 'data', '1  Feature table + outcome', ['one row per subject; raw text, "unknown" and missing values allowed with data_cleaning=True'])
s.arrow(cx, 142, cx, 160)
s.box(L, 160, LW, 96, 'prep', '2  Data curation (optional, outcome never used)', [
    'code text, yes/no, ordered labels (Stage 1 < 2 < 3) and categories as numbers',
    'drop: > 40 % missing, binary with majority:minority >= 10, constant, date, free text, duplicates',
    'report: curation_report.csv (one row per column, with the reason)'], code='data_cleaning=True')
s.arrow(cx, 256, cx, 274)
s.box(L, 274, LW, 96, 'prep', '3  Prepare', [
    'fixed features set aside (always in the model); rows without an outcome left out',
    'model = in-fold preprocessing + SVM / forest / AdaBoost / consensus of 3',
    'in-fold preprocessing: median / mode imputation, scaling of continuous features only'], code='fibe()')
s.arrow(cx, 370, cx, 388)

top = 388
s.box(L, top, LW, 232, 'search', '4  Nested cross-validation (random_seed, default 99)', [], r=10)
fx, fy, fw, fh = L + 20, top + 50, 260, 18
for i in range(5):
    s.add(f'<rect x="{fx}" y="{fy + i * 24}" width="{fw}" height="{fh}" fill="#B5D3A8" stroke="#6F9A5E"/>')
    s.add(f'<rect x="{fx + i * fw / 5}" y="{fy + i * 24}" width="{fw / 5}" height="{fh}" fill="#E7A39A" stroke="#B5584C"/>')
    s.text(fx - 4, fy + i * 24 + 13, f'{i + 1}', size=11, anchor='end', color='#555')
s.text(fx, fy + 5 * 24 + 10, 'green = training part, red = outer test part', size=11, color='#555')
s.box(L + 300, top + 46, 300, 128, 'plain', 'FI/BE on the training part', [
    'forward inclusion: add the feature with the', 'best inner-CV score (within tolerance)',
    'backward elimination: drop a feature if that', 'improves the score; up to maxIter rounds',
    'metric: Accuracy, balanced_accuracy, F1, ...'], size=12, title_size=13)
s.text(L + 20, top + 196, '-> one ordered feature list per outer fold:  [A B C D]  [A C]  [B A D] ...', size=12.5, bold=True)
s.text(L + 20, top + 218, 'classification folds stratified; balance=True upsamples training folds only', size=11.5, color='#3D8B5A')
s.arrow(cx, top + 232, cx, top + 250)

y5 = top + 250
s.box(L, y5, LW, 78, 'vote', '5  Voting across the fold lists', [
    'weighted (default), strict, loose, union, conditional, best-fold, three 2-stage variants',
    'fixed features are added in front of the voted list'], code='voting_strictness')
s.arrow(cx, y5 + 78, cx, y5 + 96)
y6 = y5 + 96
s.box(L, y6, LW, 96, 'eval', '6  Reported performance on NEW folds (eval_seed)', [
    'final features refitted and scored on a fresh partition (eval_seed = random_seed + 2000)',
    'per-fold score, pooled accuracy, balanced accuracy, sensitivity, specificity, PPV, NPV, AUROC',
    'additional cohort (optional): model fitted on all rows predicts it'], code='inference')
s.arrow(cx, y6 + 96, cx, y6 + 114)
y7 = y6 + 114
s.box(L, y7, LW, 112, 'out', '7  Output folder (output_dir, or fibe_runs/run_<time>/)', [
    'fibe_run_log.txt / .json: parameters, versions, seeds, data fingerprint, every fold list, votes,',
    '    weights, final features, metrics     fibe_console.log: everything printed',
    'predictions.csv, fold_scores.csv, curation_report.csv (with data_cleaning)',
    'model_final.joblib + model_final_card.txt: final features fitted on all rows'], code='save_log / save_model')

R, RW = 690, 320
s.box(R, 80, RW, 152, 'plain', 'Seeds, all written to the log', [
    '`random_seed  (default 99)`', '→ selection folds',
    '`random_seed + 1000`', '→ stage 2 of the 2-stage voting methods',
    '`eval_seed = random_seed + 2000`', '→ folds of the reported performance',
    ], size=12, title_size=13)
s.box(R, 260, RW, 204, 'plain', 'legacy_mode=True: exactly FIBE 1.0', [
    'reproduces published 1.0 results:',
    '- folds not stratified',
    '- validation folds also balanced',
    '- no in-fold imputation or scaling',
    '- binaryROC maximised',
    '- performance on the selection folds',
    '- data_cleaning = 1.0 data_curation()',
    '   which imputes the whole table', 'crash fixes and the run log still apply'], size=12, title_size=13, dash=True)
s.box(R, 480, RW, 160, 'prep', 'Predict new subjects', [
    '`from fibe_model import load_model`',
    '`m = load_model(".../model_final.joblib")`',
    '`m.predict(new_raw_df)`',
    'raw columns coded like the training data,',
    'missing values filled, out-of-range values', 'flagged; probability with probability=True'], size=12, title_size=13)
s.box(R, 662, RW, 128, 'eval', 'Read the numbers with care', [
    'all rows were used to choose the', 'features, so the reported scores are still',
    'somewhat optimistic; confirm on an', 'external cohort'], size=12, title_size=13)
gx = (L + LW + R) / 2
s.path(f'M {L + LW} {y7 + 56} L {gx} {y7 + 56} L {gx} 560 L {R - 2} 560', dash=True)
s.text(gx + 6, y7 + 50, 'model', size=11.5, italic=True, color='#555')

open(sys.argv[1], 'w', encoding='utf-8').write(s.render())
