"""Command-line interface:   python -m fibe <command> ...   (or fibe.bat <command> on Windows)

  curate   code and screen a raw table, write the curated table and a report
  run      FIBE on a table, one or more random seeds (several seeds are pooled)
  pool       pool runs saved earlier into one ranking and feature set
  evaluate   score other feature sets (top-k, your own list) of a saved run, optionally on new partitions
  fit-model  fit a model for prediction on all rows with any feature set of a saved run
  predict    predict new subjects with a saved model
"""
import argparse
import glob
import os
import sys

import pandas as pd

from ._version import __version__

EXAMPLES = r"""
examples:
  python -m fibe curate -d raw.xlsx -t outcome --drop studyID lengthOfStay -o curated
  python -m fibe run -d curated\curated_data_with_target.csv -t outcome --model consensus --seeds 1 2 3 -o results
  python -m fibe run -d data.csv -t bayley_cog --task regression --model consensus --seeds 1 -o bayley_cog
  python -m fibe pool -d data.csv -t outcome results\seed_001 results\seed_002 -o results\pooled
  python -m fibe evaluate -r results\seed_001 -d data.csv -t outcome --k 2 3 4 --features mri sarnat apgar5 --new-partitions 20
  python -m fibe fit-model -r results\seed_001 -d data.csv -t outcome --k 4 -o msdd_4features.joblib
  python -m fibe predict -m msdd_4features.joblib -d new_patients.csv --index-col studyID -o predictions.csv
"""


def read_table(path, sheet=None):
    ext = os.path.splitext(path)[1].lower()
    if ext in ('.xlsx', '.xls', '.xlsm'):
        return pd.read_excel(path, sheet_name=sheet or 0)
    if ext in ('.tsv', '.txt'):
        return pd.read_csv(path, sep='\t')
    return pd.read_csv(path)


def split_target(df, target, index_col=None):
    if index_col:
        df = df.set_index(index_col)
    if target not in df.columns:
        raise SystemExit(f"target column '{target}' not found; columns: {list(df.columns)[:20]} ...")
    return df.drop(columns=[target]), df[target]


def parser():
    p = argparse.ArgumentParser(prog='fibe', description=f'FIBE {__version__}: stable feature selection',
                                epilog=EXAMPLES, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--version', action='version', version=f'FIBE {__version__}')
    sub = p.add_subparsers(dest='command', required=True)

    def data_args(sp, target_required=True):
        sp.add_argument('-d', '--data', required=True, help='table (.csv, .tsv, .xlsx), one row per subject')
        sp.add_argument('-t', '--target', required=target_required, help='name of the outcome column')
        sp.add_argument('--sheet', help='Excel sheet name (default: first sheet)')
        sp.add_argument('--index-col', help='subject identifier column (kept as row label, not a feature)')

    c = sub.add_parser('curate', help='code and screen a raw table (target column is set aside, never used)')
    data_args(c, target_required=False)
    c.add_argument('--drop', nargs='*', default=[], help='columns to drop')
    c.add_argument('--keep', nargs='*', default=[], help='columns never dropped')
    c.add_argument('--max-missing', type=float, default=0.40)
    c.add_argument('--max-imbalance', type=float, default=10, help='binary majority/minority ratio limit (10)')
    c.add_argument('--min-minority', type=int, default=None)
    c.add_argument('--max-categories', type=int, default=30)
    c.add_argument('--encoding', choices=['ordinal', 'onehot'], default='ordinal')
    c.add_argument('--decimal', choices=['auto', '.', ','], default='auto', help='decimal separator (auto-detected)')
    c.add_argument('--censored', choices=['missing', 'limit'], default='missing', help="'<0.1' -> missing or 0.1")
    c.add_argument('--missing-codes', nargs='*', type=float, default=None, help='numbers meaning missing, e.g. -999')
    c.add_argument('--drop-pattern', nargs='*', default=None,
                   help="drop columns whose name matches a regular expression, e.g. '^20-' for follow-up forms")
    c.add_argument('--min-level-count', type=int, default=5, help='rarer text levels become missing (5; 0 = off)')
    c.add_argument('--coding-only', action='store_true',
                   help='code the table but apply no missingness / imbalance rules (fibe applies them later on '
                        'the rows it analyses)')
    c.add_argument('--drop-id-date-columns', action='store_true',
                   help='drop columns whose name contains id, mrn, note(s), comment(s), description, date, timestamp')
    c.add_argument('-o', '--output-dir', default='curated')

    r = sub.add_parser('run', help='run FIBE (several --seeds are pooled)')
    data_args(r)
    r.add_argument('--task', choices=['classification', 'regression'])
    r.add_argument('--model', help='linearSVC, gaussianSVC, RandomForest, consensus, ... (default linear SVM)')
    r.add_argument('--metric', help='balanced_accuracy (default), accuracy, f1, binaryROC; MAE (default), MAPE')
    r.add_argument('--seeds', nargs='+', type=int, default=[99])
    r.add_argument('--fixed', nargs='*', default=[], help='features always included')
    r.add_argument('--drop', nargs='*', default=[], help='features to leave out')
    r.add_argument('--max-missing', type=float, default=0.40, help='drop features with more missing (0.40); -1 = off')
    r.add_argument('--max-imbalance', type=float, default=10, help='drop rare binary features (10); -1 = off')
    r.add_argument('--no-preprocess', action='store_true', help='no in-fold imputation/scaling (complete data only)')
    r.add_argument('--balance', action='store_true', help='upsample minority class in training splits')
    r.add_argument('--no-class-weight', action='store_true')
    r.add_argument('--k-rule', default='forward', choices=['forward', 'within', '1se', 'argmax', 'fixed'])
    r.add_argument('--k', type=int)
    r.add_argument('--patience', type=int, default=3)
    r.add_argument('--folds', type=int, default=5)
    r.add_argument('--max-iter', type=int, default=3)
    r.add_argument('--tolerance', type=float, default=0.05)
    r.add_argument('--max-features-tolerance', type=int, default=3, help='maxFeatures of the FI/BE search')
    r.add_argument('--probability', action='store_true')
    r.add_argument('--external', help='external cohort table with the same columns (and the target, if known)')
    r.add_argument('-o', '--output-dir', default='fibe_results')
    r.add_argument('--no-resume', action='store_true', help='ignore checkpoints of an earlier, interrupted run')
    r.add_argument('--save-data', action='store_true', help='also save the analysed table (data_used.csv)')
    r.add_argument('--no-model', action='store_true', help='do not save model_final.joblib')
    r.add_argument('--eval-repeats', type=int, default=1, help='new partitions to score the final set on (1; 0 = off)')
    r.add_argument('--eval-seed', type=int, help='seed of the first new partition (default seed + 2000)')
    r.add_argument('--no-console-log', action='store_true', help='do not write fibe_console.log')
    r.add_argument('-v', '--verbose', type=int, default=1)

    q = sub.add_parser('pool', help='pool saved runs (folders written by run)')
    data_args(q)
    q.add_argument('runs', nargs='+', help='run folders (wildcards allowed)')
    q.add_argument('--k-rule', choices=['forward', 'within', '1se', 'argmax', 'fixed'])
    q.add_argument('--k', type=int)
    q.add_argument('-o', '--output-dir', default='pooled')

    def feature_choice(sp):
        sp.add_argument('--features', nargs='+', help='a feature list of your own (fixed features are added)')
        sp.add_argument('--k', nargs='+', type=int, help='top-k of the run\'s ranking (one or more k)')

    e = sub.add_parser('evaluate', help='score feature sets of a saved run without rerunning FI/BE')
    data_args(e)
    e.add_argument('-r', '--run', required=True, help='run folder (written by run)')
    feature_choice(e)
    e.add_argument('--new-partitions', type=int, default=0, help='also score on this many new partitions')
    e.add_argument('-o', '--output', default=None, help='CSV for the comparison table')

    f = sub.add_parser('fit-model', help='fit a prediction model on all rows with a feature set of a saved run')
    data_args(f)
    f.add_argument('-r', '--run', required=True)
    feature_choice(f)
    f.add_argument('--note', default='')
    f.add_argument('-o', '--output', required=True, help='model file, e.g. model.joblib')

    m = sub.add_parser('predict', help='predict new subjects with a saved model (.joblib)')
    m.add_argument('-m', '--model', required=True)
    m.add_argument('-d', '--data', required=True)
    m.add_argument('--sheet')
    m.add_argument('--index-col')
    m.add_argument('--threshold', type=float, help='probability cut-off for the positive class')
    m.add_argument('-o', '--output', default='predictions.csv')
    return p


def main(argv=None):
    a = parser().parse_args(argv)
    from . import core, curation, pooling

    if a.command == 'curate':
        df = read_table(a.data, a.sheet)
        if a.index_col:
            df = df.set_index(a.index_col)
        target = None
        if a.target:
            df, target = split_target(df, a.target)
        res = curation.curate(df, drop_features=a.drop, keep=a.keep,
                              max_missing=None if a.coding_only else a.max_missing,
                              max_imbalance_ratio=None if a.coding_only else a.max_imbalance,
                              min_minority_count=None if a.coding_only else a.min_minority,
                              drop_patterns=a.drop_pattern, min_level_count=a.min_level_count or None,
                              max_categories=a.max_categories, encoding=a.encoding, decimal=a.decimal,
                              censored=a.censored, numeric_missing_codes=a.missing_codes,
                              drop_keywords=curation.ID_DATE_KEYWORDS if a.drop_id_date_columns else None)
        res.save(a.output_dir)
        if target is not None:
            out = res.data.copy()
            out[a.target] = target
            out.to_csv(os.path.join(a.output_dir, 'curated_data_with_target.csv'), index=bool(a.index_col))
        print(f'Saved to {a.output_dir}')
        return 0

    if a.command == 'predict':
        from .model import load_model
        model = load_model(a.model)
        df = read_table(a.data, a.sheet)
        if a.index_col:
            df = df.set_index(a.index_col)
        print(model.describe())
        out = model.predict(df, threshold=a.threshold)
        out.to_csv(a.output, index=True)
        n_warn = int((out['warnings'] != '').sum()) if 'warnings' in out else 0
        print(f'{len(out)} predictions saved to {a.output}' + (f'; {n_warn} rows with warnings' if n_warn else ''))
        return 0

    df = read_table(a.data, a.sheet)
    X, y = split_target(df, a.target, a.index_col)

    if a.command in ('evaluate', 'fit-model'):
        res = core.load_run(a.run, X, y)
        sets = {}
        for k in (a.k or []):
            sets[f'top{k}'] = res.ranking['feature'].tolist()[:k]
        if a.features:
            sets['custom'] = a.features
        if a.command == 'evaluate':
            sets = {'final': res.selected, **sets}
            table = res.compare(sets, n_repeats=a.new_partitions)
            with pd.option_context('display.width', 200, 'display.max_columns', 20):
                print(table.drop(columns='features').to_string(index=False))
            if a.output:
                table.to_csv(a.output, index=False)
                print(f'Saved to {a.output}')
            return 0
        if len(sets) > 1:
            raise SystemExit('fit-model takes one feature set: one --k value or --features')
        feats = next(iter(sets.values())) if sets else None
        model = res.fit_model(feats, note=a.note)
        model.save(a.output)
        print(model.describe())
        print(f'Saved to {a.output}')
        return 0

    if a.command == 'run':
        off = lambda v: None if v is not None and v < 0 else v
        pre = None if a.no_preprocess else {'max_missing': off(a.max_missing), 'max_imbalance_ratio': off(a.max_imbalance),
                                            'drop_features': a.drop or None}
        if a.no_preprocess and a.drop:
            X = X.drop(columns=a.drop)
        ext_X = ext_y = None
        if a.external:
            ext = read_table(a.external)
            if a.index_col:
                ext = ext.set_index(a.index_col)
            ext_y = ext.pop(a.target) if a.target in ext.columns else None
            ext_X = ext
        runs = []
        for seed in a.seeds:
            out = os.path.join(a.output_dir, f'seed_{seed:03d}') if len(a.seeds) > 1 else a.output_dir
            res = core.fibe(X, y, task_type=a.task, model_name=a.model, metric=a.metric, fixed_features=a.fixed,
                            nFold=a.folds, maxIter=a.max_iter, tolerance=a.tolerance,
                            maxFeatures=a.max_features_tolerance, random_seed=seed, balance=a.balance,
                            class_weight=None if a.no_class_weight else 'auto', preprocess=pre, k_rule=a.k_rule,
                            k=a.k, patience=a.patience, probability=a.probability, external_features=ext_X,
                            external_target=ext_y, output_dir=out, resume=not a.no_resume,
                            save_model=not a.no_model, save_data=a.save_data, verbose=a.verbose,
                            eval_repeats=a.eval_repeats, eval_seed=a.eval_seed, log_console=not a.no_console_log)
            runs.append(res)
        if len(runs) > 1:
            pooled = pooling.pool_runs(runs)
            pooled.save(os.path.join(a.output_dir, 'pooled'))
            print(pooled.summary())
        return 0

    if a.command == 'pool':
        folders = [f for pat in a.runs for f in sorted(glob.glob(pat))]
        runs = [core.load_run(f, X, y) for f in folders]
        pooled = pooling.pool_runs(runs, k_rule=a.k_rule, k=a.k)
        pooled.save(a.output_dir)
        print(pooled.summary())
        return 0


if __name__ == '__main__':
    sys.exit(main())
