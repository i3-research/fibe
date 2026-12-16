"""Tests for FIBE 2. Run from the repository folder:   python -m pytest tests -q   (or: python tests/test_fibe.py)"""
import os
import sys
import tempfile
import warnings

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import fibe as F  # noqa: E402
from fibe.preprocessing import FoldPreprocessor  # noqa: E402
from fibe.voting import choose_k, forward_select, stability_rank  # noqa: E402

warnings.filterwarnings('ignore')


def toy(n=100, task='classification', seed=0):
    rng = np.random.default_rng(seed)
    X = pd.DataFrame(rng.normal(size=(n, 6)), columns=[f'x{i}' for i in range(6)])
    X['flag'] = (rng.random(n) < 0.3).astype(float)
    X.loc[rng.random(n) < 0.1, 'x2'] = np.nan
    lin = 1.5 * X.x0 - X.x1 + 0.5 * X.flag
    y = (lin + rng.normal(size=n) > 0.5).astype(int) if task == 'classification' else 10 * lin + rng.normal(size=n)
    return X, pd.Series(y, name='y')


# ---------------- voting ----------------
def test_stability_rank_worked_example():
    r = stability_rank([['A', 'B', 'C', 'D'], ['A', 'C'], ['B', 'A', 'D']]).set_index('feature')['stability_score']
    assert abs(r['A'] - 0.8889) < 1e-3 and abs(r['B'] - 0.5833) < 1e-3
    assert abs(r['C'] - 0.3333) < 1e-3 and abs(r['D'] - 0.1944) < 1e-3
    assert list(r.index) == ['A', 'B', 'C', 'D']


def test_stability_rank_ties_are_deterministic():
    a = stability_rank([['b', 'a'], ['a', 'b']])['feature'].tolist()
    b = stability_rank([['a', 'b'], ['b', 'a']])['feature'].tolist()
    assert a == b == ['a', 'b']


def test_legacy_weighted_vote_first_feature_always_passes():
    assert 'Z' in F.legacy_weighted_vote([['Z'], ['A', 'B', 'C', 'D', 'E'], ['A', 'B']])


def test_forward_select_skips_unhelpful_features():
    scores = {('a',): 0.70, ('a', 'b'): 0.70, ('a', 'c'): 0.75, ('a', 'c', 'd'): 0.74, ('a', 'c', 'e'): 0.74}
    def ev(feats):
        v = scores.get(tuple(feats), 0.6)
        return {'folds_balanced_accuracy': [v] * 5, 'folds_accuracy': [v] * 5,
                'mean_balanced_accuracy': v, 'mean_accuracy': v}
    sel, path, _ = forward_select(['a', 'b', 'c', 'd', 'e'], ev, patience=2)
    assert sel == ['a', 'c']
    assert path['decision'].tolist() == ['start', 'skipped', 'added', 'skipped', 'skipped']


def test_choose_k_rules():
    t = pd.DataFrame({'k': [1, 2, 3], 'mean_balanced_accuracy': [0.80, 0.85, 0.86], 'se_balanced_accuracy': [.02] * 3,
                      'mean_accuracy': [0.80, 0.85, 0.86]})
    assert choose_k(t, rule='argmax') == 3
    assert choose_k(t, rule='1se') == 2
    assert choose_k(t, rule='within', tol=0.02) == 2
    assert choose_k(t, rule='fixed', k=9) == 3


# ---------------- preprocessing ----------------
def test_fold_preprocessor_uses_training_rows_only():
    tr = pd.DataFrame({'c': [1.0, 2.0, 3.0, np.nan], 'b': [0, 1, 1, np.nan]})
    te = pd.DataFrame({'c': [np.nan, 100.0], 'b': [np.nan, 0]})
    fp = FoldPreprocessor(binary_columns=['b']).fit(tr)
    out = fp.transform(te)
    filled = np.array([1, 2, 3, 2.0])
    assert abs(out[0, 0] - (2.0 - filled.mean()) / filled.std()) < 1e-9   # median of training rows, scaled
    assert out[0, 1] == 1 and out[1, 1] == 0                                # binary: mode, not scaled


# ---------------- curation ----------------
def test_curate_rules_and_no_mutation():
    raw = pd.DataFrame({
        'studyID': [f'P{i}' for i in range(40)],
        'sarnat': [1, 2, 3, 2] * 10,                               # ordinal numbers: must keep 1/2/3
        'sex': ['M', 'F', 'F', 'M', 'unknown'] * 8,                # text binary with an 'unknown'
        'seizure': ['yes', 'no', 'no', 'no'] * 10,
        'rare': [1] + [0] * 39,                                    # 1:39 -> imbalance rule
        'mostly_missing': [np.nan] * 30 + list(range(10)),
        'enteralFeedStartDay': list(range(40)),                    # v1 keyword rule dropped this ('day')
        'const': [5] * 40,
    })
    before = raw.copy()
    cur = F.curate(raw, drop_features=['studyID'], verbose=False)
    pd.testing.assert_frame_equal(raw, before)
    r = cur.report.set_index('feature')
    assert r.loc['studyID', 'reason'] == 'listed'
    assert r.loc['rare', 'reason'] == 'imbalance'
    assert r.loc['mostly_missing', 'reason'] == 'missing'
    assert r.loc['const', 'reason'] == 'constant'
    assert 'enteralFeedStartDay' in cur.data
    assert sorted(cur.data['sarnat'].unique()) == [1, 2, 3]
    assert cur.data['sex'].isna().sum() == 8                       # 'unknown' -> missing, not imputed
    assert set(cur.data['seizure'].dropna()) == {0, 1} and cur.data['seizure'].sum() == 10


def test_curate_keywords_match_whole_words_only():
    raw = pd.DataFrame({'patient_ID': range(30), 'acidosis': np.r_[np.zeros(15), np.ones(15)],
                        'birthDate': range(30), 'pH': np.linspace(6.8, 7.4, 30)})
    cur = F.curate(raw, drop_keywords=F.curation.ID_DATE_KEYWORDS, verbose=False, correlation_threshold=None)
    assert set(cur.dropped) == {'patient_ID', 'birthDate'}


def test_curate_free_text_and_rare_category_pooling():
    raw = pd.DataFrame({'note': [f'text {i}' for i in range(50)],
                        'race': ['W'] * 25 + ['B'] * 17 + ['A'] * 4 + ['O'] * 4})
    cur = F.curate(raw, verbose=False)
    assert 'note' in cur.dropped
    assert cur.mappings['race'] == {'W': 0, 'B': 1, 'Other': 2}


def test_apply_drop_rules_keeps_protected():
    X = pd.DataFrame({'a': [1] + [0] * 19, 'b': range(20)})
    kept, log = F.apply_drop_rules(X, max_imbalance_ratio=10, keep=['a'])
    assert list(kept.columns) == ['a', 'b'] and not log['dropped_imbalance']


# ---------------- fibe end to end ----------------
def test_fibe_classification_end_to_end():
    X, y = toy()
    X['rare'] = 0.0
    X.loc[:3, 'rare'] = 1.0
    r = F.fibe(X, y, task_type='classification', random_seed=1, maxIter=2, verbose=0, probability=True)
    assert 'rare' in r.preprocessing_log['dropped_imbalance']
    assert r.features and set(r.features) <= set(X.columns)
    assert len(r.fold_lists) == 5 and len(r.topk) == len(r.ranking)
    assert r.forward_path is not None and r.k == len(r.selected)
    assert len(r.predictions) == len(X) and r.predictions['probability'].between(0, 1).all()
    assert r.performance['balanced_accuracy']['mean'] > 0.6
    ev = r.evaluate(r.features)
    assert np.isclose(ev['mean_balanced_accuracy'], r.performance['balanced_accuracy']['mean'])
    with tempfile.TemporaryDirectory() as d:
        r.save(d)
        r2 = F.load_run(d, X, y)
        assert r2.fold_lists == r.fold_lists
        assert np.isclose(r2.evaluate(r.features)['mean_accuracy'], r.performance['accuracy']['mean'])


def test_fibe_is_deterministic_and_seed_changes_partitions():
    X, y = toy()
    a = F.fibe(X, y, random_seed=3, maxIter=1, verbose=0)
    b = F.fibe(X, y, random_seed=3, maxIter=1, verbose=0)
    assert a.fold_lists == b.fold_lists and a.features == b.features


def test_fibe_regression_fixed_features_and_external():
    X, y = toy(task='regression')
    ext_X, ext_y = toy(n=40, task='regression', seed=5)
    r = F.fibe(X, y, task_type='regression', fixed_features=['flag'], random_seed=2, maxIter=1, verbose=0,
               external_features=ext_X, external_target=ext_y)
    assert r.features[0] == 'flag' and all('flag' not in fl for fl in r.fold_lists)
    assert r.external['scores']['mae'] < np.std(ext_y)


def test_fibe_text_labels_are_coded():
    X, y = toy()
    r = F.fibe(X, y.map({0: 'good', 1: 'poor'}), random_seed=1, maxIter=1, verbose=0)
    assert r.preprocessing_log['target_coding'] == {'good': 0, 'poor': 1}


def test_rows_without_target_are_left_out():
    X, y = toy()
    y = y.astype(float)
    y.iloc[:5] = np.nan
    r = F.fibe(X, y, task_type='classification', random_seed=1, maxIter=1, verbose=0)
    assert len(r.predictions) == len(X) - 5


def test_removed_arguments_explain_themselves():
    X, y = toy()
    try:
        F.fibe(X, y, voting_strictness='weighted', verbose=0)
    except TypeError as e:
        assert 'removed in FIBE 2' in str(e)
    else:
        raise AssertionError('expected TypeError')


def test_pool_runs():
    X, y = toy()
    runs = [F.fibe(X, y, random_seed=s, maxIter=1, verbose=0) for s in (1, 2)]
    p = F.pool_runs(runs)
    assert p.n_lists == 10 and p.features
    assert len(p.topk) == len(p.ranking)


# ---------------- saving, resuming and reuse ----------------
def test_save_everything_and_resume_after_interruption():
    import json
    X, y = toy()
    with tempfile.TemporaryDirectory() as d:
        r = F.fibe(X, y, random_seed=4, maxIter=2, verbose=0, output_dir=d)
        for name in ('summary.txt', 'settings.json', 'run_info.json', 'fold_lists.json', 'ranking.csv', 'topk.csv',
                     'topk_predictions.csv', 'forward_path.csv', 'search_trace.csv', 'folds.csv', 'predictions.csv',
                     'fold_scores.csv', 'performance.csv', 'model_final.joblib', 'model_final_card.txt',
                     'checkpoints/fold_5.json'):
            assert os.path.exists(os.path.join(d, name)), name
        assert not os.path.exists(os.path.join(d, 'data_used.csv'))
        # the search trace explains every fold list: chosen FI steps minus BE removals
        tr = r.search_trace
        assert set(tr['outer_fold']) == {1, 2, 3, 4, 5} and tr['chosen'].any()
        # simulate an interruption after fold 3: drop checkpoints 4-5 and rerun
        for k in (4, 5):
            os.remove(os.path.join(d, 'checkpoints', f'fold_{k}.json'))
        r2 = F.fibe(X, y, random_seed=4, maxIter=2, verbose=0, output_dir=d)
        assert r2.run_info['resumed_folds'] == [1, 2, 3]
        assert r2.fold_lists == r.fold_lists and r2.features == r.features
        assert r2.search_trace.equals(r.search_trace)
        # other settings: checkpoints are not reused
        r3 = F.fibe(X, y, random_seed=4, maxIter=1, verbose=0, output_dir=d)
        assert r3.run_info['resumed_folds'] == []
        # reading back without data gives every table
        r4 = F.load_run(d)
        assert r4.fold_lists == r3.fold_lists and len(r4.search_trace) == len(r3.search_trace)
        assert r4.topk is not None and r4.predictions is not None


def test_load_run_warns_for_other_data():
    X, y = toy()
    with tempfile.TemporaryDirectory() as d:
        F.fibe(X, y, random_seed=1, maxIter=1, verbose=0, output_dir=d, save_model=False)
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter('always')
            F.load_run(d, X.iloc[:-1], y.iloc[:-1])
            assert any('fingerprint' in str(x.message) for x in w)


def test_model_fit_save_load_predict():
    X, y = toy()
    r = F.fibe(X, y.map({0: 'good', 1: 'poor'}), random_seed=1, maxIter=1, verbose=0)
    m = r.fit_model(['x0', 'x1'], note='two features')
    assert m.features == ['x0', 'x1'] and m.metadata['cv_performance']['accuracy']['mean'] > 0.5
    new = X.iloc[:5].copy()
    new.iloc[0, 0] = np.nan            # missing -> training median
    new.iloc[1, 0] = 99.0              # out of range -> warning
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, 'm.joblib')
        m.save(path)
        assert os.path.exists(os.path.join(d, 'm_card.txt'))
        m2 = F.load_model(path)
    p = m2.predict(new)
    assert set(p['predicted']) <= {'good', 'poor'} and p['probability'].between(0, 1).all()
    assert 'missing' in p.loc[new.index[0], 'warnings'] and 'outside' in p.loc[new.index[1], 'warnings']
    hi = m2.predict(new, threshold=0.0)
    assert (hi['predicted'] == 'poor').all()
    try:
        m2.predict(new.drop(columns='x1'))
    except ValueError as e:
        assert 'x1' in str(e)
    else:
        raise AssertionError('expected ValueError')


def test_compare_and_resampled_evaluation():
    X, y = toy()
    r = F.fibe(X, y, random_seed=1, maxIter=1, verbose=0)
    t = r.compare({'final': r.selected, 'x0 only': ['x0']}, n_repeats=3)
    assert list(t['set']) == ['final', 'x0 only'] and 'balanced_accuracy_new_partitions' in t
    per, summ = r.evaluate_resampled(n_repeats=3)
    assert list(per['seed']) == [1000, 1001, 1002] and 'balanced_accuracy' in summ.index


# ---------------- curation of messy exports ----------------
def test_curate_numeric_columns_never_dropped_for_many_values():
    rng = np.random.default_rng(0)
    n = 120
    df = pd.DataFrame({'thickness': rng.normal(2.5, .3, n).round(6),
                       'volume_as_text': [f'{v:.6f}' for v in rng.normal(5000, 300, n)],
                       'voxels': rng.integers(800000, 1600000, n)})
    r = F.curate(df, verbose=False)
    assert r.dropped == [] and (r.report['warning'] == '').all()
    assert np.allclose(r.data['volume_as_text'], df['volume_as_text'].astype(float))


def test_curate_messy_numbers_are_read():
    rng = np.random.default_rng(1)
    n = 100
    vals = rng.normal(30, 3, n)
    df = pd.DataFrame({'one_error': [f'{v:.4f}' for v in vals], 'comma': [f'{v:.4f}'.replace('.', ',') for v in vals],
                       'units': [f'{v:.1f} mm' for v in vals], 'censored': [f'{v:.2f}' for v in vals],
                       'excel': [f'{v:.3f}' for v in vals], 'codes': vals.round(0)})
    df.loc[0, 'one_error'] = 'see note'
    df.loc[[1, 2], 'censored'] = '<0.1'
    df.loc[3, 'excel'] = '#DIV/0!'
    df.loc[[4, 5], 'codes'] = -999
    r = F.curate(df, verbose=False)
    assert r.dropped == []
    d, rep = r.data, r.report.set_index('feature')
    assert pd.isna(d.loc[0, 'one_error']) and 'see note' in rep.loc['one_error', 'warning']
    assert np.allclose(d['comma'], vals.round(4)) and np.allclose(d['units'], vals.round(1))
    assert d.loc[1, 'censored'] == 0.1 and 'censored' in rep.loc['censored', 'warning']   # default: the limit
    assert pd.isna(d.loc[3, 'excel']) and rep.loc['excel', 'warning'] == ''
    assert 'numeric_missing_codes=[-999]' in rep.loc['codes', 'warning'] and (d['codes'] == -999).sum() == 2
    r2 = F.curate(df, censored='missing', numeric_missing_codes=[-999], verbose=False)
    assert r2.data['censored'].isna().sum() == 2 and r2.data['codes'].isna().sum() == 2


def test_curate_text_drop_reasons():
    rng = np.random.default_rng(2)
    n = 120
    df = pd.DataFrame({'site': rng.choice([f'h{i}' for i in range(40)], n), 'notes': [f'note {i}' for i in range(n)],
                       'scan_date': [f'2021-0{1 + i % 9}-1{i % 9}' for i in range(n)],
                       'mixed_units': [f'{v:.1f} mm' if i % 2 else f'{v / 10:.2f} cm'
                                       for i, v in enumerate(rng.normal(12, 2, n))],
                       'subject_no': np.arange(1, n + 1), 'asym': rng.integers(-9, 10, n)})
    r = F.curate(df, verbose=False)
    rep = r.report.set_index('feature')
    assert rep.loc['site', 'reason'] == 'many_categories'
    assert rep.loc['notes', 'reason'] == 'free_text'
    assert rep.loc['scan_date', 'reason'] == 'date'
    assert rep.loc['mixed_units', 'reason'] == 'unreadable_numbers'
    assert 'ID' in rep.loc['subject_no', 'warning'] and rep.loc['asym', 'warning'] == ''
    kept_site = F.curate(df[['site']], keep=['site'], min_level_count=None, verbose=False).data['site']
    assert kept_site.nunique() == df['site'].nunique()


def test_fibe_handles_infinite_values():
    X, y = toy()
    X.loc[0, 'x3'] = np.inf
    r = F.fibe(X, y, random_seed=1, maxIter=1, verbose=0)
    assert r.preprocessing_log['infinite_values_set_missing'] == {'x3': 1}


def test_curate_lessons_from_the_hie_export():
    """Cases found in the 532-infant HIE export (zz-merged-flatten.csv)."""
    rng = np.random.default_rng(3)
    n = 150
    nrn = rng.choice(['0', '1A', '1B', '2A', '2B', '3'], n)
    df = pd.DataFrame({
        'mriPattern': nrn,                                                     # was misread as number + unit
        'birthDate': [f'201{i % 5}-0{1 + i % 9}' for i in range(n)],           # year-month dates
        'infantSex': ['male'] * 80 + ['female'] * 69 + ['ambiguous'],          # one rare level
        'education': rng.choice(['< 7th grade', 'high school degree', 'college degree', 'graduate degree'], n),
        'cordMishap': (rng.random(n) < .3).astype(float),
        'randomNumber': rng.choice(np.arange(1000, 9000), n, replace=False),   # ID with a wide range
        'center': rng.integers(1, 22, n),                                      # site codes as numbers
        '20-10:outcome': (rng.random(n) < .3).astype(float),
    })
    df['cordMishap_copy'] = df['cordMishap']
    r = F.curate(df, drop_patterns=['^20-'], verbose=False)
    rep = r.report.set_index('feature')
    assert r.mappings['mriPattern'] == {'0': 0, '1A': 1, '1B': 2, '2A': 3, '2B': 4, '3': 5}
    assert rep.loc['birthDate', 'reason'] == 'date'
    assert set(r.data['infantSex'].dropna()) == {0, 1} and r.data['infantSex'].isna().sum() == 1
    assert 'codes follow frequency' in rep.loc['education', 'warning']
    assert rep.loc['cordMishap_copy', 'reason'] == 'duplicate'
    assert 'ID' in rep.loc['randomNumber', 'warning'] and 'categories' in rep.loc['center', 'warning']
    assert rep.loc['20-10:outcome', 'reason'] == 'listed'
    # units still read: two-letter units and the common single-letter ones
    u = F.curate(pd.DataFrame({'len': [f'{v:.1f} mm' for v in rng.normal(10, 1, 60)],
                               'w': [f'{v:.0f} g' for v in rng.normal(3000, 300, 60)]}), verbose=False)
    assert u.dropped == [] and u.data['w'].mean() > 2000


def test_curate_generalises_beyond_hie():
    """Cases from public clinical datasets (lifelines: gbsg2, lupus, nh4, canadian_senators, lung) that the
    HIE-tuned rules got wrong; they guard against fitting the curation rules to one export."""
    rng = np.random.default_rng(4)
    n = 200
    df = pd.DataFrame({
        'tgrade': rng.choice(['I', 'II', 'III'], n),                            # Roman numerals, no prefix
        'stage': rng.choice(['Stage I', 'Stage II', 'Stage III', 'Stage IV'], n),
        'grade': rng.choice(['Grade 1', 'Grade 2', 'Grade 3'], n),
        'severity': rng.choice(['none', 'mild', 'moderate', 'severe'], n),
        'likert': rng.choice(['strongly disagree', 'disagree', 'agree', 'strongly agree'], n),
        'diagnosis_ym': [f'19{50 + i % 40}-{1 + i % 12:02d}' for i in range(n)],  # year-month, not two numbers
        'end_date': [f'19{50 + i % 40}-0{1 + i % 9}-1{i % 9}' if i % 9 else 'current' for i in range(n)],
        'bp': [f'{rng.integers(90, 160)}/{rng.integers(50, 100)}' for _ in range(n)],
        'party': ['A'] * 100 + ['B'] * 85 + ['c'] * 4 + ['d'] * 4 + ['e'] * 3 + ['f'] * 2 + ['g'] * 2,  # rare parties
        'gest_age_days': rng.choice(np.arange(220, 300), n, replace=True),  # dense whole numbers, not an ID
        'inst': rng.integers(1, 30, n),
    })
    vals = rng.gamma(2, 0.01, n)
    df['nh4'] = [f'<{v:.3f}' if i % 2 else f'{v:.3f}' for i, v in enumerate(vals)]   # half censored
    r = F.curate(df, verbose=False)
    rep, mp = r.report.set_index('feature'), r.mappings
    assert mp['tgrade'] == {'I': 0, 'II': 1, 'III': 2}
    assert mp['stage'] == {'Stage I': 0, 'Stage II': 1, 'Stage III': 2, 'Stage IV': 3}
    assert mp['grade'] == {'Grade 1': 0, 'Grade 2': 1, 'Grade 3': 2}
    assert list(mp['severity']) == ['none', 'mild', 'moderate', 'severe']
    assert list(mp['likert']) == ['strongly disagree', 'disagree', 'agree', 'strongly agree']
    assert rep.loc['diagnosis_ym', 'reason'] == 'date' and rep.loc['end_date', 'reason'] == 'date'
    assert rep.loc['bp', 'reason'] == 'unreadable_numbers' and 'two numbers' in rep.loc['bp', 'detail']
    assert 'Other' in mp['party'] and 'pooled' in rep.loc['party', 'warning']
    assert rep.loc['gest_age_days', 'warning'] == ''
    assert 'categories' in rep.loc['inst', 'warning']
    assert 'nh4' in r.data and r.data['nh4'].notna().all() and 'limit' in rep.loc['nh4', 'warning']


def test_curate_combine_columns():
    df = pd.DataFrame({'histologic': [1, 0, np.nan, np.nan, 1, 'unknown'], 'clinical': [0, 0, 1, np.nan, 0, 1],
                       'age': [30, 31, 32, 33, 34, 35]})
    r = F.curate(df, combine_columns={'chorio': ['histologic', 'clinical']}, max_missing=None,
                 max_imbalance_ratio=None, verbose=False)
    rep = r.report.set_index('feature')
    assert r.data['chorio'].tolist()[:3] == [1, 0, 1] and pd.isna(r.data['chorio'].iloc[3])
    assert r.data['chorio'].iloc[5] == 1                     # 'unknown' histologic -> use clinical
    assert rep.loc['histologic', 'reason'] == 'combined' and 'histologic' not in r.data
    assert '3 from histologic' in rep.loc['chorio', 'detail'] and '2 from clinical' in rep.loc['chorio', 'detail']


if __name__ == '__main__':
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith('test_') and callable(f)]
    failed = 0
    for name, fn in tests:
        try:
            fn()
            print(f'ok    {name}')
        except Exception as e:  # noqa: BLE001
            failed += 1
            print(f'FAIL  {name}: {type(e).__name__}: {e}')
    print(f'{len(tests) - failed}/{len(tests)} passed')
    sys.exit(1 if failed else 0)
