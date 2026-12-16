# Copied from FIBE 2.0.0 (fibe/curation.py) so FIBE 1.1 uses the same data curation. Keep in sync with the fibe-v2 branch.
"""Data curation for FIBE: turn a raw feature table into numeric features, drop the unusable ones, and record why.

Two entry points:

curate(feature_df, ...)      full curation of a raw table (text codes, 'unknown' values, yes/no, categories),
                             returns a CurationResult with the curated table and a per-feature report.
apply_drop_rules(df, ...)    only the target-free drop rules (listed features, missingness, rare binary flags);
                             fibe() runs this on its input through the `preprocess` options.

What curation never does:
* look at the outcome (target) - every rule uses the feature table only;
* impute missing values by default - imputation happens inside each cross-validation training split
  (fibe.preprocessing.FoldPreprocessor), so validation rows never inform the fill values;
* recode numeric columns - ordinal scores such as Sarnat stage 1/2/3 keep their values and order.

Rules, in the order they are applied (each dropped feature gets one reason in the report):
  1. listed      : drop_features given by the user
  2. keyword     : name contains a word from drop_keywords (whole words of the name, off by default)
  3. constant    : at most one distinct recorded value
  4. missing     : missing fraction > max_missing                      (lab rule: 0.40)
  5. text that cannot be used as is (numeric columns are never affected, however many distinct values they have):
       unreadable_numbers : looks numeric but has mixed units or ambiguous commas ('1,234')
       date               : dates / times
       free_text          : more than max_categories distinct values, most of them different (identifiers, notes)
       many_categories    : more than max_categories categories that repeat (e.g. 40 sites; `keep` codes it)
  6. imbalance   : binary feature with majority/minority count >= max_imbalance_ratio   (lab rule: 10)
                   or minority count < min_minority_count
Columns in `keep` are never dropped.
"""
import os
import re
import warnings

import numpy as np
import pandas as pd

# 'none' is not in the list: in clinical tables it is usually an answer (none / mild / moderate / severe); a stray
# 'None' in a numeric column still becomes missing through the numeric reading (and is reported)
DEFAULT_MISSING_VALUES = ('unknown', 'unk', 'na', 'n/a', 'nan', 'null', 'missing', '', '?', '-', '.',
                          # spreadsheet / export errors
                          '#div/0!', '#n/a', '#value!', '#ref!', '#num!', '#name?', '#null!', 'inf', '-inf',
                          '+inf', 'infinity', '-infinity')
SUSPECT_MISSING_CODES = (-9999, -999, -99, -9, 999, 9999)
TRUE_VALUES = ('true', 'yes', 'y')
FALSE_VALUES = ('false', 'no', 'n')
# Suggested name keywords for identifier / date / free-text columns (used only if passed as drop_keywords)
ID_DATE_KEYWORDS = ('id', 'mrn', 'note', 'notes', 'comment', 'comments', 'description', 'date', 'timestamp')

REASONS = {
    'listed': 'listed in drop_features or matching drop_patterns',
    'keyword': 'name matches a drop keyword',
    'constant': 'no variation (one recorded value)',
    'missing': 'too many missing values',
    'free_text': 'text with too many distinct values (identifier or free text)',
    'many_categories': 'text categories with more levels than max_categories',
    'date': 'dates or times (derive an age or interval instead)',
    'unreadable_numbers': 'numbers that could not be read safely (mixed units, ambiguous commas)',
    'duplicate': 'identical to an earlier kept column',
    'combined': 'merged into a combined column (combine_columns)',
    'imbalance': 'binary feature with a very rare value',
}


# ---------------------------------------------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------------------------------------------
def name_words(name):
    """Words of a column name: splits on non-alphanumerics, camelCase and letter/digit boundaries.
    'dischargeSarnatStage' -> ['discharge', 'sarnat', 'stage']; 'patient_ID' -> ['patient', 'id']."""
    s = re.sub(r'([a-z])([A-Z])', r'\1 \2', str(name))
    s = re.sub(r'([A-Za-z])([0-9])|([0-9])([A-Za-z])', lambda m: ' '.join(g for g in m.groups() if g), s)
    return [w for w in re.split(r'[^A-Za-z0-9]+', s.lower()) if w]


def binary_counts(series):
    """(minority count, majority/minority ratio) of a column with <= 2 recorded values; None for other columns."""
    vc = series.dropna().value_counts()
    if len(vc) > 2:
        return None
    n_min = int(vc.min()) if len(vc) == 2 else 0
    ratio = float(vc.max() / n_min) if n_min > 0 else float('inf')
    return n_min, ratio


def apply_drop_rules(feature_df, drop_features=None, max_missing=None, max_imbalance_ratio=None,
                     min_minority_count=None, keep=None):
    """Target-free drop rules for an already numeric table (the rules fibe() applies before selection).

    Returns (kept_df, log) with log = {'dropped_listed': [...], 'not_found': [...], 'dropped_missing': {col: fraction},
    'dropped_imbalance': {col: {'n_minority', 'ratio'}}}. Columns in `keep` are never dropped.
    """
    keep = set(keep or [])
    df = feature_df
    log = {'dropped_listed': [], 'not_found': [], 'dropped_missing': {}, 'dropped_imbalance': {}}
    for c in (drop_features or []):
        if c in keep:
            continue
        if c in df.columns:
            log['dropped_listed'].append(c)
        else:
            log['not_found'].append(c)
    df = df.drop(columns=log['dropped_listed'])
    if max_missing is not None:
        frac = df.isna().mean()
        too_many = [c for c in df.columns if frac[c] > max_missing and c not in keep]
        log['dropped_missing'] = {c: round(float(frac[c]), 4) for c in too_many}
        df = df.drop(columns=too_many)
    if max_imbalance_ratio is not None or min_minority_count is not None:
        for c in list(df.columns):
            if c in keep:
                continue
            bc = binary_counts(df[c])
            if bc is None:
                continue
            n_min, ratio = bc
            if (max_imbalance_ratio is not None and ratio >= max_imbalance_ratio) or \
               (min_minority_count is not None and n_min < min_minority_count):
                log['dropped_imbalance'][c] = {'n_minority': n_min, 'ratio': round(ratio, 2)}
        df = df.drop(columns=list(log['dropped_imbalance']))
    return df, log


def _normalise_missing(s, missing_tokens):
    if s.dtype != object and not pd.api.types.is_string_dtype(s):
        return s
    def fix(v):
        if isinstance(v, str):
            t = v.strip()
            return np.nan if t.lower() in missing_tokens else t
        return v
    return s.map(fix)


_NUM = r'[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?'
_RE_NUM = re.compile(rf'^{_NUM}$')
_RE_COMMA = re.compile(r'^[-+]?\d+,\d+$')
_RE_CENSORED = re.compile(rf'^([<>]=?|≤|≥)\s*({_NUM})$')
_RE_UNIT = re.compile(rf'^({_NUM})\s*([A-Za-zµμ%/][A-Za-zµμ%/0-9^·.*]*)$')
# a unit is two or more characters ('mm', 'kg', 'cm3') or one of these; single letters such as the 'A' / 'B' of
# '1A', '2B' are category codes, not units
SINGLE_CHAR_UNITS = {'%', 'g', 'm', 'l', 'L', 's', 'h', 'd', 'y'}
_RE_DATE = re.compile(r'^\s*(?:\d{4}[-/.]\d{1,2}(?:[-/.]\d{1,2})?|\d{1,2}[-/.]\d{1,2}[-/.]\d{2,4}|\d{1,2}[-/.]\d{4})'
                      r'(?:[ T]\d{1,2}:\d{2}(?::\d{2})?)?\s*$|^\s*\d{1,2}:\d{2}(?::\d{2})?\s*$')
_RE_PAIR = re.compile(rf'^\s*{_NUM}\s*(?:/|-|–|to)\s*{_NUM}\s*$')
_RE_LEADING_NUMBER = re.compile(r'^\s*([-+]?\d+(?:\.\d+)?)\s*(.*)$')


def _examples(values, n=3):
    vals = list(dict.fromkeys(map(str, values)))
    return ', '.join(repr(v) for v in vals[:n]) + (' ...' if len(vals) > n else '')


def parse_numeric(s, numeric_share=0.9, decimal='auto', censored='limit'):
    """Numeric version of a column, tolerant of the things exports do to numbers.

    A text column becomes numeric when at least `numeric_share` of its recorded values read as numbers, allowing
      * decimal commas ('2,35') - always with decimal=',', automatically with decimal='auto' when no value has a
        point and the digits after the comma are not all groups of three (which could be thousands);
      * one common unit after the number ('12.1 mm', '35 %'); mixed units ('12 mm', '1.2 cm') are not stripped;
      * censored values ('<0.1', '>100'): set to missing (censored='missing') or to the limit (censored='limit').
    The remaining values (e.g. a stray 'error' or 'see note') become missing and are reported.
    Returns (numeric Series or None, notes list, warnings list).
    """
    notes, warns = [], []
    if pd.api.types.is_bool_dtype(s):
        return s.astype(float), notes, warns
    if pd.api.types.is_numeric_dtype(s):
        out = s.astype(float)
    else:
        rec = s.dropna()
        if rec.empty:
            return pd.Series(np.nan, index=s.index, dtype=float), notes, warns
        txt = rec.map(lambda v: str(float(v)) if isinstance(v, bool) else str(v).strip())
        use_comma = decimal == ','
        if decimal == 'auto':
            comma = txt.str.match(_RE_COMMA)
            if comma.mean() >= numeric_share and not txt.str.contains(r'\.').any():
                frac = txt[comma].str.split(',').str[1].str.len()
                if (frac == 3).all():
                    warns.append("values like '1,234' could be decimal commas or thousands: pass decimal=',' "
                                 "if they are decimals")
                else:
                    use_comma = True
        if use_comma:
            txt = txt.str.replace(',', '.', regex=False)
            notes.append('decimal commas read as points')
        value = pd.Series(np.nan, index=txt.index, dtype=float)
        plain = txt.str.match(_RE_NUM)
        value[plain] = pd.to_numeric(txt[plain], errors='coerce')
        cens = txt.str.match(_RE_CENSORED) & ~plain
        unit = txt.str.match(_RE_UNIT) & ~plain & ~cens
        if unit.any():
            u = txt.str.extract(_RE_UNIT)[1]
            unit &= u.str.len().ge(2) | u.isin(SINGLE_CHAR_UNITS)
        units = txt[unit].str.extract(_RE_UNIT)[1].str.lower()
        unit_ok = unit & False
        if unit.any():
            if units.nunique() == 1:
                unit_ok = unit
                value[unit] = pd.to_numeric(txt[unit].str.extract(_RE_UNIT)[0], errors='coerce')
                notes.append(f"unit '{units.iloc[0]}' removed")
            else:
                warns.append(f"mixed units not converted: {_examples(units.unique())}")
        numeric_like = plain | cens | unit_ok
        if numeric_like.mean() < numeric_share:
            pair = txt.str.match(_RE_PAIR) & ~txt.str.match(_RE_DATE)
            if pair.mean() >= numeric_share and (txt[pair].str.contains('/').any() or txt.nunique() > 30):
                return None, [], [f"two numbers per value ({_examples(txt[pair])}), e.g. blood pressure or a range: "
                                  f"split it into two columns"]
            # labels such as '1A', '2B' carry no unit (single letters are codes), so they fall through to categories;
            # real but mixed units ('12 mm', '1.2 cm') keep their warning
            return None, [], warns
        if cens.any():
            if censored == 'limit':
                value[cens] = pd.to_numeric(txt[cens].str.extract(_RE_CENSORED)[1], errors='coerce')
                warns.append(f"{int(cens.sum())} censored values ({_examples(txt[cens])}) set to their limit; "
                             f"censored='missing' sets them to missing instead")
            else:
                warns.append(f"{int(cens.sum())} censored values ({_examples(txt[cens])}) set to missing; "
                             f"censored='limit' keeps the limit instead")
        other = ~numeric_like
        if other.any():
            warns.append(f"{int(other.sum())} non-numeric values set to missing: {_examples(txt[other])}")
        out = pd.Series(np.nan, index=s.index, dtype=float)
        out[rec.index] = value.to_numpy()
    inf = np.isinf(out)
    if inf.any():
        warns.append(f'{int(inf.sum())} infinite values set to missing')
        out = out.where(~inf)
    return out, notes, warns


# ordered scales recognised in text categories (case-insensitive); levels outside the list stop the match
ORDERED_SCALES = [
    ['none', 'mild', 'moderate', 'severe'], ['absent', 'mild', 'moderate', 'severe'],
    ['normal', 'mild', 'moderate', 'severe'], ['none', 'minimal', 'mild', 'moderate', 'severe', 'very severe'],
    ['low', 'medium', 'high'], ['low', 'moderate', 'high'], ['very low', 'low', 'moderate', 'high', 'very high'],
    ['never', 'rarely', 'sometimes', 'often', 'always'], ['never', 'sometimes', 'often', 'always'],
    ['strongly disagree', 'disagree', 'neutral', 'agree', 'strongly agree'],
    ['strongly disagree', 'disagree', 'neither agree nor disagree', 'agree', 'strongly agree'],
    ['poor', 'fair', 'good', 'very good', 'excellent'], ['poor', 'fair', 'good', 'excellent'],
    ['negative', 'trace', 'positive'], ['mild', 'moderate', 'severe'], ['small', 'medium', 'large'],
]
_ROMAN = {'i': 1, 'ii': 2, 'iii': 3, 'iv': 4, 'v': 5, 'vi': 6, 'vii': 7, 'viii': 8, 'ix': 9, 'x': 10}


def label_order(labels):
    """An order for text labels when the labels themselves give one, else None. Returns (sorted labels, how).
    Recognised: a leading number ('0', '1A', '2B', '3 - severe'); a shared word before a number or a Roman numeral
    ('Grade 1' .. 'Grade 3', 'Stage I' .. 'Stage IV'); a known ordered scale (none / mild / moderate / severe ...)."""
    labs = [str(l) for l in labels]
    low = [l.strip().lower() for l in labs]
    if all(_RE_LEADING_NUMBER.match(l) for l in labs):
        key = lambda l: (float(_RE_LEADING_NUMBER.match(l).group(1)), _RE_LEADING_NUMBER.match(l).group(2).lower())
        return sorted(labs, key=key), 'ordered by leading number'
    for pattern, conv in ((r'^(.*?)\s*(\d+(?:\.\d+)?)([a-z]?)$', float),          # 'grade 1', 'grade3', 'week 12'
                          (r'^(?:(.*\S)\s+)?([ivx]+)([abc]?)$', _ROMAN.get)):     # 'i', 'ii', 'stage iv', 'stage iia'
        m = [re.match(pattern, l) for l in low]
        if all(m) and len({(x.group(1) or '').strip() for x in m}) == 1 and \
                all(conv(x.group(2)) is not None for x in m):
            order = sorted(range(len(labs)), key=lambda i: (conv(m[i].group(2)), m[i].group(3)))
            pre = (m[0].group(1) or '').strip()
            how = f"ordered by the number after '{pre}'" if pre else 'ordered by Roman numeral'
            return [labs[i] for i in order], how
    for scale in ORDERED_SCALES:
        if set(low) <= set(scale):
            return sorted(labs, key=lambda l: scale.index(l.strip().lower())), 'ordered scale: ' + ' < '.join(
                x for x in scale if x in set(low))
    return None


ID_WORDS = {'id', 'mrn', 'number', 'num', 'no', 'code', 'key', 'index', 'accession'}
CATEGORY_WORDS = {'site', 'center', 'centre', 'hospital', 'clinic', 'institution', 'inst', 'facility', 'country',
                  'region', 'scanner', 'vendor', 'manufacturer', 'device', 'batch', 'plate', 'race', 'ethnicity',
                  'group', 'cohort'}


def _numeric_checks(x, n_rows, missing_codes, name=''):
    """Report-only checks of a numeric column: missing-value codes and identifier-like columns."""
    warns = []
    rec = x.dropna()
    if rec.empty:
        return warns
    if missing_codes is None:
        for code in SUSPECT_MISSING_CODES:
            hit = rec == code
            if hit.any() and (~hit).any():
                rest = rec[~hit]
                # clearly apart from the real values: negative code with no other negatives, or a positive
                # code more than twice the largest real value
                if (code < 0 and rest.min() >= 0) or (code > 0 and code > 2 * rest.max() and rest.max() > 0):
                    warns.append(f'{code} ({int(hit.sum())} rows) lies outside the other values: a missing-value '
                                 f'code? Pass numeric_missing_codes=[{code}]')
    integer = np.allclose(rec, np.round(rec))
    span = rec.max() - rec.min() + 1
    words = set(name_words(name))
    in_row_order = len(rec) > 2 and abs(pd.Series(rec.to_numpy()).corr(pd.Series(np.arange(len(rec))),
                                                                          method='spearman')) >= 0.9
    if integer and len(rec) >= 20 and rec.nunique() >= 0.95 * len(rec) and \
            ((span <= 2 * len(rec) and in_row_order) or words & ID_WORDS):
        warns.append('(almost) every value is a different whole number' +
                     (', counting up with the rows' if in_row_order else '') +
                     (' and the name suggests an ID' if words & ID_WORDS else '') +
                     ': an ID or row / time index? Add it to drop_features if it is not a measurement')
    elif integer and 2 < rec.nunique() <= 60 and words & CATEGORY_WORDS:
        warns.append(f'{rec.nunique()} whole-number codes and the name suggests categories (site, group, ...): numbers '
                     f'imply an order and spacing; use category_maps / one-hot coding or leave it out')
    return warns


def _yes_no(s):
    """0/1 version of a yes/no or true/false text column, else None."""
    rec = s.dropna()
    if rec.empty:
        return None
    low = rec.map(lambda v: str(v).strip().lower())
    if not low.isin(TRUE_VALUES + FALSE_VALUES).all():
        return None
    out = pd.Series(np.nan, index=s.index, dtype=float)
    out[rec.index] = low.isin(TRUE_VALUES).astype(float)
    return out


def _kind(s):
    rec = s.dropna()
    n = rec.nunique()
    if n <= 2:
        return 'binary'
    if np.allclose(rec, np.round(rec)) and n <= 10:
        return 'ordinal'
    return 'continuous'


# ---------------------------------------------------------------------------------------------------------------
# Full curation
# ---------------------------------------------------------------------------------------------------------------
class CurationResult:
    """Output of curate(): `.data` (curated numeric table), `.report` (one row per input column), `.mappings`
    ({column: {original label: code}}), `.dropped` (list of dropped columns), `.settings`."""

    def __init__(self, data, report, mappings, settings):
        self.data = data
        self.report = report
        self.mappings = mappings
        self.settings = settings

    @property
    def dropped(self):
        return self.report.loc[self.report['action'] == 'dropped', 'feature'].tolist()

    def summary(self):
        r = self.report
        lines = [f"{len(r)} input columns -> {self.data.shape[1]} kept, {len(self.dropped)} dropped"]
        for key, text in REASONS.items():
            cols = r.loc[r['reason'] == key, 'feature'].tolist()
            if cols:
                lines.append(f"  dropped, {text} ({len(cols)}): {', '.join(map(str, cols))}")
        recoded = r.loc[r['action'] == 'recoded', 'feature'].tolist()
        if recoded:
            lines.append(f"  text recoded to numbers ({len(recoded)}): {', '.join(map(str, recoded))}")
        warned = r.loc[r['warning'] != '', ['feature', 'warning']]
        if len(warned):
            lines.append(f"  check by hand ({len(warned)}):")
            lines += [f"    {f}: {w}" for f, w in warned.itertuples(index=False)]
        corr = r.loc[r['correlated_with'] != '', ['feature', 'correlated_with']]
        if len(corr):
            lines.append(f"  highly correlated pairs (kept, check by hand): {len(corr)} features, see report")
        return '\n'.join(lines)

    def __repr__(self):
        return f"CurationResult({self.summary()})"

    def save(self, output_dir, name='curated'):
        """Write <name>_data.csv, <name>_report.csv and <name>_mappings.csv (and an .xlsx with all three
        sheets when openpyxl is installed). Returns the folder."""
        os.makedirs(output_dir, exist_ok=True)
        self.data.to_csv(os.path.join(output_dir, f'{name}_data.csv'), index=False)
        self.report.to_csv(os.path.join(output_dir, f'{name}_report.csv'), index=False)
        maps = pd.DataFrame([(c, k, v) for c, m in self.mappings.items() for k, v in m.items()],
                            columns=['feature', 'original', 'code'])
        maps.to_csv(os.path.join(output_dir, f'{name}_mappings.csv'), index=False)
        try:
            with pd.ExcelWriter(os.path.join(output_dir, f'{name}_report.xlsx')) as xw:
                self.report.to_excel(xw, sheet_name='report', index=False)
                maps.to_excel(xw, sheet_name='mappings', index=False)
                pd.DataFrame(list(self.settings.items()), columns=['setting', 'value']).astype(str).to_excel(
                    xw, sheet_name='settings', index=False)
        except ImportError:
            pass
        return output_dir


def curate(feature_df, *, drop_features=None, keep=None, missing_values=DEFAULT_MISSING_VALUES,
           max_missing=0.40, max_imbalance_ratio=10, min_minority_count=None, max_categories=30,
           rare_category_share=0.8, category_maps=None, encoding='ordinal', drop_keywords=None,
           correlation_threshold=0.9, impute=False, numeric_share=0.9, decimal='auto', censored='limit',
           numeric_missing_codes=None, min_level_count=5, drop_patterns=None, drop_duplicates=True,
           combine_columns=None, verbose=True):
    """Curate a raw feature table (no target column) for FIBE.

    Parameters
    ----------
    feature_df : DataFrame of features only. It is not modified.
    drop_features : columns to drop (e.g. outcomes, identifiers, variables excluded on clinical grounds).
    keep : columns never dropped by any rule (e.g. a fixed feature such as MRI score).
    missing_values : text values treated as missing (case-insensitive, surrounding spaces ignored).
    max_missing : drop features with a larger missing fraction (0.40 = lab rule). None = off.
    max_imbalance_ratio : drop binary features whose majority/minority count ratio is >= this (10 = lab rule).
    min_minority_count : drop binary features whose rarer value is recorded fewer times than this. None = off.
    max_categories : text columns with more distinct values are dropped: as 'free_text' when most values are
        different (identifiers, notes), as 'many_categories' when values repeat (e.g. 40 sites; pass the column in
        `keep` to code it anyway). Numeric columns are never subject to this rule, however many values they have.
    numeric_share : a text column is read as numeric when at least this share of its recorded values are numbers
        (0.9); the rest become missing and are reported. See parse_numeric() for decimal commas, units, '<0.1'.
    decimal : 'auto' (detect decimal commas), '.' or ','.
    censored : '<0.1' / '>100' style values (below / above a detection limit): 'limit' (default: use the limit, so
        'below detection' stays low and is reported) or 'missing'. Setting them to missing throws away that the
        value was low and can leave a heavily censored lab variable mostly missing.
    min_level_count : text-category levels recorded fewer times than this become missing (e.g. 1 'ambiguous' sex
        among 'male' / 'female'), when at least two levels remain; reported. None = off.
    drop_patterns : regular expressions; columns whose name matches any are dropped as 'listed' (e.g. '^20-' for
        every follow-up form, r'(?i)date|time'). Use it to keep outcome and post-outcome variables out.
    drop_duplicates : drop a column whose values are identical to an earlier kept column (reason 'duplicate').
    combine_columns : {new column: [source 1, source 2, ...]}: the new column takes, row by row, the first recorded
        value in that order (e.g. {'chorioamnionitis': ['histologicChorio', 'clinicalChorio']}: histologic where it
        was examined, else clinical). The sources are dropped (reason 'combined'); the report says how many values
        came from each source.
    numeric_missing_codes : numbers that mean 'missing' in this export, e.g. [-999, -99]; replaced by missing.
        Without it, typical codes lying outside a column's other values are only reported as warnings.
    rare_category_share : for text columns with > 2 categories, if the two most common categories hold at least
        this share of recorded values, the rest are pooled into 'Other' (v1 behaviour, threshold 0.8). None = off.
    category_maps : {column: {label: code}} to set codes yourself (labels not in the map become missing).
    encoding : 'ordinal' (one numeric code per category, most common first) or 'onehot' (one 0/1 column per
        category; can create rare binary columns, which the imbalance rule may then drop).
    drop_keywords : words that mark a column for dropping when they appear as a whole word of its name, e.g.
        fibe.curation.ID_DATE_KEYWORDS. Default None: names are never used to drop columns.
    correlation_threshold : report (never drop) pairs of kept numeric features with |Spearman rho| >= this.
    impute : if True, fill remaining missing values with the median / mode of the WHOLE table. Leave False for
        FIBE, which imputes inside each training split; True is only for using the table elsewhere.

    Returns
    -------
    CurationResult with .data, .report, .mappings, .summary(), .save(folder)
    """
    if not isinstance(feature_df, pd.DataFrame):
        raise TypeError('curate() expects a pandas DataFrame')
    if encoding not in ('ordinal', 'onehot'):
        raise ValueError("encoding must be 'ordinal' or 'onehot'")
    settings = dict(drop_features=drop_features, keep=keep, missing_values=missing_values, max_missing=max_missing,
                    numeric_share=numeric_share, decimal=decimal, censored=censored,
                    numeric_missing_codes=numeric_missing_codes, min_level_count=min_level_count,
                    drop_patterns=drop_patterns, drop_duplicates=drop_duplicates, combine_columns=combine_columns,
                    max_imbalance_ratio=max_imbalance_ratio, min_minority_count=min_minority_count,
                    max_categories=max_categories, rare_category_share=rare_category_share,
                    category_maps=category_maps, encoding=encoding, drop_keywords=drop_keywords,
                    correlation_threshold=correlation_threshold, impute=impute)
    keep = set(keep or [])
    drop_features = set(drop_features or [])
    missing_tokens = {str(v).strip().lower() for v in (missing_values or ())}
    drop_keywords = {k.lower() for k in (drop_keywords or ())}
    category_maps = category_maps or {}
    missing_cols = sorted((drop_features | keep) - set(feature_df.columns), key=str)
    if missing_cols:
        warnings.warn(f"curate(): columns not in the table: {missing_cols}")

    rows, out_cols, mappings = [], {}, {}
    n = len(feature_df)
    combined_from, combine_notes = {}, {}
    if combine_columns:
        feature_df = feature_df.copy()
        for new_col, sources in combine_columns.items():
            absent = [c for c in sources if c not in feature_df.columns]
            if absent:
                raise ValueError(f'combine_columns[{new_col!r}]: columns not in the table: {absent}')
            parts = [_normalise_missing(feature_df[c], missing_tokens) for c in sources]
            merged = pd.Series(np.nan, index=feature_df.index, dtype=object)
            counts = []
            for c, part in zip(sources, parts):
                fill = merged.isna() & part.notna()
                merged[fill] = part[fill]
                counts.append(f'{int(fill.sum())} from {c}')
            feature_df[new_col] = merged.infer_objects()
            combine_notes[new_col] = 'first recorded of ' + ' > '.join(map(str, sources)) + ' (' + ', '.join(counts) + ')'
            for c in sources:
                if c != new_col:
                    combined_from[c] = new_col
    for col in feature_df.columns:
        raw = _normalise_missing(feature_df[col].copy(), missing_tokens)
        row = {'feature': col, 'input_type': 'numeric' if pd.api.types.is_numeric_dtype(feature_df[col]) else 'text',
               'n_missing': int(raw.isna().sum()), 'missing_fraction': round(float(raw.isna().mean()), 4) if n else 0.0,
               'n_unique': int(raw.nunique(dropna=True)), 'kind': '', 'minority_count': np.nan,
               'imbalance_ratio': np.nan, 'action': 'kept', 'reason': '', 'detail': '', 'warning': '',
               'correlated_with': ''}
        rows.append(row)
        protected = col in keep

        def drop(reason, detail=''):
            row.update(action='dropped', reason=reason, detail=detail)

        if col in combined_from:
            drop('combined', f'into {combined_from[col]}'); continue

        if col in drop_features and not protected:
            drop('listed'); continue
        if drop_patterns and not protected:
            hit = next((pat for pat in drop_patterns if re.search(pat, str(col))), None)
            if hit is not None:
                drop('listed', f'name matches {hit!r}'); continue
        if drop_keywords and not protected:
            hit = drop_keywords.intersection(name_words(col))
            if hit:
                drop('keyword', ', '.join(sorted(hit))); continue
        if row['n_unique'] <= 1 and not protected:
            drop('constant'); continue
        if max_missing is not None and row['missing_fraction'] > max_missing and not protected:
            drop('missing', f"{row['missing_fraction']:.0%} missing"); continue

        # ---- convert to numbers -------------------------------------------------------------------------
        if col in category_maps:
            mapping = category_maps[col]
            values = raw.map(lambda v: mapping.get(v, np.nan) if not pd.isna(v) else np.nan).astype(float)
            unmapped = int(raw.notna().sum() - values.notna().sum())
            mappings[col] = dict(mapping)
            row.update(action='recoded', detail=f'user map; {unmapped} unmapped labels set to missing' if unmapped
                       else 'user map')
            new_cols = {col: values}
        else:
            num, notes, warns = parse_numeric(raw, numeric_share, decimal, censored)
            yn = None if num is not None else _yes_no(raw)
            if num is not None:
                if numeric_missing_codes:
                    hit = num.isin(numeric_missing_codes)
                    if hit.any():
                        notes.append(f'{int(hit.sum())} missing-value codes {sorted(set(num[hit]))} set to missing')
                        num = num.where(~hit)
                warns += _numeric_checks(num, n, numeric_missing_codes, col)
                if notes:
                    row.update(action='recoded' if row['input_type'] == 'text' else 'kept', detail='; '.join(notes))
                row['warning'] = '; '.join(warns)
                frac = float(num.isna().mean()) if n else 0.0
                if max_missing is not None and frac > max_missing and not protected:
                    drop('missing', f'{frac:.0%} missing after reading the numbers'); continue
                new_cols = {col: num}
            elif warns and not protected:
                drop('unreadable_numbers', '; '.join(warns) + '; fix the column in the source table')
                continue
            elif yn is not None:
                mappings[col] = {'yes/true': 1, 'no/false': 0}
                row.update(action='recoded', detail='yes/true -> 1, no/false -> 0')
                new_cols = {col: yn}
            else:
                text = raw.astype(object)
                rec_txt = text.dropna().astype(str)
                vc = rec_txt.value_counts()
                is_date = rec_txt.str.match(_RE_DATE)
                if len(vc) > 2 and is_date.mean() >= 0.5 and not protected:
                    other = rec_txt[~is_date]
                    drop('date', f'e.g. {_examples(rec_txt[is_date])}' +
                         (f'; {len(other)} other values, e.g. {_examples(other)}' if len(other) else '')); continue
                if len(vc) > max_categories and not protected:
                    if len(vc) > 0.5 * len(rec_txt):
                        drop('free_text', f'{len(vc)} distinct values in {len(rec_txt)} rows, e.g. {_examples(rec_txt)}')
                    else:
                        drop('many_categories', f'{len(vc)} categories > max_categories={max_categories}; '
                                                f'pass keep=[...] to code it anyway, or group the levels yourself')
                    continue
                text = text.map(lambda v: v if pd.isna(v) else str(v))
                order = label_order(vc.index) if len(vc) > 2 else None
                v1_note = ''
                if (order is None and rare_category_share is not None and len(vc) > 2
                        and vc.iloc[:2].sum() >= rare_category_share * vc.sum()):
                    top2 = list(vc.index[:2])
                    pooled_v1 = vc.drop(top2)
                    v1_note = (f"levels outside the two most common pooled into 'Other' ({int(pooled_v1.sum())}, "
                               f"rare_category_share): " + ', '.join(f'{lab!r} ({c})' for lab, c in
                                                                     list(pooled_v1.items())[:8]))
                    text = text.map(lambda v: v if pd.isna(v) or v in top2 else 'Other')
                    vc = text.dropna().value_counts()
                    # order: the two main categories first, 'Other' last (as v1)
                    vc = pd.concat([vc.drop('Other'), vc[['Other']]]) if 'Other' in vc.index else vc
                rare = [lab for lab, cnt in vc.items() if cnt < min_level_count] if min_level_count else []
                notes_txt = v1_note
                if rare and len(vc) - len(rare) >= 2 and len(vc) > 2 and order is None:
                    listed = ', '.join(f'{lab!r} ({vc[lab]})' for lab in rare[:8]) + (' ...' if len(rare) > 8 else '')
                    pooled = int(vc[rare].sum())
                    if len(rare) > 1 and pooled >= min_level_count and 'Other' not in vc.index:
                        text = text.map(lambda v: 'Other' if v in rare else v)
                        notes_txt = f"rare levels pooled into 'Other' ({pooled}): {listed}"
                    else:
                        text = text.map(lambda v: np.nan if v in rare else v)
                        notes_txt = f"rare levels set to missing: {listed}"
                    vc = text.dropna().value_counts()
                if order is None and len(vc) > 2:
                    order = label_order(vc.index)
                natural = order is not None
                if natural:
                    vc = vc[order[0]]
                if len(vc) == 2:
                    # binary text: most common -> 0, rarer -> 1
                    mapping = {vc.index[0]: 0, vc.index[1]: 1}
                    new_cols = {col: text.map(lambda v: mapping.get(v, np.nan)).astype(float)}
                elif encoding == 'onehot':
                    mapping = {lab: f'{col}={lab}' for lab in vc.index}
                    new_cols = {name: text.map(lambda v, lab=lab: np.nan if pd.isna(v) else float(v == lab))
                                for lab, name in mapping.items()}
                else:
                    mapping = {lab: i for i, lab in enumerate(vc.index)}
                    new_cols = {col: text.map(lambda v: mapping.get(v, np.nan)).astype(float)}
                    if not natural:
                        row['warning'] = ('codes follow frequency, not an order: if the categories are ordered '
                                          '(e.g. education) pass category_maps; if not, consider encoding="onehot"')
                mappings[col] = mapping
                how = ('two categories: most common -> 0' if len(vc) == 2 else
                       f'{len(mapping)} categories, ' + (order[1] if natural else f'{encoding}, codes by frequency'))
                if notes_txt:
                    row['warning'] = '; '.join(filter(None, [row['warning'], notes_txt]))
                row.update(action='recoded', detail='; '.join(filter(None, [how, notes_txt])))

        # ---- imbalance rule on the numeric result ----------------------------------------------------------
        first = next(iter(new_cols.values()))
        row['kind'] = _kind(first) if first.notna().any() else 'empty'
        bc = binary_counts(first)
        if bc is not None:
            row['minority_count'], row['imbalance_ratio'] = bc[0], round(bc[1], 2)
        if len(new_cols) == 1 and bc is not None and not protected and (
                (max_imbalance_ratio is not None and bc[1] >= max_imbalance_ratio) or
                (min_minority_count is not None and bc[0] < min_minority_count)):
            drop('imbalance', f'minority {bc[0]}, ratio {bc[1]:.1f}'); continue
        if len(new_cols) > 1:   # one-hot: apply the imbalance rule per indicator column
            for name in list(new_cols):
                bc2 = binary_counts(new_cols[name])
                if not protected and bc2 is not None and (
                        (max_imbalance_ratio is not None and bc2[1] >= max_imbalance_ratio) or
                        (min_minority_count is not None and bc2[0] < min_minority_count)):
                    del new_cols[name]
            if not new_cols:
                drop('imbalance', 'every category indicator is rare'); continue
            row['detail'] += f"; columns kept: {', '.join(new_cols)}"
        out_cols.update(new_cols)

    data = pd.DataFrame(out_cols, index=feature_df.index)
    report = pd.DataFrame(rows)
    for new_col, note in combine_notes.items():
        i = report.index[report['feature'] == new_col]
        if len(i):
            report.loc[i[0], 'detail'] = '; '.join(filter(None, [note, report.loc[i[0], 'detail']]))
    if drop_duplicates and data.shape[1] > 1:
        hashes = {}
        pos = {f: i for i, f in enumerate(report['feature'])}
        for c in list(data.columns):
            h = (int(pd.util.hash_pandas_object(data[c], index=False).sum()), int(data[c].isna().sum()))
            if h in hashes and data[c].equals(data[hashes[h]]) and c not in keep and c in pos:
                i = report.index[pos[c]]
                report.loc[i, ['action', 'reason', 'detail']] = ['dropped', 'duplicate', f'same values as {hashes[h]}']
                data = data.drop(columns=c)
            else:
                hashes.setdefault(h, c)

    # ---- correlated pairs (report only) ---------------------------------------------------------------------
    if correlation_threshold is not None and 1 < data.shape[1] <= 5000:
        rho = np.abs(data.corr(method='spearman', min_periods=10).to_numpy())
        np.fill_diagonal(rho, 0)
        names = list(data.columns)
        feature_pos = {f: i for i, f in enumerate(report['feature'])}
        for i, c in enumerate(names):
            hits = np.where(np.nan_to_num(rho[i]) >= correlation_threshold)[0]
            if len(hits):
                base = c if c in feature_pos else str(c).split('=')[0]
                if base in feature_pos:
                    idx = report.index[feature_pos[base]]
                    partners = [f'{names[j]} ({rho[i, j]:.2f})' for j in hits]
                    prev = report.at[idx, 'correlated_with']
                    report.at[idx, 'correlated_with'] = '; '.join(filter(None, [prev] + partners))
    elif correlation_threshold is not None and data.shape[1] > 5000:
        warnings.warn('curate(): more than 5000 columns, correlated pairs not reported')

    if impute:
        warnings.warn('curate(impute=True) fills missing values with statistics of the whole table; do not use the '
                      'result for FIBE selection (fibe() imputes inside each training split).')
        for c in data.columns:
            if data[c].isna().any():
                rec = data[c].dropna()
                fill = rec.mode().iloc[0] if rec.nunique() <= 2 else rec.median()
                data[c] = data[c].fillna(fill)

    result = CurationResult(data, report, mappings, settings)
    if verbose:
        print(result.summary())
    return result
