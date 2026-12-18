"""docs/fibe_voting.svg: the FIBE 1.1 voting methods on one worked example (5 outer-fold lists)."""
import sys
from collections import Counter

from svgkit import SVG

LISTS = [['A', 'B', 'C', 'D'], ['A', 'C'], ['B', 'A', 'D'], ['A', 'B', 'E', 'C', 'F'], ['C', 'A']]
N = len(LISTS)
COL = {'A': '#4C78A8', 'B': '#F58518', 'C': '#54A24B', 'D': '#B279A2', 'E': '#9D755D', 'F': '#79706E'}

# the rules, computed exactly as fibe_functions does
count = Counter(f for l in LISTS for f in l)
Km = max(len(l) for l in LISTS)
weight = Counter()
for l in LISTS:
    for i, f in enumerate(l):
        weight[f] += Km - i
strict_n, loose_n = round(0.6 * N), round(0.4 * N)
strict = [f for f in count if count[f] >= strict_n]
loose = [f for f in count if count[f] >= loose_n]
weighted = [f for f, w in sorted(weight.items(), key=lambda x: -x[1]) if w >= Km]
weighted += [f for f in strict if f not in weighted]
union = [f for f, _ in sorted(count.items(), key=lambda x: -x[1])]
mean_len = sum(count.values()) // N
conditional = strict if len(strict) >= 2 / 3 * mean_len else loose

W, H = 1040, 790
s = SVG(W, H)
s.text(30, 38, 'Voting: from N fold lists to one feature set', size=22, bold=True, color='#222')
s.text(30, 60, f'Worked example with N = {N} outer folds. Every number below follows the rules in fibe_functions.py.',
       size=12.5, color='#555')


def chip(x, y, f, small=False, faded=False):
    w = 26 if small else 30
    op = ' opacity="0.25"' if faded else ''
    s.add(f'<rect x="{x}" y="{y}" width="{w}" height="22" rx="4" fill="{COL[f]}"{op}/>')
    s.text(x + w / 2, y + 16, f, size=13, bold=True, color='#FFFFFF', anchor='middle')
    return w


# ---- left: fold lists with position weights
s.box(30, 80, 400, 272, 'search', 'Ordered FI/BE list of each outer fold', [], r=10)
s.text(46, 122, f'position weight = Km - position, Km = longest list = {Km}', size=12, color='#555')
for r, l in enumerate(LISTS):
    y = 134 + r * 40
    s.text(46, y + 16, f'fold {r + 1}', size=12.5, color='#333')
    x = 100
    for i, f in enumerate(l):
        chip(x, y, f)
        s.text(x + 15, y + 33, f'{Km - i}', size=10, color='#777', anchor='middle')
        x += 52
s.text(46, 344, 'small numbers = weight of that position', size=11, color='#777', italic=True)

# ---- middle: tally
s.box(450, 80, 260, 272, 'vote', 'Tally over the 5 lists', [], r=10)
s.text(470, 122, 'feature', size=12, bold=True)
s.text(570, 122, 'folds', size=12, bold=True, anchor='middle')
s.text(650, 122, 'weight', size=12, bold=True, anchor='middle')
for r, f in enumerate(union):
    y = 136 + r * 33
    chip(478, y, f, small=True)
    s.text(570, y + 16, f'{count[f]}', size=13, anchor='middle')
    s.text(650, y + 16, f'{weight[f]}', size=13, anchor='middle', bold=weight[f] >= Km)
s.text(466, 344, f'bold weight = passes the weighted threshold ({Km})', size=11, color='#777', italic=True)

# ---- right: notes
s.box(730, 80, 280, 272, 'plain', 'What the example shows', [
    f'D is kept by weighted voting although', f'only 2 of 5 folds chose it: its weight',
    f'{weight["D"]} reaches Km = {Km}. One longer fold list', 'raises Km and the threshold for',
    'every feature.', '', 'A fold\'s first feature always gets',
    f'weight Km, so it always passes.', '', 'Strict and loose ignore the order', 'within a list.'],
    size=12, title_size=13)

# ---- methods table
rows = [
    ('weighted', 'default', f'summed weight >= Km ({Km}), or chosen in >= {strict_n} folds', weighted),
    ('strict', '', f'chosen in >= 0.6 N = {strict_n} folds', strict),
    ('loose', '', f'chosen in >= 0.4 N = {loose_n} folds', loose),
    ('union', '', 'every feature any fold chose, most frequent first', union),
    ('conditional', '', f'strict if >= 2/3 x mean list length ({mean_len}) pass; else loose, '
                        'or union if loose keeps <= 2', conditional),
    ('best-fold', '', 'the one fold list with the best mean score on the other folds', None),
    ('2-stage-selection-with-union', '', 'FI/BE again on the stage-1 union with new folds (seed + 1000); '
                                         'union of stage 2', None),
    ('2-stage-...-weighted-voting', '', 'as above; weighted vote over all 2N lists of both stages', None),
    ('2-stage-...-stage2-weighted-voting', '', 'as above; weighted vote over the N stage-2 lists', None),
]
y0 = 374
s.text(30, y0 + 14, 'voting_strictness', size=13, bold=True)
s.text(300, y0 + 14, 'rule', size=13, bold=True)
s.text(780, y0 + 14, 'result in the example', size=13, bold=True)
s.add(f'<line x1="30" y1="{y0 + 24}" x2="1010" y2="{y0 + 24}" stroke="#BBB"/>')
for r, (name, tag, rule, res) in enumerate(rows):
    y = y0 + 34 + r * 38
    if r % 2 == 0:
        s.add(f'<rect x="26" y="{y - 4}" width="988" height="36" fill="#FAFAFA"/>')
    s.text(30, y + 17, name, size=12.5, mono=True, bold=(tag == 'default'))
    if tag:
        s.text(30 + 7.6 * len(name) + 8, y + 17, '(default)', size=11.5, color='#9C4F8A', italic=True)
    s.text(300, y + 17, rule, size=12)
    if res is None:
        s.text(780, y + 17, 'needs the data (rescoring or a 2nd search)', size=11.5, color='#777', italic=True)
    else:
        x = 780
        for f in res:
            x += chip(x, y + 2, f, small=True) + 4

s.text(30, H - 22, 'Fixed features are never voted on: they are added in front of the result. The final set is then '
       'scored on new folds (eval_seed) and fitted on all rows for the saved model.', size=11.5, color='#555')
open(sys.argv[1], 'w', encoding='utf-8').write(s.render())
print('weighted', weighted, 'strict', strict, 'loose', loose, 'union', union, 'conditional', conditional)
