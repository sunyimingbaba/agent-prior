"""Match twelve natural training pairs under a preset attribute-diversity constraint."""
import argparse
from collections import defaultdict
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
PREVIOUS = HERE.parent / 'E3_先验选答的双向召回对照_20261130'
sys.path.insert(0, str(PREVIOUS))
from independent.select_jointly import choose, visible_scores, TOL
from select_and_evaluate import ROWS, digest, gold_mask, load_panel, read, reciprocal_ranks, redistribute, save


def strict_rewards(panel, i, hidden, even):
    row, record = panel['rows'][i], panel['scores'][i]
    score = np.array(record['text_scores'])[:, :4]
    margin = score[:, ::2] - score[:, 1::2]
    count = (margin > 0).sum(1)
    weak = margin.min(1)
    r2 = np.array(record['r2'])
    top = r2 == r2.max()
    signal = np.where((count * top.sum() > count[top].sum()) | top, weak, weak.min())
    neg = ~even & ~hidden
    neg[row['native_ids']] = False
    alts = [k for k in row['alt_ids'] if not hidden[k]]
    ranks = reciprocal_ranks(panel['sims'][i], alts, neg)
    return redistribute(r2, signal, ranks), count


def replay(indices, panel, choices, strict_scores, details, visible, gold):
    full = panel['sims']
    rows = panel['rows']
    strict = [c['strict'] for c in choices]
    gallery = full[np.arange(len(rows)), strict][:, visible].copy()
    before = visible_scores(gallery, gold)
    current = before.copy()
    decisions = []
    for i in sorted(indices, key=lambda j: rows[j]['rgb_sha256']):
        d = choices[i]
        winner = d['strict']
        best = current.copy()
        for k in d['allowed']:
            gallery[i] = full[i, k, visible]
            v = visible_scores(gallery, gold)
            if (v[1:] >= current[1:] - TOL).all() and v[0] > best[0] + TOL:
                best, winner = v, k
        gallery[i] = full[i, winner, visible]
        decisions.append(dict(image=rows[i]['image'],pair=rows[i]['pair'],rgb=rows[i]['rgb_sha256'],
            attribute=rows[i]['attribute'],r2=d['R2'],strict=d['strict'],new=winner,
            new_effective=bool(strict_scores[i][winner] < strict_scores[i][d['strict']]),
            strict_detail=details[i],visible_mR_gain=float(best[0]-current[0])))
        current = best
    return dict(attributes=len({d['attribute'] for d in decisions}), images=len(decisions),
                pairs=len({d['pair'] for d in decisions}), strict_detail_groups=sum(d['strict_detail'] for d in decisions),
                new_effective_groups=sum(d['new_effective'] for d in decisions),
                visible_before=before.tolist(), visible_after=current.tolist(), selected_images=decisions)


def main(cache, scores, output):
    with np.load(cache/'bank.npz') as b:
        even = b['even']
        panels = [load_panel(k, cache, scores, b['features']) for k in ROWS]
    panel = {k: sum((p[k] for p in panels), []) for k in ('rows','scores')}
    panel.update({k: np.concatenate([p[k] for p in panels]) for k in ('ids','sims')})
    ids = panel['ids']
    hidden = np.zeros_like(even)
    hidden[ids] = True
    hidden[even] = False
    hidden[ids[:, 0]] = False
    visible = np.unique(ids)
    visible = visible[~hidden[visible]]
    gold = gold_mask(ids,visible)
    choices, baseline = choose(panel, even, hidden)
    by_pair = defaultdict(list)
    by_attr = defaultdict(list)
    strict = []
    details = []
    joint = []
    rows = panel['rows']
    for i, (r,c) in enumerate(zip(rows, choices)):
        weights, ab = strict_rewards(panel,i,hidden,even)
        strict.append(weights)
        assert weights.argmax() == c['strict']
        joint.append(bool(weights[c['new']] < weights[c['strict']]))
        details.append(bool(c['R2'] != c['strict'] and ab[c['strict']] > ab[c['R2']]))
        by_pair[r['pair']].append(i)
        by_attr[r['attribute']].append(i)
    assert len(rows) == 216 and len(by_pair) == 108
    for ix in by_pair.values():
        assert len(ix)==2 and len({rows[i]['attribute'] for i in ix})==1
        assert {rows[i]['side'] for i in ix} == {0,1}

    def order(name):
        ix = by_pair[name]
        return (-sum(joint[i] for i in ix), -sum(details[i] for i in ix),
                tuple(sorted(rows[i]['rgb_sha256'] for i in ix)))

    old_file = PREVIOUS/'training_signal/screened_pairs.json'
    old = read(old_file)
    assert sum(joint) == old['initially_signal_images']
    assert sum(any(joint[i] for i in ix) for ix in by_pair.values()) == old['initially_signal_pairs']
    groups = set()
    picked = []
    for pair in sorted(by_pair,key=order):
        attr = rows[by_pair[pair][0]]['attribute']
        if attr in groups:
            continue
        picked.append(pair)
        groups.add(attr)
        if len(picked)==12:
            break
    assert len(picked) == len(groups) == 12
    results = {}
    for name,pairs in [('original',old['selected_pairs']),('distinct_attributes',picked)]:
        ix = [i for p in pairs for i in by_pair[p]]
        results[name] = replay(ix,panel,choices,strict,details,visible,gold)
    for current, archived in zip(results['original']['selected_images'],old['confirmation_same_draw']):
        assert all(current[k]==archived[k] for k in ('image','pair','strict','new'))
        np.testing.assert_allclose(current['visible_mR_gain'],archived['gain'],rtol=0,atol=1e-12)
    assert results['original']['strict_detail_groups'] >= 0
    attributes = {a: dict(pairs=len(ix)//2, initial_joint_groups=sum(joint[i] for i in ix),
                          strict_detail_groups=sum(details[i] for i in ix)) for a,ix in sorted(by_attr.items())}
    out = dict(scope='Frozen training candidates only; same-draw roster comparison.', inputs={k:digest(v) for k,v in ROWS.items()},
               prior_roster=digest(old_file), protocol=digest(HERE/'事前口径.md'), script=digest(Path(__file__)),
               images=len(rows), gallery_visible_phrases=len(visible), attributes=attributes,
               initial_visible=baseline, rosters=results)
    save(output,out)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('cache',type=Path)
    p.add_argument('scores',type=Path)
    p.add_argument('output',type=Path)
    a=p.parse_args()
    main(a.cache,a.scores,a.output)
