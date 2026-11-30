"""Measure how often eligible, detail-improving candidates lose after score redistribution."""
import argparse
from fractions import Fraction
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
PREVIOUS = HERE.parents[1] / 'E3_先验选答的双向召回对照_20261130'
sys.path.insert(0, str(PREVIOUS))
from select_and_evaluate import ROWS, digest, heldout, read, reciprocal_ranks, redistribute, save


def diagnose_panel(cache, name):
    folder = cache / name
    previous = PREVIOUS / name / 'results'
    report = read(previous / 'summary.json')
    manifest = read(folder / 'manifest.json')
    assert digest(folder / 'manifest.json') == report['manifest_sha256']
    assert digest(previous / 'selection.json') == report['selection_sha256']
    assert all(digest(folder / f) == h for f, h in manifest['files'].items())
    selected = read(previous / 'selection.json')
    rows = read(folder / 'rows.json')
    assert [r['image'] for r in selected] == [r['image'] for r in rows]
    source_rows = [r for source in ROWS.values() for r in read(source)]
    with np.load(cache / 'bank.npz') as bank, np.load(folder / 'panel.npz') as data:
        ids = data['caption_ids']
        even = bank['even']
        sims = data['visual'].astype(np.float64) @ bank['features'].astype(np.float64).T
        np.testing.assert_array_equal(ids, [r['native_ids'] for r in rows])
    hidden = np.zeros_like(even)
    hidden[ids] = True
    hidden[even] = False
    hidden[[r['native_ids'][0] for r in rows + source_rows]] = False
    records, decisions, changes = [], [], []
    count_qualified = count_missed = 0
    for row, choice, scores in zip(rows, selected, sims):
        record = read(folder / 'scores' / (row['image'] + '.json'))
        assert record['rgb'] == row['rgb_sha256']
        records.append(record)
        negative = ~even & ~hidden
        negative[row['native_ids']] = False
        rr = reciprocal_ranks(scores, [i for i in row['alt_ids'] if not hidden[i]], negative)
        base = np.asarray(record['r2'])
        ab = np.asarray(record['text_scores'])[:, :4]
        margins = ab[:, ::2] - ab[:, 1::2]
        hits = (margins > 0).sum(axis=1)
        weak = margins.min(axis=1)
        top = np.flatnonzero(base == base.max())
        top_hits = hits[top].sum()
        detail_ok = hits * len(top) > top_hits
        signal = np.where(detail_ok | (base == base.max()), weak, weak.min())
        strict = int(redistribute(base, signal, rr).argmax())
        assert strict == choice['strict']
        qualified = []
        if rr.shape[1]:
            bounds = [sum(Fraction.from_float(float(z)) for z in rr[top, c]) for c in range(rr.shape[1])]
            for i in np.flatnonzero((base < base.max()) & detail_ok & (weak > weak[top].max())):
                if all(Fraction.from_float(float(v)) * len(top) >= b for v, b in zip(rr[i], bounds)):
                    qualified.append(int(i))
        count_qualified += int(bool(qualified))
        missed = bool(qualified) and strict not in qualified and strict not in top
        count_missed += int(missed)
        current = choice['new']
        best = current
        if missed:
            better = [i for i in qualified if hits[i] > hits[current] and (margins[i] >= margins[current]).all()]
            if better:
                best = max(better, key=lambda i: (weak[i], base[i], -i))
                changes.append(dict(image=row['image'], qualified=qualified, strict=strict, joint=current,
                                    replacement=best, old_hits=int(hits[current]), new_hits=int(hits[best])))
        decisions.append(dict(pair=row['pair'], R2=choice['R2'], strict=current, new=best))
    measured = heldout(dict(ids=ids, rows=rows, sims=sims, scores=records), decisions, hidden)
    for metric, val in measured['paired']['levels']['strict'].items():
        np.testing.assert_allclose(val['mean'], report['paired']['levels']['new'][metric]['mean'], atol=1e-12, rtol=0)
    return dict(images=len(rows), eligible_groups=count_qualified, bypassed_groups=count_missed,
                changes=changes, hidden_effect=measured['paired']['contrasts']['new-strict'],
                archive_sha256=report['manifest_sha256'])


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('cache', type=Path)
    args = p.parse_args()
    save(HERE / 'tied_winners.json', {name: diagnose_panel(args.cache, name)
                                      for name in ('independent', 'independent_remaining')})
