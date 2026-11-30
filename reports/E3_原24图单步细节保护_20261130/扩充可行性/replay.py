"""Propose complete natural pairs using only frozen training-side A/B preferences."""
import argparse
from collections import defaultdict
from pathlib import Path
import sys

import numpy as np


HERE = Path(__file__).resolve().parent
REPORTS = HERE.parent.parent
SCREEN = REPORTS / 'E3_训练侧细节覆盖与双收益核查_20261130'
ORIGINAL = REPORTS / 'E3_双收益24图同起点单次生成_20261130/inputs/roster.json'
sys.path.insert(0, str(SCREEN))
from screen import ROWS, choose, digest, gold_mask, load_panel, read, replay, save, strict_rewards


def main(cache, scores, output):
    old_screen = read(SCREEN / '结果.json')
    assert digest(SCREEN / 'screen.py') == old_screen['script']
    traces = SCREEN.parent / 'E3_先验选答的双向召回对照_20261130/training_signal/replay.json'
    assert digest(cache / 'bank.npz') == read(traces)['bank_npz_sha256']
    with np.load(cache / 'bank.npz') as bank:
        even = bank['even']
        panels = [load_panel(k, cache, scores, bank['features']) for k in ROWS]
    panel = {k: sum((p[k] for p in panels), []) for k in ('rows', 'scores')}
    panel.update({k: np.concatenate([p[k] for p in panels]) for k in ('ids', 'sims')})
    rows, ids = panel['rows'], panel['ids']
    assert len(rows) == len({r['rgb_sha256'] for r in rows}) == 216
    hidden = np.zeros_like(even)
    hidden[ids] = True
    hidden[even] = False
    hidden[ids[:, 0]] = False
    captions = np.unique(ids)
    visible = captions[~hidden[captions]]
    gold = gold_mask(ids, visible)
    choices, _ = choose(panel, even, hidden)
    weights, detail, evidence = [], [], []
    by_pair, by_attr = defaultdict(list), defaultdict(set)
    original_rows = read(ORIGINAL)['rows']
    original = {r['rgb_sha256'] for r in original_rows}
    covered = {r['attribute'] for r in original_rows}
    old = []
    for i, (r, c) in enumerate(zip(rows, choices)):
        strict, ab = strict_rewards(panel, i, hidden, even)
        assert strict.argmax() == c['strict']
        old_hits, new_hits = int(ab[c['R2']]), int(ab[c['strict']])
        weights.append(strict)
        detail.append(new_hits > old_hits)
        evidence.append({'image': r['image'], 'rgb_sha256': r['rgb_sha256'], 'side': r['side'],
                         'R2_AB_correct': old_hits, 'strict_AB_correct': new_hits})
        by_pair[r['pair']].append(i)
        by_attr[r['attribute']].add(r['pair'])
        if r['rgb_sha256'] in original:
            old.append(i)
    assert len(old) == len(original_rows) == len(original) == 24
    for ix in by_pair.values():
        assert len(ix) == 2 and {rows[i]['side'] for i in ix} == {0, 1}
        assert len({rows[i]['attribute'] for i in ix}) == 1

    def key(pair):
        ix = by_pair[pair]
        return -sum(detail[i] for i in ix), tuple(sorted(rows[i]['rgb_sha256'] for i in ix))

    selections = []
    more = []
    for attribute in sorted(by_attr.keys() - covered):
        pairs = sorted(by_attr[attribute], key=key)
        count = sum(-key(pair)[0] for pair in pairs)
        assert count == old_screen['attributes'][attribute]['strict_detail_groups']
        if count == 0:
            continue
        pair = pairs[0]
        ix = sorted(by_pair[pair], key=lambda i: rows[i]['rgb_sha256'])
        more.extend(ix)
        selections.append(dict(attribute=attribute, chosen=pair, signals_in_attribute=count,
                               candidates=[dict(pair=p, detail_images=-key(p)[0], rgb=key(p)[1]) for p in pairs],
                               chosen_rows=[evidence[i] for i in ix]))
    assert set(more).isdisjoint(old)

    pools = {'original': old, 'proposed': old + more}
    results = {k: replay(ix, panel, choices, weights, detail, visible, gold)
               for k, ix in pools.items()}
    assert results['original'] == old_screen['rosters']['original']
    for replayed in results.values():
        for decision in replayed['selected_images']:
            decision['original'] = decision['rgb'] in original
        replayed['raw_joint_changes'] = sum(d['strict'] != d['new'] for d in replayed['selected_images'])
    train_hashes = {rows[i]['rgb_sha256'] for i in pools['proposed']}
    held_root = REPORTS / 'E3_先验选答的双向召回对照_20261130'
    held = [held_root / 'independent/cohort.json', held_root / 'independent_remaining/cohort.json',
            HERE.parent / 'heldout/cohort.json']
    overlaps = {}
    for f in held:
        held_rows = read(f)['rows']
        overlaps[str(f.relative_to(REPORTS))] = len(train_hashes.intersection(r['rgb_sha256'] for r in held_rows))
    assert sum(overlaps.values()) == 0
    save(output, dict(original_roster_sha256=digest(ORIGINAL), frozen_rows_sha256=old_screen['inputs'],
                      bank_sha256=digest(cache / 'bank.npz'), screen_sha256=old_screen['script'],
                      previous_screen_result_sha256=digest(SCREEN / '结果.json'), replay_sha256=digest(Path(__file__)),
                      gallery_images=len(rows), gallery_visible_phrases=len(visible),
                      original_attributes=sorted(covered), missing_attributes=sorted(by_attr.keys() - covered),
                      selected=selections, heldout_pixel_overlaps=overlaps, rosters=results))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('features', type=Path)
    parser.add_argument('scores', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    main(args.features, args.scores, args.output)
