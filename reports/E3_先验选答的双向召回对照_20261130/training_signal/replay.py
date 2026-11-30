"""Audit possible extra training advantages on the two archived strict-R3 trajectories."""
import argparse
from pathlib import Path
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from independent.select_jointly import TOL, visible_scores
from select_and_evaluate import ROWS, digest, gold_mask, read, redistribute, save

REPORTS = HERE.parents[1]
STAGE = REPORTS / 'E3_仅据图像的单次检索与双向困难奖励_20261128/first_round'
POOL = REPORTS / 'E3_回填后双收益训练图筛选_20261127/scoring/inputs'
RULE = REPORTS / 'E3_困难奖励跨图跨措辞校准_20261127/code/reward.py'


def advantages(scores):
    return (scores - scores.mean()) / (scores.std(ddof=1) + 1e-8)


def baseline(step):
    r2 = np.array(step['retrieval'])
    hard = np.array(step['hard'])
    top = r2 == r2.max()
    hits = (hard > 0).sum(1)
    weak = hard.min(1)
    signal = np.where((hits * top.sum() > hits[top].sum()) | top, weak, weak.min())
    strict = redistribute(r2, signal, step['other_caption_rr'])
    reconstructed = r2 + np.array(step['bonus'])
    np.testing.assert_array_equal(strict-r2, step['bonus'])
    np.testing.assert_allclose(strict, reconstructed, rtol=0, atol=1e-17)
    r2_slot, strict_slot = int(r2.argmax()), int(reconstructed.argmax())
    assert int(strict.argmax()) == strict_slot
    if r2_slot != strict_slot:
        safe = [strict_slot]
    else:
        safe = np.flatnonzero(np.all(hard >= hard[strict_slot], axis=1)).tolist()
    return strict, r2_slot, strict_slot, safe


def replay(steps, similarities, owners, visible, rows):
    scores = similarities[:, :, visible]
    gold = gold_mask(owners, visible)
    assert gold.any(0).all() and gold.any(1).all()
    groups = [baseline(step) for step in steps]
    selections = [g[2] for g in groups]
    gallery = np.ascontiguousarray(scores[np.arange(len(rows)), selections])
    before = visible_scores(gallery, gold)
    current = before.copy()
    details = []
    for i in sorted(range(len(rows)), key=lambda j: rows[j]['rgb_sha256']):
        step = steps[i]
        strict_scores, r2, strict, allowed = groups[i]
        best, winner = current.copy(), strict
        for slot in allowed:
            gallery[i] = scores[i, slot]
            trial = visible_scores(gallery, gold)
            if np.all(trial[1:] >= current[1:] - TOL) and trial[0] > best[0] + TOL:
                winner, best = slot, trial
        gallery[i] = scores[i, winner]
        fmt = np.array(step['format'])
        old_adv = np.array(step['advantage'])
        np.testing.assert_array_equal(strict_scores+fmt, step['r3'])
        np.testing.assert_array_equal(advantages(strict_scores+fmt), old_adv)
        np.testing.assert_array_equal(old_adv, step['adv3'])
        swapped = strict_scores.copy()
        swapped[[strict, winner]] = swapped[[winner, strict]]
        swapped_total = swapped + fmt
        alt_adv = advantages(swapped_total)
        has_new_advantage = bool(np.any(np.abs(alt_adv-old_adv) > 1e-10))
        assert strict in allowed and (winner == strict or r2 == strict)
        if winner != strict:
            assert best[0] > current[0] + TOL
            hard = np.array(step['hard'])
            assert np.all(hard[winner] >= hard[strict])
        diff = float(alt_adv[winner] - old_adv[winner])
        details.append(dict(image=rows[i]['image'], rgb=rows[i]['rgb_sha256'], step=step['step'],
            r2=r2, strict=strict, selected=winner, allowed=allowed,
            preserved_history_switch=r2!=strict, new_selection=winner!=strict,
            visible_gain=float(best[0]-current[0]), format=fmt.tolist(),
            strict_retrieval_scores=strict_scores.tolist(), swapped_retrieval_scores=swapped.tolist(),
            old_advantages=old_adv.tolist(), new_advantages=alt_adv.tolist(),
            max_abs_advantage_change=float(np.max(np.abs(alt_adv-old_adv))),
            winner_advantage_gain=diff, different_advantages=has_new_advantage,
            winner_new_positive=bool(alt_adv[winner]>1e-10), winner_crosses_zero=bool(old_adv[winner]<=1e-10<alt_adv[winner]),
            distinct_actions=step['actions'][winner] != step['actions'][strict]))
        current = best
    after = visible_scores(gallery,gold)
    np.testing.assert_allclose(current, after, rtol=0, atol=TOL)
    changed = [x for x in details if x['new_selection']]
    return dict(groups=len(rows), candidates=8*len(rows), visible_captions=len(visible),
        strict_history_switches=sum(x['preserved_history_switch'] for x in details),
        changed_first_choices=len(changed), equal_score_switches=sum(not x['different_advantages'] for x in changed),
        changed_advantage_groups=sum(x['different_advantages'] for x in details),
        changed_winner_advantage_increases=sum(x['winner_advantage_gain']>1e-10 for x in changed),
        changed_winner_positive_after=sum(x['winner_new_positive'] for x in changed),
        changed_winner_crosses_zero=sum(x['winner_crosses_zero'] for x in changed),
        actions_differ_on_switch=sum(x['distinct_actions'] for x in changed),
        metrics=['mR','I2T_R1','T2I_R1'], before=before.tolist(), after=after.tolist()), details


def main(data, bank_file):
    sources = [STAGE/'inputs/roster.json',STAGE/'inputs/train_lock.json',STAGE/'training/run.py',
               POOL/'rows.json',POOL/'manifest.json',*ROWS.values(), RULE, HERE/'project.py',
               Path(__file__),HERE.parent/'evaluate.py',HERE.parent/'independent/select_jointly.py']
    roster = read(STAGE/'inputs/roster.json')['rows']
    pool = {r['image']:r for r in read(POOL/'rows.json')}
    rows = [pool[r['image']] for r in roster]
    assert all(all(r[k]==src[k] for k in r) for r,src in zip(roster,rows))
    old = [r for f in ROWS.values() for r in read(f)]
    assert not set(r['rgb_sha256'] for r in rows).intersection(r['rgb_sha256'] for r in old)
    ids = np.array([r['native_ids'] for r in rows])
    heads = [r['native_ids'][0] for r in old+rows]
    with np.load(bank_file) as bank:
        bank_features = bank['features'].astype(np.float64)
        pos = np.unique(ids)
        visible = pos[bank['even'][pos] | np.isin(pos,heads)]
    ap = read(data/'projection.json')
    assert ap['projection_script']==digest(HERE/'project.py')
    assert ap['frozen_reader_manifest']==digest(POOL/'manifest.json')
    assert ap['training_lock']==digest(STAGE/'inputs/train_lock.json')
    assert digest(RULE) == read(STAGE/'inputs/train_lock.json')['redistribution']
    results = dict(interpretation='Frozen training-trajectory replay with counterfactual top-score swaps; each arm has its own original trajectory history.',
        advantage_change_threshold=1e-10, visible_caption_ids=visible.tolist(),
        gallery_images=len(rows), gallery_source='24 original training images only',
        visibility='Owned captions from the 24 training images that are even or are first captions of the 24, 98, or 118 development images.',
        similarity='double dot product of replayed native image features and frozen native caption features',
        bank_npz_sha256=digest(bank_file), projection_sha256=digest(data/'projection.json'), arms={})
    for arm in 'ab':
        model = STAGE/'models'/(arm+'_strict')
        sources.extend([model/'steps.json',model/'complete.json'])
        steps = read(model/'steps.json')
        trace = ap['arms'][arm]
        assert trace['steps']==digest(model/'steps.json') and trace['complete']==digest(model/'complete.json')
        assert trace['features']==digest(data/(arm+'.npz'))
        assert len(rows)==len(steps)==len(trace['trajectories'])==24
        for row,step in zip(rows,steps):
            name = row['image']
            assert step['trajectory']==trace['trajectories'][name]==digest(model/'trajectories'/(name+'.pt'))
        with np.load(data/(arm+'.npz')) as v:
            np.testing.assert_array_equal(v['images'],[r['image'] for r in rows])
            similarities = v['visual'].astype(np.float64) @ bank_features.T
        summary, details = replay(steps, similarities, ids, visible, rows)
        save(HERE/(arm+'_per_group.json'),details)
        summary['group_details_sha256'] = digest(HERE/(arm+'_per_group.json'))
        results['arms'][arm] = summary
    results['sources_relative_to_reports'] = {str(f.relative_to(REPORTS)):digest(f) for f in sources}
    save(HERE/'replay.json',results)

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('data',type=Path)
    parser.add_argument('bank',type=Path)
    args=parser.parse_args()
    main(args.data,args.bank)
