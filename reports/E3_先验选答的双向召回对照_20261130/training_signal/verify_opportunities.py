"""Count single-slot gains under each protection using independent exact recall arithmetic."""
import argparse
from fractions import Fraction
from math import comb
from pathlib import Path

import numpy as np
from replay import HERE, POOL, STAGE, digest, read, save


def recalls(scores, truth):
    top = scores[truth].max()
    tied = scores == top
    total = int(tied.sum())
    irrelevant = int((tied & ~truth).sum())
    above = int((scores > top).sum())
    return [Fraction(1) - Fraction(comb(irrelevant, seats),comb(total, seats))
            for k in (1,5,10) for seats in [max(0,min(k-above,total))]]


def metrics(gallery, positives):
    values = []
    for scores, gold in ((gallery,positives),(gallery.T,positives.T)):
        step = [recalls(row, owners) for row, owners in zip(scores,gold)]
        values.extend(sum(s[i] for s in step) / len(step) for i in range(3))
    return sum(values)/6, values[0], values[3]


def verify(data, bank):
    root = read(HERE/'replay.json')
    caps = root['visible_caption_ids']
    text = np.load(bank)['features'].astype(np.float64)
    pool = {r['image']:set(r['native_ids']) for r in read(POOL/'rows.json')}
    result = dict(arms={}, script_sha256=digest(Path(__file__)), replay_sha256=digest(HERE/'replay.json'))
    for arm in 'ab':
        decisions = read(HERE/(arm+'_per_group.json'))
        rows = [r['image'] for r in decisions]
        gold = np.array([[cap in pool[name] for cap in caps] for name in rows])
        archive = np.load(data/(arm+'.npz'))
        np.testing.assert_array_equal(archive['images'],rows)
        scores = (archive['visual'].astype(np.float64) @ text.T)[:,:,caps]
        strict = [d['strict'] for d in decisions]
        gallery = scores[np.arange(len(rows)),strict].copy()
        reference = metrics(gallery,gold)
        np.testing.assert_allclose([float(v) for v in reference],root['arms'][arm]['before'],atol=1e-14,rtol=0)
        steps = read(STAGE/'models'/(arm+'_strict')/'steps.json')
        counts = {k:0 for k in ('any_mR_improvement_without_protections','mR_and_R1_without_protections',
                                 'mR_and_R1_with_original_switch_lock_only','mR_and_R1_with_AB_protection_only',
                                 'has_admissible_different_vector','mR_after_detail_protections',
                                 'mR_and_R1_after_all_protections')}
        for i,d in enumerate(decisions):
            flags = dict.fromkeys(counts,False)
            ab = np.asarray(steps[i]['hard'])
            for slot in range(8):
                if np.array_equal(scores[i,slot],scores[i,strict[i]]):
                    continue
                admissible = slot in d['allowed']
                flags['has_admissible_different_vector'] |= admissible
                gallery[i] = scores[i,slot]
                mr,r1,t1 = metrics(gallery,gold)
                if mr > reference[0]:
                    safe_first = r1 >= reference[1] and t1 >= reference[2]
                    flags['any_mR_improvement_without_protections'] = True
                    flags['mR_and_R1_without_protections'] |= safe_first
                    flags['mR_and_R1_with_original_switch_lock_only'] |= safe_first and d['r2'] == d['strict']
                    flags['mR_and_R1_with_AB_protection_only'] |= safe_first and np.all(ab[slot] >= ab[d['strict']])
                    flags['mR_after_detail_protections'] |= admissible
                    flags['mR_and_R1_after_all_protections'] |= admissible and safe_first
            gallery[i] = scores[i,strict[i]]
            for label,state in flags.items():
                counts[label] += int(state)
        assert counts['mR_and_R1_after_all_protections'] == root['arms'][arm]['changed_first_choices'] == 0
        result['arms'][arm] = counts
    save(HERE/'opportunities.json',result)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('data',type=Path)
    parser.add_argument('bank',type=Path)
    args=parser.parse_args()
    verify(args.data,args.bank)
