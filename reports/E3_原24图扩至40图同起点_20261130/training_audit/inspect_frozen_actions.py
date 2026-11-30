"""Audit action differences behind the training-only, frozen detail and retrieval preferences."""
import hashlib
import json
import sys
from pathlib import Path

import torch


def signature(actions):
    return tuple(tuple(int(t) for t in act['ids']) for act in actions)


def describe(actions):
    return dict(rounds=len(actions), tokens=sum(len(a['ids']) for a in actions),
                last_tokens=[int(a['ids'][-1]) for a in actions],text=[a['text'] for a in actions])


def main(root, selected):
    roster = {r['image']: r for r in json.loads((root/'inputs/roster.json').read_bytes())['rows']}
    assert len(roster) == len(selected) == 40
    details, retrieval = [], []
    for p in selected:
        r = roster[p['image']]
        assert r['rgb_sha256'] == p['rgb']
        record = root.parent/'image_only_candidates_20261130/records'/str(r['panel'])/(r['image']+'.pt')
        assert hashlib.sha256(record.read_bytes()).hexdigest() == r['source_record_sha256']
        raw = torch.load(record, weights_only=True, map_location='cpu')
        assert raw['rgb'] == p['rgb'] and len(raw['actions']) == 8
        acts = raw['actions']
        for flag, target, baseline, out in [('strict_detail','strict','r2',details),
                                            ('new_effective','new','strict',retrieval)]:
            if not p[flag]:
                continue
            chosen, other = acts[p[target]], acts[p[baseline]]
            a, b = signature(chosen), signature(other)
            out.append(dict(image=r['image'], attribute=r['attribute'], sha256=r['source_record_sha256'],
                            target_slot=p[target], baseline_slot=p[baseline],
                            tokens_differ=a!=b, terminal_differs=not torch.equal(raw['terminal_hidden'][p[target]],raw['terminal_hidden'][p[baseline]]),
                            copies_target=sum(signature(s)==a for s in acts), copies_baseline=sum(signature(s)==b for s in acts),
                            target=describe(chosen), baseline=describe(other)))
    assert len(details)==10 and len(retrieval)==8
    return {'detail_vs_R2': details, 'joint_vs_strict': retrieval}


if __name__ == '__main__':
    print(json.dumps(main(Path(sys.argv[1]),json.load(sys.stdin)),ensure_ascii=False))
