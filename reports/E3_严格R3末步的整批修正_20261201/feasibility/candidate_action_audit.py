"""Trace-level audit of rank-only and joint choices on the same owner-aware 216 × 656 gallery."""
from collections import Counter
from pathlib import Path
import json

import torch
from tokenizers import Tokenizer
import natural_routes as n


def main():
    op_file = n.HERE / 'opportunity_216.json'
    records = [row for row in n.read(op_file)['records'] if row['train']]
    assert len(records) == 40
    tokenizer_path = Path('/private/AGSE_E1_20261110/legacy/assets/models/Qwen2.5-VL-7B-Instruct/tokenizer.json')
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    lock = n.read(n.HERE / 'background_lock.json')
    manifests = {k: n.read(n.SOURCE / 'records' / k / 'complete.json')['files'] for k in ('98', '118')}
    result = []
    for row in records:
        name, slots = row['image'], row['slots']
        panel, = [k for k, files in manifests.items() if name in files]
        raw_path = n.SOURCE / 'records' / panel / (name + '.pt')
        assert n.sha(raw_path) == manifests[panel][name]
        raw = torch.load(raw_path, map_location='cpu', weights_only=True)
        assert raw['query'] == lock['question'] and raw['adapter'] == lock['initial']
        paths = [n.sig(a) for a in raw['actions']]
        assert paths[row['eos']] == n.EOS
        peak = max(slot['delta_mr'] for slot in slots)
        top = [slot for slot in slots if peak-slot['delta_mr'] < 1e-12]
        rank = top[0]
        tied = max(top, key=lambda slot: slot['delta_correct'])
        def highest_rank_preserving_detail(items):
            m = max(slot['delta_mr'] for slot in items)
            return next(slot for slot in items if m-slot['delta_mr'] < 1e-12)
        guard = highest_rank_preserving_detail([s for s in slots if s['delta_correct'] >= 0])
        dual = [s for s in slots if s['delta_mr'] > 1e-12 and s['delta_correct'] > 0]
        decoded = {}
        for slot, path in enumerate(paths):
            text = [tokenizer.decode(list(seq), skip_special_tokens=False) for seq in path]
            decoded[str(slot)] = dict(tokens=path, text=text)
        item = dict(image=name, rgb=raw['rgb'], feedback=raw['feedback'], pair=row['pair'], attribute=row['attribute'],
                    rank=rank['slot'], rank_ties=[s['slot'] for s in top],
                    best_detail_among_rank_ties=tied['slot'], rank_with_detail_floor=guard['slot'],
                    dual=[s['slot'] for s in dual], slots=slots,
                    actions=decoded, source_sha=n.sha(raw_path))
        result.append(item)
    def action(row, key):
        return tuple(tuple(t) for t in row['actions'][str(row[key])]['tokens'])
    def changed(key):
        return [r['image'] for r in result if action(r,'rank') != action(r,key)]
    dual_rows = [r for r in result if r['dual']]
    dual_text = Counter(tuple(r['actions'][str(slot)]['text']) for r in dual_rows for slot in r['dual'])
    output = dict(question=lock['question'], initial=lock['initial'], archive_sha=n.sha(op_file),
                  tokenizer_sha=n.sha(tokenizer_path), dual_images=len(dual_rows),
                  pure_rank_is_dual=sum(r['rank'] in r['dual'] for r in dual_rows),
                  pure_rank_set_contains_nondual=[r['image'] for r in dual_rows if set(r['rank_ties']) - set(r['dual'])],
                  detail_tiebreak_changed=changed('best_detail_among_rank_ties'),
                  guard_changed=changed('rank_with_detail_floor'), dual_text=[dict(text=k,slots=v) for k,v in dual_text.items()],
                  rows=result)
    (n.HERE / 'candidate_action_audit.json').write_text(json.dumps(output,indent=2,allow_nan=False)+'\n')
    for r in dual_rows:
        print(r['image'], 'dual:', [(s, r['actions'][str(s)]['text']) for s in r['dual']], 'rank:', r['rank_ties'])
    print('detail tiebreak:', output['detail_tiebreak_changed'], 'guard:', output['guard_changed'])


if __name__ == '__main__':
    main()
