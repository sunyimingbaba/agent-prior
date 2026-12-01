"""Read the seven original R0 trajectories whose detail benefit distinguishes them from the retrieval winner."""
from pathlib import Path
import json
import torch
from tokenizers import Tokenizer
import natural_routes as n

def main():
    source = n.HERE / 'opportunity_216.json'
    tokenizer_path = Path('/private/AGSE_E1_20261110/legacy/assets/models/Qwen2.5-VL-7B-Instruct/tokenizer.json')
    tok = Tokenizer.from_file(str(tokenizer_path))
    manifests = {k:n.read(n.SOURCE/'records'/k/'complete.json')['files'] for k in ('98','118')}
    result=[]
    for row in n.read(source)['records']:
        if row['train']:
            continue
        slots = row['slots']
        peak = max(s['delta_mr'] for s in slots)
        rank_top = [s for s in slots if peak-s['delta_mr']<1e-12]
        floor = max(0,max(s['delta_correct'] for s in rank_top))
        selected = [s for s in slots if s['delta_correct']>floor and s['delta_mr']>=-1e-12]
        if not selected:
            continue
        name=row['image']
        tag, = [k for k,files in manifests.items() if name in files]
        path=n.SOURCE/'records'/tag/(name+'.pt')
        assert n.sha(path)==manifests[tag][name]
        raw=torch.load(path,map_location='cpu',weights_only=True)
        assert raw['adapter']==n.read(n.HERE/'background_lock.json')['initial']
        for s in selected:
            actions=raw['actions'][s['slot']]
            ids=n.sig(actions)
            text=[tok.decode(list(seq),skip_special_tokens=False) for seq in ids]
            for a in actions:assert len(a['ids'])==len(a['sampled_logp'])
            item=dict(image=name,attribute=row['attribute'],feedback=raw['feedback'],pair=row['pair'],slot=s['slot'],
                      delta_mr=s['delta_mr'],delta_correct=s['delta_correct'],rank_top=rank_top,
                      source_sha=n.sha(path),token_ids=ids,rounds=text,canonical=ids==n.TOOL)
            result.append(item)
            print(name,s['slot'],text)
    assert len(result)==7 and sum(x['delta_mr']>1e-12 for x in result)==5
    (n.HERE/'extra_preference_traces.json').write_text(json.dumps(
        dict(source=n.sha(source),tokenizer=n.sha(tokenizer_path),traces=result),indent=2,allow_nan=False)+'\n')

if __name__=='__main__': main()
