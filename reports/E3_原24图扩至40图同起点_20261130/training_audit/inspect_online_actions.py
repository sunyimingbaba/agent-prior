"""Read the actual sampled responses for every nontrivial fine or retrieval switch."""
import hashlib
import json
import sys
from pathlib import Path

import torch


def summarize(actions):
    return dict(tokens=sum(len(z['ids']) for z in actions), rounds=len(actions), last_tokens=[int(z['ids'][-1]) for z in actions],text=[z['text'] for z in actions])


def collect(root):
    output={}
    for tag in ('strict','new'):
        directory=root/'models'/tag
        proof=json.loads((directory/'complete.json').read_bytes())
        log=directory/'steps.json'
        assert hashlib.sha256(log.read_bytes()).hexdigest()==proof['scores']
        groups=[]
        for r in json.loads(log.read_bytes()):
            s,b,j=r['strict_slot'],r['r2_slot'],r['winner']
            hits=[sum(m>0 for m in row['ab']) for row in r['scores']]
            fine=hits[s]>hits[b]
            retrieval=r['strict'][s]!=r['strict'][j]
            if not (fine or retrieval):
                continue
            f=directory/'trajectories'/(r['image']+'.pt')
            assert hashlib.sha256(f.read_bytes()).hexdigest()==r['trajectory']
            raw=torch.load(f, weights_only=True,map_location='cpu')
            assert (raw['image'],raw['step'],raw['rng'])==(r['image'],r['step'],r['rng'])
            assert len(raw['actions'])==8
            for flag,chosen,other,kind in ((fine,s,b,'detail'),(retrieval,j,s,'retrieval')):
                if flag:
                    groups.append(dict(step=r['step'], image=r['image'], kind=kind,
                                    target=summarize(raw['actions'][chosen]), baseline=summarize(raw['actions'][other])))
        output[tag]=groups
    return output


if __name__=='__main__':
    print(json.dumps({Path(p).name:collect(Path(p)) for p in sys.argv[1:]},ensure_ascii=False))
