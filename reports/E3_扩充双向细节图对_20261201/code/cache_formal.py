"""Evaluate the fixed pair residual against the original calibrated policy on UCM."""
import json
from pathlib import Path

import numpy as np
import torch

from cached_residual import ROOT,bundle,save,results,n

ARMS=('strict','rank','joint')


def summarized(arms, official, fine):
    levels={a:dict(recalls={k:float(x.mean()) for k,x in m.items()},DE=float(c.mean()),
                   correct=float(c.sum())) for a,(m,c) in arms.items()}
    comparisons={}
    for a,b in [('rank','strict'),('joint','strict'),('joint','rank')]:
        m,c=arms[a];ref,other=arms[b]
        dt=n.shared.score_formal.estimates({k:xs-ref[k] for k,xs in m.items()},[r['image'] for r in official])
        dt.update(n.shared.score_formal.estimates({'DE':(c.astype(float)-other.astype(float)).mean(1)},
                                                  [r['pair'] for r in fine]))
        comparisons[a+'-'+b]=dt
    return dict(levels=levels,contrasts=comparisons)


def main():
    torch.set_num_threads(2)
    cfg=n.read(ROOT/'训练图对缓存折外.json')
    assert cfg['pass_gate'] and cfg['entry']==n.sha(ROOT/'code/cached_residual.py')
    assert n.read(ROOT/'训练图对缓存留出.json')['pass_gate']
    data=bundle()
    p,source=n.shared.score_formal.checked_rows()
    index,cols,native,hard=source
    official,fine=p['official'],p['first106']
    assert not ({r['rgb_sha256'] for r in data['rows']}&{r['rgb_sha256'] for r in official})
    text=native['native'][cols.flatten()].double().numpy()
    locations=[index[r['rgb_sha256']] for r in fine]
    detail=np.stack([hard['hard'][[i for k in 'DE' for i in hard['maps']['primary'][r['image']][k]]]
                    .double().numpy() for r in fine])
    scored={}
    origin={}
    for seed in 'abc':
        original=n.ARCHIVE if seed=='a' else n.ARCHIVE/'replication'/seed
        preserved=original/'formal/outputs/strict/features.pt'
        locked=n.read(preserved.parent/'complete.json')
        assert n.sha(preserved)==locked['features']
        recorded=torch.load(preserved,weights_only=True,map_location='cpu')
        assert recorded['adapter']==locked['adapter'] and recorded['images']==[r['image'] for r in official]
        v=recorded['features'].double().numpy()
        scored[seed]=results(data,v,text,np.arange(210).repeat(5),detail,locations,cfg['alpha'],cfg['beta'])
        check=n.read(n.ROOT/'文找图正式.json')['batches'][seed]['levels']['strict_joint']
        assert abs(scored[seed]['strict'][0]['mR'].mean()-check['mR'])<1e-12
        assert abs(scored[seed]['strict'][1].mean()-check['DE'])<1e-12
        origin[seed]=dict(features=locked['features'],adapter=locked['adapter'])
    scored['mean']={a:({k:np.stack([scored[s][a][0][k] for s in 'abc']).mean(0) for k in scored['a'][a][0]},
                       np.stack([scored[s][a][1].astype(float) for s in 'abc']).mean(0))
                    for a in ARMS}
    out={k:summarized(v,official,fine) for k,v in scored.items()}
    out['inputs']=origin
    out['training_cache']=data['proof']
    out['protocol']=n.sha(ROOT/'缓存正式复验口径.md')
    save('训练图对缓存正式.json',out)
    for seed in ('a','b','c','mean'):
        print(seed,[(a,round(v['recalls']['mR']*100,3),v['correct']) for a,v in out[seed]['levels'].items()])
    for k,v in out['mean']['contrasts'].items():
        print(k,v['mR'],v['DE'])


if __name__=='__main__':
    main()
