"""Reconstruct calibrated official metrics for all training starts and pool paired differences."""
import hashlib
from pathlib import Path

import numpy as np
import torch

from fit import ROOT, basis, d, n, store

ARM=('strict','rank','joint')


def sources(seed, choice, rows):
    old=n.ARCHIVE if seed=='a' else n.ARCHIVE/'replication'/seed
    local=ROOT if seed=='a' else ROOT/'replication'/seed
    vec_file=old/'formal/outputs/strict/features.pt'
    reference=n.read(vec_file.parent/'complete.json')
    assert n.sha(vec_file)==reference['features'] and reference['adapter']==choice['initial_sha256']
    found={}
    proof={}
    for arm in ARM:
        cfg=choice['arms'].get(arm)
        path=local/'official/runs'/arm/'official'
        if arm=='strict' or not cfg['accepted']:
            p=vec_file
            expected=reference['features']
            adapter=reference['adapter']
        else:
            p=path/'features.pt'
            index=n.read(path.parent/'complete.json')['official']
            expected=index['features']
            adapter=cfg['sha256']
            assert n.read(path/'complete.json')['adapter']==adapter==index['adapter']
            roster=n.read(path.parent/'roster.json')
            assert [(r['image'],r['rgb']) for r in roster]==[(r['image'],r['rgb_sha256']) for r in rows]
        assert n.sha(p)==expected
        obj=torch.load(p,weights_only=True,map_location='cpu')
        assert obj['images']==[r['image'] for r in rows] and obj['features'].shape==(210,768)
        assert obj['adapter']==adapter and torch.isfinite(obj['features']).all()
        found[arm]=obj['features'].double().numpy()
        proof[arm]=dict(feature=expected,adapter=adapter)
    return found,proof


def summarize(vectors, rows, fine):
    level={a:dict(recalls={k:float(x.mean()) for k,x in r.items()},DE=float(c.mean()),answer_count=float(c.sum())) for a,(r,c) in vectors.items()}
    tests={}
    for a,b in [('joint','strict'),('rank','strict'),('joint','rank')]:
        rr,cc=vectors[a]
        rr0,cc0=vectors[b]
        t=n.shared.score_formal.estimates({k:r-rr0[k] for k,r in rr.items()},[r['image'] for r in rows])
        t.update(n.shared.score_formal.estimates({'DE':(cc.astype(float)-cc0).mean(1)},[r['pair'] for r in fine]))
        tests[a+'-'+b]=t
    return dict(levels=level,contrasts=tests)


def main():
    torch.set_num_threads(2)
    data=basis()
    bundle,assets=n.shared.score_formal.checked_rows()
    idx,cols,native,hard=assets
    official,fine=bundle['official'],bundle['first106']
    captions=native['native'][cols.flatten()].double().numpy()
    detail=np.stack([hard['hard'][[i for k in 'DE' for i in hard['maps']['primary'][r['image']][k]]]
                     .double().numpy() for r in fine])
    loc=[idx[r['rgb_sha256']] for r in fine]
    runs={}
    evidence={}
    for seed in 'abc':
        file=ROOT/'training_decision_discrete.json' if seed=='a' else ROOT/'replication'/seed/'training_decision.json'
        choice=n.read(file)
        features,proof=sources(seed,choice,official)
        runs[seed]={a:d.directional(v,captions,np.arange(210).repeat(5),detail,loc,data,.25) for a,v in features.items()}
        evidence[seed]=dict(training=n.sha(file),inputs=proof)
    runs['pooled']={a:({k:np.stack([runs[s][a][0][k] for s in 'abc']).mean(0) for k in runs['a'][a][0]},
                        np.stack([runs[s][a][1].astype(float) for s in 'abc']).mean(0)) for a in ARM}
    out={k:summarize(v,official,fine) for k,v in runs.items()}
    check=n.read(ROOT/'official.json')
    for key in ARM:
        assert out['a']['levels'][key]['answer_count']==check['levels'][key]['D_E']
        assert out['a']['levels'][key]['recalls']==check['levels'][key]['recalls']
    out['inputs']=evidence
    out['protocol']=n.sha(ROOT/'复现口径.md')
    out['code']=n.sha(Path(__file__))
    store('正式三批.json',out)
    for seed in ('a','b','c','pooled'):
        print(seed,{a:(round(v['recalls']['mR']*100,3),v['answer_count']) for a,v in out[seed]['levels'].items()})
    print('pooled',out['pooled']['contrasts']['joint-strict']['mR'],out['pooled']['contrasts']['joint-strict']['DE'])


if __name__=='__main__':
    main()
