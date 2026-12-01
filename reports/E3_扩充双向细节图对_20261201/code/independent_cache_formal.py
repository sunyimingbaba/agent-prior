"""Verify fixed coefficients with separate training caches for each strict R3 model."""
import json
from pathlib import Path

import numpy as np
import torch

import cached_residual as library
from cache_formal import summarized
from cached_residual import ROOT,bundle,results,n,save


def matched_caches():
    host=library.ROOT
    result={'a':bundle()}
    try:
        for seed in 'bc':
            library.ROOT=ROOT/'replication'/seed
            result[seed]=bundle()
    finally:
        library.ROOT=host
    for key,z in result.items():
        assert [k['image'] for k in z['rows']]==[k['image'] for k in result['a']['rows']]
        np.testing.assert_array_equal(z['detail'],result['a']['detail'])
    return result


def main():
    torch.set_num_threads(2)
    fit=n.read(ROOT/'训练图对缓存折外.json')
    assert fit['pass_gate'] and fit['entry']==n.sha(ROOT/'code/cached_residual.py')
    caches=matched_caches()
    panels,(ids,cols,native,hard)=n.shared.score_formal.checked_rows()
    rows,detail=panels['official'],panels['first106']
    annotations=np.stack([hard['hard'][[v for k in 'DE' for v in hard['maps']['primary'][r['image']][k]]]
                          .double().numpy() for r in detail])
    lookup=[ids[r['rgb_sha256']] for r in detail]
    queries=native['native'][cols.flatten()].double().numpy()
    per={}
    proof={}
    for key in 'abc':
        location=n.ARCHIVE if key=='a' else n.ARCHIVE/'replication'/key
        f=location/'formal/outputs/strict/features.pt'
        locked=n.read(f.parent/'complete.json')
        assert n.sha(f)==locked['features']
        path=ROOT if key=='a' else ROOT/'replication'/key
        assert n.read(path/'baseline/complete.json')['initial']==locked['adapter']
        cache=caches[key]
        b={z['rgb_sha256'] for z in cache['rows']}
        assert not (b&{z['rgb_sha256'] for z in rows})
        item=torch.load(f,weights_only=True,map_location='cpu')
        assert item['images']==[r['image'] for r in rows] and item['adapter']==locked['adapter']
        per[key]=results(cache,item['features'].double().numpy(),queries,np.arange(210).repeat(5),
                         annotations,lookup,fit['alpha'],fit['beta'])
        proof[key]=dict(cache=cache['proof'],features=locked['features'],adapter=locked['adapter'])
    per['mean']={a:({k:np.stack([per[s][a][0][k] for s in 'abc']).mean(0) for k in per['a'][a][0]},
                     np.stack([per[s][a][1].astype(float) for s in 'abc']).mean(0)) for a in ('strict','rank','joint')}
    out={s:summarized(p,rows,detail) for s,p in per.items()}
    absent=n.read(ROOT/'训练图对缓存正式.json')
    assert out['a']==absent['a']
    out['proof']=proof
    out['protocol']=n.sha(ROOT/'独立缓存复验口径.md')
    save('各自缓存正式.json',out)
    for seed in ('a','b','c','mean'):
        print(seed,{k:(round(v['recalls']['mR']*100,3),v['correct']) for k,v in out[seed]['levels'].items()})
    for k,v in out['mean']['contrasts'].items():
        print(k,v['mR'],v['DE'])


if __name__=='__main__':
    main()
