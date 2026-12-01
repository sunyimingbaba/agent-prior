"""Evaluate trained updates against the frozen calibrated strict R3 score."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch

from fit import d, n, basis, ROOT, store

ARMS=('rank','joint')


def strict_features(stage, rows):
    if stage=='holdout':
        n.ref.ROOT=n.ARCHIVE
        return n.ref.features('strict',rows)[0]
    root=n.ARCHIVE/'formal/outputs/strict'
    source=root/'features.pt'
    assert n.sha(source)==n.read(root/'complete.json')['features']
    item=torch.load(source,weights_only=True,map_location='cpu')
    assert item['images']==[r['image'] for r in rows]
    return item['features']


def accepted_features(stage, arm, rows, decision):
    root=ROOT/stage/'runs'/arm
    option=decision['arms'][arm]
    if not option['accepted']:
        return strict_features(stage,rows)
    meta=n.read(root/'complete.json')
    parts=[]
    start=0
    roster=n.read(root/'roster.json')
    assert [(r['image'],r['rgb']) for r in roster]==[(r['image'],r['rgb_sha256']) for r in rows]
    panels=('110','66','24') if stage=='holdout' else ('official',)
    for panel in panels:
        folder=root/panel
        state=n.read(folder/'complete.json')
        file=folder/'features.pt'
        assert n.sha(file)==state['features']==meta[panel]['features']
        vectors=torch.load(file,weights_only=True,map_location='cpu')
        assert vectors['adapter']==state['adapter']==meta[panel]['adapter']==option['sha256']
        size=meta[panel]['images']
        assert vectors['images']==[r['image'] for r in rows[start:start+size]]
        start+=size
        assert vectors['features'].shape==(size,768) and torch.isfinite(vectors['features']).all()
        parts.append(vectors['features'])
    assert start==len(rows)
    return torch.cat(parts)


def holdout(reference, training):
    rows=n.ref.load_rows()
    native,ids,detail=n.ref.text_bank(rows)
    full_set={'strict':strict_features('holdout',rows)}
    for arm in ARMS:
        full_set[arm]=accepted_features('holdout',arm,rows,training)
    cv=['176','24','200']
    result={}
    for p,slice_ in zip(cv,[slice(0,176),slice(176,200),slice(0,200)],strict=True):
        count=len(rows[slice_])
        outcomes={}
        for arm,v in full_set.items():
            q,b=d.directional(v[slice_].double().numpy(),native[ids[slice_].reshape(-1)].double().numpy(),
                              np.arange(count).repeat(5),detail[slice_].double().numpy(),np.arange(count),reference,.25)
            q.update({k:b[:,i].astype(float) for i,k in enumerate('DEFG')})
            q.update(DE=b[:,:2].mean(1),FG=b[:,2:].mean(1))
            outcomes[arm]=q
        n.ref.CONTRASTS=[(a,'strict') for a in ARMS]+[('joint','rank')]
        result[p]=n.ref.compare(rows[slice_],outcomes)
    q=result['200']['contrasts']['joint-strict']
    gate=q['mR']['mean']>1e-12 and q['DE']['mean']>=-1e-12
    return dict(levels=result,pass_gate=gate,training=n.sha(ROOT/'training_decision_discrete.json'))


def official(reference,training):
    panels,assets=n.shared.score_formal.checked_rows()
    index,cols,native,hard=assets
    rows,detail_rows=panels['official'],panels['first106']
    caption_vec=native['native'][cols.flatten()].double().numpy()
    detail=np.stack([hard['hard'][[pos for k in 'DE' for pos in hard['maps']['primary'][r['image']][k]]]
                     .double().numpy() for r in detail_rows])
    ix=[index[r['rgb_sha256']] for r in detail_rows]
    full_set={'strict':strict_features('official',rows)}
    for arm in ARMS:
        full_set[arm]=accepted_features('official',arm,rows,training)
    vectors={a:d.directional(v.double().numpy(),caption_vec,np.arange(210).repeat(5),detail,ix,reference,.25)
              for a,v in full_set.items()}
    level={a:dict(recalls={k:float(w.mean()) for k,w in m.items()}, D_E=int(c.sum())) for a,(m,c) in vectors.items()}
    comparisons={}
    for a,b in [(a,'strict') for a in ARMS]+[('joint','rank')]:
        m1,c1=vectors[a];m2,c2=vectors[b]
        r=n.shared.score_formal.estimates({k:x-m2[k] for k,x in m1.items()},[r['image'] for r in rows])
        r.update(n.shared.score_formal.estimates({'DE':c1.astype(float).mean(1)-c2.astype(float).mean(1)},
                                                  [r['pair'] for r in detail_rows]))
        r['gained']=int((c1&~c2).sum())
        r['lost']=int((c2&~c1).sum())
        comparisons[a+'-'+b]=r
    q=comparisons['joint-strict']
    return dict(levels=level,contrasts=comparisons,pass_gate=q['mR']['mean']>1e-12 and q['DE']['mean']>=-1e-12)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('stage',choices=['holdout','official'])
    args=parser.parse_args()
    torch.set_num_threads(1)
    cfg=n.read(ROOT/'training_decision_discrete.json')
    assert cfg['arms']['joint']['accepted']
    data=basis()
    if args.stage=='holdout':
        result=holdout(data,cfg)
    else:
        assert n.read(ROOT/'holdout.json')['pass_gate']
        result=official(data,cfg)
    store(args.stage+'.json',result)
    print(result['pass_gate'])
