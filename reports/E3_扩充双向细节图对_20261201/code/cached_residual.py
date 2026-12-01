"""Fit and score a matched ordinary/detail cache on archived single-generation priors."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[1]
REPORTS=ROOT.parent
sys.path.insert(0,str(REPORTS/'E3_统一观察提示与首尾先验_20261201/code'))
import directional as d
import normalize as n

RANK_STRENGTH=(0.,.05,.1,.2,.4)
DETAIL_STRENGTH=(0.,.025,.05,.1)


def bundle():
    bank=n.ref.CANONICAL/'features.pt'
    assert n.sha(bank)==n.read(n.ref.CANONICAL/'index.json')['sha256']
    text=torch.load(bank,map_location='cpu',weights_only=True)['features'].double().numpy()
    base=n.frozen_basis(text)
    manifest=n.read(ROOT/'baseline/complete.json')
    path=ROOT/'baseline/visuals.pt'
    assert n.sha(path)==manifest['features']
    host=torch.load(path,map_location='cpu',weights_only=True)
    assert host['weights']==manifest['weights']
    parents={r['image']:r for r in base['train_gallery']}
    rows=[parents[name] for name in host['images']]
    assert len(rows)==216 and set(parents)==set(host['images'])
    assert n.sha(n.ARCHIVE/'inputs/rows.json')==n.read(ROOT/'data_proof.json')['train216']
    features=host['visual'].double().numpy()
    old={panel:folder/'vectors.pt' for panel,folder in n.shared.score_fit.PANELS.items()}
    types={}
    for panel,p in old.items():
        assert n.sha(p)==n.shared.score_fit.VECTORS[panel]
        types[panel]=torch.load(p,map_location='cpu',weights_only=True)
    detail=np.stack([types[r['panel']][r['image']][:4].double().numpy() for r in rows])
    owner_map={r['gallery_index']:i for i,r in enumerate(rows)}
    owner=np.array([owner_map[i] for i in base['owners']])
    caption=base['captions']
    config={}
    for i,r in enumerate(rows):
        config.setdefault(r['pair'],[]).append(i)
    keys=np.array([sorted(v,key=lambda i:rows[i]['side']) for _,v in sorted(config.items(),key=lambda kv:
                       (rows[kv[1][0]]['attribute'],hashlib.sha256(kv[0].encode()).hexdigest()))])
    assert keys.shape==(108,2) and np.array_equal(detail[keys[:,0]].reshape(-1,2,2,768),
          detail[keys[:,1]].reshape(-1,2,2,768)[:,:,::-1])
    mu=(detail[keys[:,0],::2]-detail[keys[:,0],1::2]).mean(1)
    contrast=mu/np.maximum(np.linalg.norm(mu,axis=1,keepdims=True),1e-12)
    centroid=np.stack([caption[owner==i].mean(0) for i in range(216)])
    assert np.isfinite(centroid).all()
    # Using annotation-matched positives only. Similar unrelated captions remain candidates in the metric.
    return dict(base=base,visual=features,rows=rows,members=keys,axis=contrast,
                ordinary=centroid-features,detail=detail,captions=caption,owner=owner,proof=manifest['features'])


def totals(affinity):
    return affinity.sum(1,keepdims=True).clip(min=1e-12)


def nearest(matrix,k):
    ids=np.argsort(-matrix,axis=1,kind='stable')[:,:k]
    return ids,np.take_along_axis(matrix,ids,axis=1)


def prediction(v,data,pair_subset):
    keys=data['members'][pair_subset]
    ids=keys.reshape(-1)
    support=data['visual']
    affinity=np.exp((v@support[ids].T-1.)/.05)
    best,look=nearest(affinity,10)
    lookup=data['ordinary'][ids][best]
    rank=(look[:,:,None]*lookup).sum(1)/totals(look)
    split=affinity.reshape(len(v),len(keys),2)
    j,w=nearest(split.sum(-1),10)
    evidence=np.take_along_axis(split[:,:,0]-split[:,:,1],j,axis=1)
    axes=data['axis'][pair_subset][j]
    fine=(evidence[:,:,None]*axes).sum(1)/totals(w)
    return rank,fine


def adjust(arr,r,f,a,b):
    if not a and not b:
        return arr
    y=arr+a*r+b*f
    return y/np.linalg.norm(y,axis=1,keepdims=True)


def fit(data):
    v=data['visual']
    targets=data['members']
    scores={k:np.empty_like(v) for k in ('rank','joint')}
    all_pairs=np.arange(len(targets))
    for fold in range(5):
        choose=all_pairs[fold::5]
        retained=~np.isin(all_pairs,choose)
        sub=targets[choose].ravel()
        assert not np.isin(sub,targets[retained].ravel()).any()
        r,f=prediction(v[sub],data,retained)
        scores['rank'][sub],scores['joint'][sub]=r,f

    def held(a,b):
        x=adjust(v,scores['rank'],scores['joint'],a,b)
        rank,correct=d.directional(x,data['captions'],data['owner'],data['detail'],np.arange(216),data['base'],.25)
        return dict(mR=float(rank['mR'].mean()),AB=int(correct.sum()),matched=int(correct[targets].all(1).sum()),
                    ordinary_trials={k:float(u.mean()) for k,u in rank.items() if k!='mR'})
    rp={a:held(a,0.) for a in RANK_STRENGTH}
    a=max(rp,key=lambda c:(round(rp[c]['mR'],12),-c))
    raised=rp[0.]
    best_rank=rp[a]
    joint={b:held(a,b) for b in DETAIL_STRENGTH}
    admissible=[b for b,report in joint.items() if b>0 and report['mR']>raised['mR']+1e-12 and
        report['AB']>=max(raised['AB'],best_rank['AB']) and report['matched']>=raised['matched'] and
        (report['AB']>best_rank['AB'] or report['matched']>best_rank['matched'])]
    b=max(admissible,key=lambda c:(round(joint[c]['mR'],12),-c)) if admissible else 0.
    return dict(baseline=raised,rank=rp,joint=joint,alpha=a,beta=b,pass_gate=b>0,
                proof=data['proof'],protocol=n.sha(ROOT/'相反图对残差口径.md'),entry=n.sha(Path(__file__)))


def results(data,baseline,caption,owner,detail,locations,alpha,beta):
    support=np.ones(len(data['members']),dtype=bool)
    r,f=prediction(baseline,data,support)
    outcome={}
    for arm,a,b in [('strict',0.,0.),('rank',alpha,0.),('joint',alpha,beta)]:
        v=adjust(baseline,r,f,a,b)
        outcome[arm]=d.directional(v,caption,owner,detail,locations,data['base'],.25)
    return outcome


def heldout(data,cfg):
    rows=n.ref.load_rows()
    b,i,h=n.ref.text_bank(rows)
    n.ref.ROOT=n.ARCHIVE
    v=n.ref.features('strict',rows)[0].double().numpy()
    reference=n.read(ROOT/'data_proof.json')['facts']
    assert not ({r['rgb_sha256'] for r in rows}&{r['rgb_sha256'] for r in reference.values()})
    output={}
    for k,slice_ in [('176',slice(0,176)),('24',slice(176,200)),('200',slice(0,200))]:
        total=len(rows[slice_])
        hists=results(data,v[slice_],b[i[slice_].flatten()].double().numpy(),np.arange(total).repeat(5),
                   h[slice_].double().numpy(),np.arange(total),cfg['alpha'],cfg['beta'])
        formatted={}
        for arm,(x,y) in hists.items():
            x.update({c:y[:,j].astype(float) for j,c in enumerate('DEFG')})
            x.update(DE=y[:,:2].mean(1),FG=y[:,2:].mean(1))
            formatted[arm]=x
        n.ref.CONTRASTS=[('rank','strict'),('joint','strict'),('joint','rank')]
        output[k]=n.ref.compare(rows[slice_],formatted)
    gate=output['200']['contrasts']['joint-strict']
    return dict(results=output,pass_gate=gate['mR']['mean']>1e-12 and gate['DE']['mean']>=-1e-12)


def save(file,x):
    (ROOT/file).write_text(json.dumps(x,indent=2,ensure_ascii=False,allow_nan=False)+'\n')


if __name__=='__main__':
    torch.set_num_threads(2)
    data=bundle()
    if sys.argv[1]=='fit':
        value=fit(data)
        save('训练图对缓存折外.json',value)
        print({k:v for k,v in value.items() if k in ('baseline','rank','joint','alpha','beta','pass_gate')})
    elif sys.argv[1]=='holdout':
        v=n.read(ROOT/'训练图对缓存折外.json')
        assert v['pass_gate'] and v['entry']==n.sha(Path(__file__))
        value=heldout(data,v)
        save('训练图对缓存留出.json',value)
        print(value['pass_gate'],value['results']['200']['contrasts']['joint-strict']['mR'],value['results']['200']['contrasts']['joint-strict']['DE'])
    else:
        raise ValueError(sys.argv[1])
