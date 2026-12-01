"""Fit a small shared residual on calibrated ranks and natural opposite-image pairs."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
PREV = ROOT.parent/'E3_统一观察提示与首尾先验_20261201'
sys.path.insert(0,str(PREV/'code'))
import directional as d
import normalize as n

CUTOFFS=(1,5,10)
SCALES=(0.,.25,.5,1.)


def basis():
    native_file=n.ref.CANONICAL/'features.pt'
    assert n.sha(native_file)==n.read(n.ref.CANONICAL/'index.json')['sha256']
    native=torch.load(native_file,weights_only=True,map_location='cpu')['features'].double().numpy()
    data=n.frozen_basis(native)
    cfg=n.read(PREV/'文找图训练选择.json')
    assert cfg['joint']==.25 and cfg['inputs']==data['proof']
    mu=data['vref'].mean(0)
    # The leading right singular vectors are fixed using only the 176 reference images.
    _,singular,vectors=np.linalg.svd(data['vref']-mu,full_matrices=False)
    assert len(vectors)>=16 and singular[15]>0
    data['mu']=torch.from_numpy(mu)
    data['pc']=torch.from_numpy(vectors[:16].T.copy())
    data['prior_choice']=n.sha(PREV/'文找图训练选择.json')
    return data


def adapt(x, w, data, scale=1.):
    if scale==0.:
        return x
    coordinates=(x-data['mu'])@data['pc']
    residual=(coordinates*torch.expm1(w*scale))@data['pc'].T
    return F.normalize(x+residual,dim=-1)


def rank_loss(scores,gold):
    best=scores.masked_fill(~gold,-torch.inf).amax(1)
    neg=scores.masked_fill(gold,-torch.inf).topk(10,dim=1).values
    return F.softplus((neg[:,[0,4,9]]-best[:,None])/.02).mean()


def groups(data):
    names=list(dict.fromkeys(r['pair'] for r in data['train']))
    assert len(names)==20
    ix=[[i for i,r in enumerate(data['train']) if r['pair']==name] for name in names]
    assert all(len(pair)==2 for pair in ix)
    order=sorted(range(len(names)),key=lambda i:hashlib.sha256(names[i].encode()).hexdigest())
    return names,np.array(ix),[order[j::5] for j in range(5)]


def solve(data, members, excluded):
    all_rows=torch.from_numpy(data['visual'])
    all_query=torch.from_numpy(data['captions'])
    reference=torch.from_numpy(data['tref'])
    train_ids=data['indices']
    removed=train_ids[excluded]
    keep_image=~np.isin(np.arange(len(all_rows)),removed)
    keep_caption=~np.isin(data['owners'],removed)
    image,query=all_rows[keep_image],all_query[keep_caption]
    owners=data['owners'][keep_caption]
    image_ids=np.arange(len(all_rows))[keep_image]
    gold=torch.from_numpy(image_ids[:,None]==owners[None,:])
    valid=np.isin(image_ids,train_ids)
    valid_text=np.isin(owners,train_ids)
    assert int(valid.sum())==40-len(excluded) and gold.any(1).all() and gold.any(0).all()
    detail=all_rows[train_ids[members].ravel()]
    description=torch.from_numpy(data['detail'])[members]
    axis=description[:,:,::2]-description[:,:,1::2]
    initial=torch.einsum('pjd,pjwd->pjw',detail.reshape(len(members),2,-1),axis)
    calibrate=lambda z:.25*(z@reference.T).topk(10,dim=1).values.mean(1)
    correct=initial>0
    old_pair_wrong=~correct.all(1)

    def objectives(w):
        x=adapt(image,w,data)
        sim=x@query.T
        rank=(rank_loss(sim[valid],gold[valid])+rank_loss((sim-calibrate(x)[:,None]).T[valid_text],gold.T[valid_text]))/2
        changes=adapt(detail,w,data).reshape(len(members),2,-1)
        margin=torch.einsum('pjd,pjwd->pjw',changes,axis)
        protect=(F.relu((initial-margin)/.02).square()*correct).sum()/correct.sum()
        weak=margin.amin(1)
        repair=F.softplus(-weak[old_pair_wrong]/.02).mean()
        return rank,(repair+protect)/2

    w0=torch.zeros(16,dtype=torch.float64,requires_grad=True)
    a,b=objectives(w0)
    gr=torch.autograd.grad(a,w0)[0]
    gd=torch.autograd.grad(b,w0)[0]
    strength=float(gr.norm()/gd.norm())
    assert np.isfinite(strength) and strength>0
    out={}
    for arm,weight in [('rank',0.),('joint',strength)]:
        w=w0.detach().clone().requires_grad_()
        optimizer=torch.optim.LBFGS([w],lr=1.,max_iter=25,line_search_fn='strong_wolfe',
                                     tolerance_grad=1e-9,tolerance_change=1e-12)
        calls=0
        def closure():
            nonlocal calls
            calls+=1
            optimizer.zero_grad()
            ar,ab=objectives(w)
            loss=ar+weight*ab+.5*w.square().mean()
            loss.backward()
            return loss
        optimizer.step(closure)
        ar,ab=objectives(w)
        assert torch.isfinite(w).all()
        out[arm]=dict(w=w.detach().tolist(),calls=calls,
                      rank_before=float(a.detach()),detail_before=float(b.detach()),
                      rank_after=float(ar.detach()),detail_after=float(ab.detach()))
    diagnostics=dict(gradient_cosine=float(F.cosine_similarity(gr,gd,dim=0)),detail_weight=strength)
    return out,diagnostics


def scores(x,data,ix):
    m,ab=d.directional(x,data['captions'],data['owners'],data['detail'],data['indices'],data,.25)
    inds=data['indices']
    return dict(mR=float(m['mR'][inds].mean()),AB=int(ab.sum()),pair_wordings=int(ab[ix].all(1).sum()),
                recalls={k:float(v[inds].mean()) for k,v in m.items() if k!='mR'},
                per_question=ab.tolist())


def fit(data):
    names,indices,folds=groups(data)
    visual=torch.from_numpy(data['visual'])
    pieces={arm:{s:visual.clone() for s in SCALES} for arm in ('rank','joint')}
    records=[]
    for group in folds:
        exclude=indices[group].ravel()
        subset=np.delete(indices,group,axis=0)
        models,diagnostics=solve(data,subset,exclude)
        changed=data['indices'][exclude]
        for arm,trials in pieces.items():
            w=torch.tensor(models[arm]['w'],dtype=torch.float64)
            for scale,projection in trials.items():
                projection[changed]=adapt(visual[changed],w,data,scale)
        records.append(dict(pairs=[names[j] for j in group],models=models,**diagnostics))
        print('fold',len(records),flush=True)
    base=scores(visual.numpy(),data,indices)
    measurements={}
    chosen={}
    for arm,trials in pieces.items():
        m={s:scores(x.numpy(),data,indices) for s,x in trials.items()}
        measurements[arm]=m
        picks=[s for s in SCALES if arm=='rank' or
               (m[s]['AB']>=base['AB'] and m[s]['pair_wordings']>=base['pair_wordings'])]
        chosen[arm]=max(picks,key=lambda s:(round(m[s]['mR'],12),-s))
    pass_gate=chosen['joint']>0. and measurements['joint'][chosen['joint']]['mR']>base['mR']+1e-12
    arms={}
    if pass_gate:
        arms,_=solve(data,indices,[])
    return dict(baseline=base,measurements=measurements,scale=chosen,pass_gate=pass_gate,
                all_training=arms,folds=records,inputs=data['proof'],calibration=data['prior_choice'],
                code=n.sha(Path(__file__)),protocol=n.sha(ROOT/'实验口径.md'),
                pc=data['pc'].tolist(),mu=data['mu'].tolist())


def store(file,value):
    (ROOT/file).write_text(json.dumps(value,indent=2,allow_nan=False,ensure_ascii=False)+'\n')


if __name__=='__main__':
    torch.set_num_threads(2)
    data=basis()
    result=fit(data)
    store('训练交叉核验.json',result)
    print({k:result[k] for k in ('pass_gate','scale')})
    for arm,key in result['scale'].items():
        m=result['measurements'][arm][key]
        print(arm,{k:m[k] for k in ('mR','AB','pair_wordings')})
