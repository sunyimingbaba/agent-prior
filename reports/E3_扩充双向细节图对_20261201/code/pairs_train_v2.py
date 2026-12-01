"""Train a calibrated ranking arm and a bidirectional contrast-pair arm from the same policy."""
from pathlib import Path
import hashlib
import sys

import numpy as np
import torch
import torch.nn.functional as F

from export import Data, full, ROOT, BASE, read, sha, save

EPS=1e-12


def cutoffs(scores,gold):
    top=scores.masked_fill(~gold,-torch.inf).amax(1)
    negatives=scores.masked_fill(gold,-torch.inf).topk(10,dim=1).values
    return F.softplus((negatives[:,[0,4,9]]-top[:,None])/.02).mean()


def objective(data):
    rows=data.rows
    actual_index=torch.tensor([r['gallery_index'] for r in rows])
    assert sorted(actual_index.tolist())==list(range(216))
    gallery=data.fine.directions
    with np.load(full.SOURCE/'inputs/gallery.npz') as g:
        train40_index=actual_index[:40]
        chosen=~g['gold'][train40_index].any(0)
    assert chosen.sum()==170
    reference=gallery.texts[chosen]
    captions=gallery.texts
    occurrences=read(BASE/'strict_full40_owner_20261201/inputs/visible_occurrences.json')
    owner=torch.tensor(occurrences['owners'])
    column=torch.tensor(occurrences['columns'])
    assert owner.numel()==656 and owner.unique().numel()==216
    gold=actual_index[:,None]==owner[None,:]
    by_pair={}
    for j,row in enumerate(rows):
        by_pair.setdefault(row['pair'],[]).append(j)
    members=torch.tensor([sorted(indices,key=lambda i:rows[i]['side']) for indices in by_pair.values()])
    assert members.shape==(108,2)
    target=torch.stack([data.fine.targets[r['panel']][r['image']][:4] for r in rows]).double().view(216,2,2,-1)
    for pair in members.tolist():
        a,b=[rows[j] for j in pair]
        assert a['attribute']==b['attribute'] and [a['side'],b['side']]==[0,1]
        assert a['A']==b['A'][::-1] and a['B']==b['B'][::-1]
    assert torch.equal(target[members[:,0]],target[members[:,1]].flip(2))
    attribute=[rows[i]['attribute'] for i in members[:,0]]
    labels=tuple(dict.fromkeys(attribute))
    weight=torch.tensor([1./(len(labels)*attribute.count(a)) for a in attribute],dtype=torch.float64)
    assert len(labels)==22 and torch.isclose(weight.sum(),torch.tensor(1.,dtype=torch.float64))
    expected=target[members[:,0]]
    def margins(matrix,anti=False):
        diag=matrix.diagonal(dim1=-2,dim2=-1)
        flip=matrix.flip(-1 if not anti else -2).diagonal(dim1=-2,dim2=-1)
        return diag-flip
    def model(visual, gradients=False):
        x=visual.double().detach().cpu().requires_grad_(gradients)
        base=(x@captions.T)[:,column]
        bias=.25*(x@reference.T).topk(10,dim=1).values.mean(1)
        adjusted=base-bias[:,None]
        rloss=(cutoffs(base,gold)+cutoffs(adjusted.T,gold.T))/2
        s=torch.einsum('pid,pwjd->pwij',x[members],expected)
        a=margins(s)
        t=margins(s-bias[members][:,None,:,None],anti=True)
        details=torch.cat((a,t),dim=-1)
        dloss=(F.softplus(-details/.02).mean((1,2))*weight).sum()
        hits=a>0
        hit_text=t>0
        all_four=(details>0).all(-1)
        raw=full.prior.evaluate(base.detach().numpy(),gold.numpy())
        calibrated=full.prior.evaluate(adjusted.detach().numpy(),gold.numpy())
        recalls={k:float((raw if k.startswith('I2T') else calibrated)[k].mean()) for k in raw}
        trained_by_attr={label:dict(pairs=attribute.count(label),
                 ab=int(hits[[u==label for u in attribute]].sum()),
                 t2i=int(hit_text[[u==label for u in attribute]].sum()),
                 allfour=int(all_four[[u==label for u in attribute]].sum()))
                 for label in labels}
        evidence=dict(mR=float(np.mean(list(recalls.values()))),recalls=recalls,rank_loss=rloss.item(),
           detail_loss=dloss.item(),ab_correct=int(hits.sum()),both_images=int(hits.all(-1).sum()),
           t2i_correct=int(hit_text.sum()),all_four=int(all_four.sum()),by_attribute=trained_by_attr,
           trained40_mask=(members<40).all(1).tolist(),
           ab_flags=hits.tolist(),four_flags=all_four.tolist(),pairs=list(by_pair))
        if not gradients:
            return evidence,None
        return evidence,(torch.autograd.grad(rloss,x,retain_graph=True)[0],torch.autograd.grad(dloss,x)[0])
    return model


def get_gradients(data, observed, signals):
    norms={}
    gradients={}
    full.OUT=ROOT/'training'
    for tag,signal in zip(('rank','detail'),signals,strict=True):
        p=full.OUT/'gradients'/(tag+'.pt')
        trace=full.OUT/'gradients'/(tag+'.json')
        if p.exists() and trace.exists():
            gradient=torch.load(p,map_location='cpu',weights_only=True)
            check=read(trace)
            assert len(check)==216 and all(x['exact_terminal'] for x in check)
        else:
            gradient=data.gradient(observed,signal,tag)
        norm=full.norm(gradient)
        assert np.isfinite(norm) and norm>0
        norms[tag]=norm
        for p in gradient.values():
            p.div_(-norm)
        gradients[tag]=gradient
    return gradients,norms


def dot(a,b):
    return sum((x*b[name]).sum().item() for name,x in a.items())


def choose_directions(data,start,signals):
    gradients,norms=get_gradients(data,start,signals)
    rank,detail=gradients['rank'],gradients['detail']
    cosine=dot(rank,detail)
    correction=max(.15-cosine,.15*(1.-cosine))
    joint={name:g+correction*detail[name] for name,g in rank.items()}
    rescale=full.norm(joint)
    for p in joint.values():
        p.div_(rescale)
    save(ROOT/'training/geometry.json',dict(norms=norms,cosine=cosine,coefficient=correction,
         rank_projection=dot(rank,joint),detail_projection=dot(detail,joint),reference_scale=data.scale))
    return {'rank':rank,'joint':joint}


def main():
    frozen=read(ROOT/'training_lock_v2.json')
    assert all(sha(ROOT/k)==v for k,v in frozen['file_hashes'].items())
    assert sha(ROOT/'baseline/complete.json')==frozen['baseline_manifest']
    data=Data()
    start_path=ROOT/'baseline/greedy.pt'
    archive=read(ROOT/'baseline/complete.json')
    assert sha(start_path)==archive['prior']
    start=torch.load(start_path,map_location='cpu',weights_only=True)
    assert [o['image'] for o in start]==[r['image'] for r in data.rows]
    assert all(o['actions'] in [[[151645]],[[151643]]] for o in start)
    scorer=objective(data)
    initial,signals=scorer(torch.stack([z['visual'] for z in start]),gradients=True)
    save(ROOT/'training/initial.json',initial)
    directions=choose_directions(data,start,signals)
    policy=dict(initial=archive['initial'],baseline=sha(ROOT/'baseline/complete.json'),arms={},
                lock=sha(ROOT/'training_lock_v2.json'),reuse_if_equal=False)
    for name,expert in directions.items():
        records=[]
        final=dict(accepted=False,adapter=str(full.MODEL/'adapter'),sha256=full.INITIAL,multiplier=0.)
        for multiplier in (4.,2.,1.):
            relative=f'training/{name}_{int(multiplier)}'
            length=data.move(expert,data.scale*multiplier)
            written=ROOT/relative/'complete.json'
            if written.exists():
                entry=read(written)
                assert entry['weights']==full.prior.param_digest(data.named)
                p=ROOT/relative/'greedy.pt'
                assert sha(p)==entry['prior']
                evaluated=torch.load(p,map_location='cpu',weights_only=True)
            else:
                evaluated=data.observe(relative)
            metrics,_=scorer(torch.stack([z['visual'] for z in evaluated]))
            eligible=metrics['mR']>initial['mR']+EPS and metrics['rank_loss']<initial['rank_loss']
            if name=='joint':
                eligible=eligible and metrics['ab_correct']>=initial['ab_correct'] and metrics['all_four']>=initial['all_four']
            save(ROOT/relative/'metrics.json',metrics)
            records.append(dict(name=relative,multiplier=multiplier,actual=length,accepted=eligible,
                                mR=metrics['mR'],ab=metrics['ab_correct'],all_four=metrics['all_four']))
            print(name,multiplier,{k:metrics[k] for k in ('mR','ab_correct','t2i_correct','all_four')},eligible,flush=True)
            if eligible:
                adapter=ROOT/'batches/a/models'/name/'adapter'
                data.model.save_pretrained(adapter)
                final=dict(accepted=True,adapter=str(adapter),sha256=sha(adapter/full.WEIGHT),multiplier=multiplier)
                break
        final['trials']=records
        policy['arms'][name]=final
    assert all(p.grad is None and p._version==version for p,version in data.frozen)
    policy['reuse_if_equal']=policy['arms']['rank']['sha256']==policy['arms']['joint']['sha256']
    save(ROOT/'training_decision.json',policy)


if __name__=='__main__':
    main()
