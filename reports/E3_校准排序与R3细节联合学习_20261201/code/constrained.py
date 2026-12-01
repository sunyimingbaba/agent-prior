"""One LoRA update with an explicitly constrained ranking direction and exact one-shot checks."""
from pathlib import Path
import sys

import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT.parent
UNIQUE=BASE/'strict_full40_20261201'
OWNER=BASE/'strict_full40_owner_20261201'
sys.path[:0]=[str(UNIQUE/'replay_fix'),str(OWNER/'training')]
import resume_two_heads as fixed
import full

full.ROOT=ROOT
full.OUT=ROOT/'evidence'
EPS=1e-12


def objective_factory(start, runner):
    rows,pairs=runner.rows,runner.pairs
    gallery=runner.fine.directions
    with np.load(full.SOURCE/'inputs/gallery.npz') as src:
        image_index=torch.tensor([r['gallery_index'] for r in rows])
        eligible=~src['gold'][image_index.tolist()].any(0)
        assert eligible.sum()==170
        assert np.array_equal(gallery.positive.numpy(),src['gold'])
        ref=gallery.texts[eligible]
        base_scores=gallery.frozen.detach()
        xbase=torch.as_tensor(src['strict_visual']).double()
        torch.testing.assert_close(base_scores,xbase@gallery.texts.T,rtol=0,atol=1e-12)
    occurrence=full.prior.read(OWNER/'inputs/visible_occurrences.json')
    owner=torch.tensor(occurrence['owners'])
    columns=torch.tensor(occurrence['columns'])
    membership=image_index[:,None]==owner[None,:]
    train_text=membership.any(0)
    gold=torch.arange(len(base_scores))[:,None]==owner[None,:]
    assert len(owner)==656 and len(base_scores)==216
    targets=torch.stack([runner.fine.targets[r['panel']][r['image']][:4] for r in rows]).double().view(40,2,2,-1)
    members=torch.tensor([[m['index'] for m in p['members']] for p in pairs])
    assert torch.equal(targets[members[:,0]],targets[members[:,1]].flip(2))
    axis=targets[:,:,0]-targets[:,:,1]
    def margins(z):
        return (axis*z[:,None]).sum(-1)

    baseline=margins(start.double())
    positive=baseline>0
    old_weak=baseline[members].amin(1)
    unresolved=old_weak<=0
    safe_weight=torch.exp(-baseline.abs()/.02)*positive
    repair_weight=torch.exp(-old_weak.abs()/.02)*unresolved
    safe_weight/=safe_weight.sum()
    repair_weight/=repair_weight.sum()
    def calculate(visual):
        x=visual.detach().double().cpu().requires_grad_()
        ordinary=base_scores.index_copy(0,image_index,x@gallery.texts.T)[:,columns]
        all_visual=xbase.index_copy(0,image_index,x)
        bias=.25*(all_visual@ref.T).topk(10,dim=1).values.mean(1)
        calibrated=ordinary-bias[:,None]
        rank=(full.cutoff_loss(ordinary[image_index],gold[image_index])+
              full.cutoff_loss(calibrated.T[train_text],gold.T[train_text]))/2
        margin=margins(x)
        bottleneck=margin[members].amin(1)
        protect=(margin*safe_weight).sum()
        rescue=(bottleneck*repair_weight).sum()
        gr=torch.autograd.grad(rank,x)[0]
        keep=torch.autograd.grad(-protect,x,retain_graph=True)[0]
        help_=torch.autograd.grad(-rescue,x)[0]
        hit=(margin>0)
        raw=full.prior.evaluate(ordinary.detach().numpy(),gold.numpy())
        cal=full.prior.evaluate(calibrated.detach().numpy(),gold.numpy())
        ordinary_recall={k:float(raw[k][image_index.numpy()].mean()) if k.startswith('I2T')
                         else float(cal[k][train_text.numpy()].mean()) for k in raw}
        # Track the official six-term aggregate on the entire training candidate gallery as well.
        gallery_recall={k:float((raw if k.startswith('I2T') else cal)[k].mean()) for k in raw}
        z=dict(rank_loss=rank.item(),preserve_margin=protect.item(),rescue_margin=rescue.item(),
               old_correct_held=int((hit&positive).sum()),ab_correct=int(hit.sum()),
               pair_wordings_correct=int(hit[members].all(1).sum()),margins=margin.detach().tolist(),
               trained_query_recall=ordinary_recall,recall=gallery_recall,mR=float(np.mean(list(gallery_recall.values()))))
        return z,(gr,keep,help_)
    return calculate


class Runner(fixed.Runner):
    def __init__(self):
        target=full.OUT
        full.OUT=UNIQUE/'evidence'
        try:
            super().__init__()
        finally:
            full.OUT=target
        x=torch.stack([o['visual'] for o in self.start_obs])
        self.metrics=objective_factory(x,self)
        full.metric_vectors=lambda visual,fine,rows,pairs:self.metrics(visual)

    def start(self):
        x=torch.stack([o['visual'] for o in self.start_obs])
        result,signal=self.metrics(x)
        full.save(ROOT/'evidence/start/metrics.json',result)
        return result,signal


def dot(a,b):
    return sum(torch.sum(a[name]*b[name]).item() for name in a)


def project(gram):
    """Projection of the unconstrained ranking update onto two linear half spaces."""
    desired=np.array([0.,.2])
    direction=np.array([1.,0.,0.])
    points=[]
    for active in ((),(0,),(1,),(0,1)):
        coeff=direction.copy()
        ids=np.asarray(active,dtype=int)+1
        if len(ids):
            mat=gram[np.ix_(ids,ids)]
            if np.linalg.cond(mat)>1e10:
                continue
            multiplier=np.linalg.solve(mat,desired[list(active)]-(gram@direction)[ids])
            if np.any(multiplier< -EPS):
                continue
            coeff[ids]=multiplier
        if (gram@coeff)[0]>0 and np.all((gram@coeff)[1:]>=desired-EPS):
            delta=coeff-direction
            points.append((float(delta@gram@delta),coeff))
    if not points:
        return None
    _,point=min(points,key=lambda z:z[0])
    return point/np.sqrt(point@gram@point)


def run():
    seal=full.prior.read(ROOT/'preregistered.json')
    for key,digest in seal['files'].items():
        assert full.sha(ROOT/key)==digest
    for key,digest in seal['external'].items():
        assert full.sha(BASE/key)==digest
    fit=Runner()
    stats,signals=fit.start()
    names=('rank','protect','repair')
    learned=[]
    norms=[]
    for signal,label in zip(signals,names,strict=True):
        gradient_file=full.OUT/'gradients'/(label+'.pt')
        audit=full.OUT/'gradients'/(label+'.json')
        if gradient_file.is_file() and audit.is_file():
            check=full.prior.read(audit)
            assert len(check)==40 and all(row['exact_terminal'] for row in check)
            g=torch.load(gradient_file,map_location='cpu',weights_only=True)
        else:
            g=fit.gradient(fit.start_obs,signal,label)
        scale=full.norm(g)
        norms.append(scale)
        assert scale>0 and np.isfinite(scale)
        for v in g.values():v.div_(-scale)
        learned.append(g)
    gram=np.array([[dot(a,b) for b in learned] for a in learned])
    coeff=project(gram)
    full.save(full.OUT/'gradients/geometry.json',dict(names=names,gradient_norms=norms,
              gram=gram.tolist(),rank_direction=[1.,0.,0.],joint_direction=None if coeff is None else coeff.tolist(),
              projections=None if coeff is None else (gram@coeff).tolist(),l2=fit.scale))
    decision=dict(initial_sha256=full.INITIAL,initial_metrics=stats,arms={})
    for arm,c in [('rank',np.array([1.,0.,0.])),('joint',coeff)]:
        records=[]
        choice=dict(accepted=False,multiplier=0.,adapter=str(full.MODEL/'adapter'),sha256=full.INITIAL)
        if c is not None:
            update={key:sum(float(w)*g[key] for w,g in zip(c,learned,strict=True) if w)
                    for key in learned[0]}
            assert abs(full.norm(update)-1.)<1e-10
            for multiplier in (2.,1.,.5):
                stage=arm+{2.:'_double',1.:'_single',.5:'_half'}[multiplier]
                actual=fit.move(update,multiplier*fit.scale)
                _,metric,_=fit.generate(stage)
                eligibility=dict(rank_loss_down=metric['rank_loss']<stats['rank_loss'],
                                 mR_up=metric['mR']>stats['mR']+EPS)
                if arm=='joint':
                    eligibility.update(ab_safe=metric['ab_correct']>=stats['ab_correct'],
                       pairs_safe=metric['pair_wordings_correct']>=stats['pair_wordings_correct'],
                       protect_safe=metric['preserve_margin']>=stats['preserve_margin']-EPS,
                       rescue_up=metric['rescue_margin']>stats['rescue_margin']+EPS)
                records.append(dict(multiplier=multiplier,actual_l2=actual,metrics=metric,gates=eligibility,tag=stage))
                if all(eligibility.values()):
                    path=ROOT/'batches/a/models'/arm/'adapter'
                    fit.model.save_pretrained(path)
                    choice=dict(accepted=True,multiplier=multiplier,adapter=str(path),sha256=full.sha(path/full.WEIGHT))
                    break
        choice['trials']=records
        decision['arms'][arm]=choice
        full.save(ROOT/'batches/a/models'/arm/'complete.json',choice)
        print(arm,choice['accepted'],choice['multiplier'],flush=True)
    assert all(p.grad is None and p._version==v for p,v in fit.frozen)
    full.save(ROOT/'training_decision.json',decision)
    (ROOT/'training.done').touch()


if __name__=='__main__':
    run()
