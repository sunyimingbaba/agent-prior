"""Reuse sealed gradients to allow positive first-order room on the protection constraint."""
from pathlib import Path

import numpy as np
import torch

import constrained as c
from constrained_resume import Runner

ROOT=c.ROOT


def protected_move(gram, protect_min):
    """Closest to rank under both protection and repair bounds, after unit normalization."""
    target=np.array([protect_min,.2])
    normal=np.array([1.,0.,0.])
    # The protective lower bound is enforced before normalization as in the initial protocol.
    candidates=[]
    for active in ((0,),(1,),(0,1)):
        subset=np.array(active)+1
        g=gram[np.ix_(subset,subset)]
        if np.linalg.cond(g)>1e10:
            continue
        gradient=normal.copy()
        weights=np.linalg.solve(g,target[list(active)]-(gram@gradient)[subset])
        if (weights < -1e-12).any():
            continue
        gradient[subset]=weights
        projections=gram@gradient
        if projections[0]>0 and np.all(projections[1:]>=target-1e-12):
            move=gradient-normal
            candidates.append((float(move@gram@move),gradient))
    if not candidates:
        return None
    _,q=min(candidates,key=lambda pair:pair[0])
    return q/np.sqrt(q@gram@q)


def main():
    full=c.full
    original=full.prior.read(ROOT/'training_decision.json')
    assert original['arms']['rank']['accepted'] and not original['arms']['joint']['accepted']
    assert full.sha(Path(original['arms']['rank']['adapter'])/full.WEIGHT)==original['arms']['rank']['sha256']
    evidence=full.prior.read(full.OUT/'gradients/geometry.json')
    assert evidence['names']==['rank','protect','repair'] and len(original['arms']['joint']['trials'])==3
    baseline=original['initial_metrics']
    slopes=[max(0.,baseline['preserve_margin']-p['metrics']['preserve_margin'])/
            (p['actual_l2']*evidence['gradient_norms'][1]) for p in original['arms']['joint']['trials']]
    protect_min=max(slopes)+.05
    gram=np.asarray(evidence['gram'])
    coeff=protected_move(gram,protect_min)
    assert coeff is not None
    fit=Runner()
    start,_=fit.start()
    assert all(start[k]==z for k,z in baseline.items())
    raw=[]
    for label,norm in zip(evidence['names'],evidence['gradient_norms'],strict=True):
        p=full.OUT/'gradients'/(label+'.pt')
        g=torch.load(p,map_location='cpu',weights_only=True)
        assert full.norm(g)==norm
        for value in g.values():
            value.div_(-norm)
        raw.append(g)
    direction={k:sum(float(v)*g[k] for v,g in zip(coeff,raw,strict=True) if v) for k in raw[0]}
    assert abs(full.norm(direction)-1.)<1e-10
    result={'initial_sha256':original['initial_sha256'],'initial_metrics':baseline,
            'original_decision':full.sha(ROOT/'training_decision.json'),'arms':{'rank':original['arms']['rank']},
            'slack':dict(empirical_normalized_slopes=slopes,bound=protect_min,chart=coeff.tolist(),
                         projections=(gram@coeff).tolist(),protocol=full.sha(ROOT/'有限步修正口径.md'))}
    trials=[]
    joint=dict(accepted=False,multiplier=0.,adapter=str(full.MODEL/'adapter'),sha256=full.INITIAL)
    for multiplier in (2.,1.,.5):
        label='joint_slack_'+{2.:'double',1.:'single',.5:'half'}[multiplier]
        actual=fit.move(direction,multiplier*fit.scale)
        _,metric,_=fit.generate(label)
        gates=dict(rank_loss_down=metric['rank_loss']<baseline['rank_loss'],
                   mR_up=metric['mR']>baseline['mR']+1e-12,
                   ab_safe=metric['ab_correct']>=baseline['ab_correct'],
                   pairs_safe=metric['pair_wordings_correct']>=baseline['pair_wordings_correct'],
                   protect_safe=metric['preserve_margin']>=baseline['preserve_margin']-1e-12,
                   rescue_up=metric['rescue_margin']>baseline['rescue_margin']+1e-12)
        trials.append(dict(multiplier=multiplier,actual_l2=actual,tag=label,metrics=metric,gates=gates))
        if all(gates.values()):
            path=ROOT/'batches/a/models/joint_slack/adapter'
            fit.model.save_pretrained(path)
            joint=dict(accepted=True,multiplier=multiplier,adapter=str(path),sha256=full.sha(path/full.WEIGHT))
            break
    joint['trials']=trials
    result['arms']['joint']=joint
    full.save(ROOT/'training_decision_slack.json',result)
    print(result['slack'],joint['accepted'],joint['multiplier'],flush=True)


if __name__=='__main__':
    main()
