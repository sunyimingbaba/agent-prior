"""Intervene on one exact archived AdamW step. Evaluate only its two training images."""
from pathlib import Path
import sys
import math
import torch
import torch.nn.functional as F
from replay import Replay,OUT,ROOT,ORIG,TRAJ,MODEL,LAM,open_record,read,save,sha,prior,compare_state


def gradient_lists(model, rf, aux, kind):
    for p,g,h in zip(model.params,rf,aux):
        p.grad=None
        if kind in ('combined','auxiliary') and h is not None:p.grad=h.to(p.device).mul_(LAM)
        if kind in ('combined','rfpo') and g is not None:
            if p.grad is None:p.grad=g.to(p.device)
            else:p.grad.add_(g.to(p.device))


def dot(a,b):
    return sum(float(torch.dot(x.double().reshape(-1),y.double().reshape(-1))) for x,y in zip(a,b) if x is not None and y is not None)


def at(model,entry,base=None):
    rows=[model.roster[m['index']] for m in entry['members']]
    ev=[]
    for row in rows:
        image,sample=open_record(model,row)
        ev.append(model.fine.generate(model.model,model.proc,row,image,sample))
    hard=[model.fine.targets[r['panel']][r['image']][:4] for r in rows]
    _,geometry=model.fine.directions.measure([v['visual'] for v in ev],hard,rows,'pair')
    previous=[];dirs=[];hid=[];act=[]
    for row,member in zip(rows,entry['members']):
        f=TRAJ/(row['image']+'.greedy.pt');assert sha(f)==member['greedy']
        original=torch.load(f,map_location='cpu',weights_only=True)
        previous.append(original['visual']);dirs.append(original['descent']);hid.append(original['hidden']);act.append(original['actions'])
    if base is None:
        differences=[float((v['visual']-o).abs().max()) for v,o in zip(ev,previous)]
        hidden_differences=[float((v['hidden']-h).abs().max()) for v,h in zip(ev,hid)]
        save(OUT/'before_precision.json',dict(visual_max_abs=differences,hidden_max_abs=hidden_differences,
                                             same_actions=[v['actions']==a for v,a in zip(ev,act)]))
        assert all(torch.equal(v['hidden'],h) and v['actions']==a for v,h,a in zip(ev,hid,act))
        assert max(differences)<1e-5 and abs(geometry['rank_loss']-entry['geometry']['rank_loss'])<1e-6
        assert abs(geometry['pair_loss']-entry['geometry']['pair_loss'])<1e-5
    feat=torch.stack([v['visual'] for v in ev]).double()
    delta=feat-torch.stack(previous).double()
    frozen=torch.tensor(entry['geometry']['bias'],dtype=torch.float64).abs()
    z=torch.tensor(geometry['separation'],dtype=torch.float64)
    return dict(parameter_sha256=prior.param_digest(model.named),rank_loss=geometry['rank_loss'],
                rank_i2t=geometry['rank_i2t'],rank_t2i=geometry['rank_t2i'],pair_loss=geometry['pair_loss'],
                frozen_center_pair_loss=float(F.softplus((frozen-z)/.02).mean()),margins=geometry['margins'],
                separation=geometry['separation'],bias=geometry['bias'],stopped_linear_loss_delta=float(-(delta*torch.stack(dirs)).sum()),
                visual_delta_norm=float(delta.norm()),actions=[v['actions'] for v in ev],tool_calls=[len(v['calls']) for v in ev]),ev


def record(model,entry,base,branch,rf,aux,start,records,out):
    metrics,ev=at(model,entry,base)
    f=ROOT/'predictions'/(branch+'.pt')
    f.parent.mkdir(exist_ok=True)
    prior.save_tensor(f,ev)
    dx=[p.detach().cpu()-start[n] for n,p in model.named.items()]
    n=math.sqrt(dot(dx,dx))
    if n>0:
        metrics.update(weight_step_norm=n,cos_to_rf_descent=-dot(dx,rf)/(n*math.sqrt(dot(rf,rf))),
                       cos_to_aux_descent=-dot(dx,aux)/(n*math.sqrt(dot(aux,aux))),
                       predicted_aux_linear_change=dot(dx,aux),predicted_rf_linear_change=dot(dx,rf))
    else:metrics['weight_step_norm']=0.
    metrics.update(prediction=sha(f),rank_change=metrics['rank_loss']-base['rank_loss'],
                   pair_change=metrics['pair_loss']-base['pair_loss'],
                   frozen_center_change=metrics['frozen_center_pair_loss']-base['frozen_center_pair_loss'])
    records[branch]=metrics
    save(out,records)
    print(branch,metrics['rank_change'],metrics['pair_change'],n,flush=True)
    return metrics


def main():
    proof=read(OUT/'reconstruction.json')
    assert proof['exact_steps']==20 and sha(ROOT/'state19.pt')==proof['restart_sha256']
    model=Replay()
    state=model.restore();entry=model.log[-1]
    assert entry['pair']=='805-868'
    # Warm up the frozen traced decoder with archived train-only hidden tensors, without a policy rollout.
    from margin import TRANS
    with torch.no_grad():
        for m in entry['members']:
            row=model.roster[m['index']];img,_=open_record(model,row)
            v=torch.load(TRAJ/(row['image']+'.greedy.pt'),map_location='cpu',weights_only=True)
            model.fine.cup(TRANS(img)[None].cuda(),v['hidden'][None].cuda())
    before,baseline_ev=at(model,entry)
    (ROOT/'predictions').mkdir(exist_ok=True)
    prior.save_tensor(ROOT/'predictions/before.pt',baseline_ev)
    before['prediction']=sha(ROOT/'predictions/before.pt')
    rf=model.gradients(entry)
    aux=[p.grad.detach().cpu() if p.grad is not None else None for p in model.params]
    records={'before':before}
    for name,kind,reset in [('combined','combined','none'),('rfpo_only','rfpo','none'),
                            ('aux_only','auxiliary','none'),('combined_clear_first_moment','combined','first'),
                            ('combined_fresh_adam','combined','all')]:
        state=model.restore()
        if reset=='first':
            for item in model.opt.state.values():item['exp_avg'].zero_()
        if reset=='all':model.opt=torch.optim.AdamW(model.params,lr=5e-6)
        gradient_lists(model,rf,aux,kind)
        norm=float(torch.nn.utils.clip_grad_norm_(model.params,1.,error_if_nonfinite=True))
        model.opt.step()
        if name=='combined':
            assert norm==entry['norm'] and prior.param_digest(model.named)==entry['after_weights']
            reference=torch.load(MODEL/'resume.pt',map_location='cpu',mmap=True,weights_only=True)
            compare_state(model.opt.state_dict(),reference['opt'])
            del reference
        stats=record(model,entry,before,name,rf,aux,state['weights'],records,OUT/'branches.json')
        stats['preclip_norm']=norm
    radius=records['combined']['weight_step_norm']
    aux_norm=math.sqrt(dot(aux,aux))
    for factor in (.0625,.25):
        for sign in (1,-1):
            model.restore()
            with torch.no_grad():
                for param,grad in zip(model.params,aux):
                    if grad is not None:param.add_(grad.to(param.device),alpha=-sign*factor*radius/aux_norm)
            name=f'sgd_aux_{"descent" if sign>0 else "ascent"}_{factor}'
            stats=record(model,entry,before,name,rf,aux,state['weights'],records,OUT/'branches.json')
            stats['requested_radius']=factor*radius
        plus=records[f'sgd_aux_descent_{factor}'];minus=records[f'sgd_aux_ascent_{factor}']
        records[f'sgd_fd_{factor}']=dict(epsilon=factor*radius,analytic_stopped_linear=-aux_norm,
              fd_stopped_linear=(plus['stopped_linear_loss_delta']-minus['stopped_linear_loss_delta'])/(2*factor*radius),
              fd_rank=(plus['rank_loss']-minus['rank_loss'])/(2*factor*radius),
              fd_pair=(plus['pair_loss']-minus['pair_loss'])/(2*factor*radius),
              fd_frozen_center=(plus['frozen_center_pair_loss']-minus['frozen_center_pair_loss'])/(2*factor*radius))
    save(OUT/'branches.json',records)


if __name__=='__main__':main()
