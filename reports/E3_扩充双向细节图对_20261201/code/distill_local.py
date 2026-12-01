"""Distil the cross-fitted teacher into the strict R3 generation parameters."""
import torch

from export import Data,full,ROOT,read,sha,save
from pairs_train_v2 import objective


def main():
    lock=read(ROOT/'distil_local_lock.json')
    assert all(sha(ROOT/k)==v for k,v in lock['code'].items())
    historic=read(ROOT/'training_decision.json')
    assert not historic['arms']['joint']['accepted']
    teacher_path=ROOT/'teacher/targets.pt'
    proof=read(ROOT/'教师锁.json')
    assert sha(teacher_path)==proof['proof'] and proof['protocol']==sha(ROOT/'先验蒸馏口径.md')
    targets=torch.load(teacher_path,map_location='cpu',weights_only=True)
    manifest=read(ROOT/'baseline/complete.json')
    assert targets['base']==manifest['features']==proof['source']
    old=ROOT/'baseline/greedy.pt'
    assert sha(old)==manifest['prior']
    train=Data()
    full.OUT=ROOT/'distil'
    startup=torch.load(old,map_location='cpu',weights_only=True)
    assert targets['index']==[r['image'] for r in train.rows]==[e['image'] for e in startup]
    baseline=torch.stack([z['visual'] for z in startup]).double()
    score=objective(train)
    initial,_=score(baseline)
    report=dict(initial=manifest['initial'],scores=initial,lock=sha(ROOT/'distil_local_lock.json'),
                targets=sha(teacher_path),arms={})
    first=read(ROOT/'training_decision_distil.json')
    assert all(not a['accepted'] for a in first['arms'].values())
    for arm in ('rank','joint'):
        for name, parameter in train.named.items():
            parameter.data.copy_(train.base[name])
        assert full.prior.param_digest(train.named)==train.start_digest
        target=targets[arm]
        assert target.shape==(216,768) and torch.isfinite(target).all()
        # The native readout emits normalized vectors. Normalizing inside the loss
        # makes its derivative correct even at the fp32 numerical error in that norm.
        parameter=baseline.detach().clone().requires_grad_()
        def mismatch(x):
            return (1.-torch.nn.functional.cosine_similarity(x.double(),target,dim=1)).mean()
        initial_distance=mismatch(parameter)
        gradient=torch.autograd.grad(initial_distance,parameter)[0]
        grad_archive=full.OUT/'gradients'/(arm+'.pt')
        known=full.OUT/'gradients'/(arm+'.json')
        if grad_archive.is_file() and known.is_file():
            raw=torch.load(grad_archive,map_location='cpu',weights_only=True)
            audit=read(known)
            assert len(audit)==216 and all(r['exact_terminal'] for r in audit)
        else:
            raw=train.gradient(startup,gradient,arm)
        scale=full.norm(raw)
        assert scale>0.
        for p in raw.values():
            p.div_(-scale)
        choice=dict(accepted=False,multiplier=0.,adapter=str(full.MODEL/'adapter'),sha256=full.INITIAL)
        outcomes=[]
        for mult in (1.,.5,.25):
            tag=f'distil/{arm}_local_{mult:g}'
            actual=train.move(raw,train.scale*mult)
            condition=ROOT/tag/'complete.json'
            if condition.exists():
                index=read(condition)
                file=ROOT/tag/'greedy.pt'
                assert sha(file)==index['prior'] and index['weights']==full.prior.param_digest(train.named)
                episodes=torch.load(file,map_location='cpu',weights_only=True)
            else:
                episodes=train.observe(tag)
            v=torch.stack([e['visual'] for e in episodes]).double()
            results,_=score(v)
            distance=mismatch(v).item()
            passed=distance<initial_distance.item()-1e-12 and results['mR']>initial['mR']+1e-12
            if arm=='joint':
                passed=passed and results['ab_correct']>=initial['ab_correct'] and results['all_four']>=initial['all_four']
            save(ROOT/tag/'metrics.json',dict(results,teacher_distance=distance,eligible=passed))
            outcomes.append(dict(multiplier=mult,actual=actual,mR=results['mR'],ab=results['ab_correct'],
                   all_four=results['all_four'],distance=distance,eligible=passed,tag=tag))
            print('teacher',arm, mult, distance, results['mR'],results['ab_correct'],results['all_four'],passed,flush=True)
            if passed:
                path=ROOT/'batches/a/models'/('distil_'+arm)/'adapter'
                train.model.save_pretrained(path)
                choice=dict(accepted=True,multiplier=mult,adapter=str(path),sha256=sha(path/full.WEIGHT))
                break
        choice['trials']=outcomes
        choice['baseline_distance']=initial_distance.item()
        report['arms'][arm]=choice
    assert all(p.grad is None and p._version==v for p,v in train.frozen)
    save(ROOT/'training_decision_distil_local.json',report)


if __name__=='__main__':
    main()
