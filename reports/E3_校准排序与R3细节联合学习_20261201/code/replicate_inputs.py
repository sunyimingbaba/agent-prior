"""Repeat the fixed two-displacement treatment on distinct prior strict checkpoints."""
from pathlib import Path
import sys

import numpy as np
import torch

import constrained as c
import scale
from margin import TRANS,reader

full=c.full
TOP=c.ROOT
SCHOOL=c.BASE
BaseRunner=full.Runner


class Replica(BaseRunner):
    def __init__(self):
        super().__init__()
        first=self.rows[0]['image']
        hot=self.fine.cup
        cold=reader().eval()
        for param in cold.parameters():
            param.requires_grad_(False)
        self.frozen.extend([(p,p._version) for p in cold.parameters()])
        generate,backward=self.fine.generate,self.fine.backward
        def reproduce(row, fn, *args):
            self.fine.cup=cold if row['image']==first else hot
            with torch.jit.optimized_execution(row['image']!=first):
                return fn(*args)
        self.fine.generate=lambda model,proc,row,image,sample:reproduce(row,generate,model,proc,row,image,sample)
        self.fine.backward=lambda model,row,image,sample,evidence,direction:reproduce(
            row,backward,model,row,image,sample,evidence,direction)
        known=torch.load(c.UNIQUE/'evidence/start/greedy.pt',map_location='cpu',weights_only=True)
        im,_=self.examples[5]
        x=TRANS(im)[None].cuda()
        h=known[5]['hidden'][None].cuda()
        for grad in (False,True):
            with torch.set_grad_enabled(grad):
                for _ in range(4):
                    hot(x,h.detach().requires_grad_(grad))
        self.start_obs=[]
        archive=full.OUT/'start/greedy.pt'
        if archive.exists():
            self.start_obs=torch.load(archive,map_location='cpu',weights_only=True)
        else:
            for r,(im,sample) in zip(self.rows,self.examples,strict=True):
                self.start_obs.append(self.fine.generate(self.model,self.proc,r,im,sample))
            full.tensor_save(archive,self.start_obs)
        assert [r['image'] for r in self.start_obs]==[r['image'] for r in self.rows]
        start=torch.stack([z['visual'] for z in self.start_obs])
        self.measures=c.objective_factory(start,self)
        def metric(x,fine,rows,pairs):
            z,signals=self.measures(x)
            ms=torch.tensor(z['margins'],dtype=torch.float64)
            ix=torch.tensor([[m['index'] for m in p['members']] for p in pairs])
            z['detail_loss']=torch.nn.functional.softplus(-ms[ix].amin(1)/.02).mean().item()
            return z,signals
        full.metric_vectors=metric
        for row,z,(im,_) in zip(self.rows,self.start_obs,self.examples,strict=True):
            unit=cold if row['image']==first else hot
            with torch.jit.optimized_execution(row['image']!=first):
                xx=TRANS(im)[None].cuda()
                hh=z['hidden'][None].cuda()
                for grad in (False,True):
                    with torch.set_grad_enabled(grad):
                        rendered=unit(xx,hh.detach().requires_grad_(grad))[0].detach().cpu()
                    assert torch.equal(rendered,z['visual']),(row['image'],grad)


def main(seed):
    assert seed in 'bc'
    assert full.prior.read(TOP/'official.json')['pass_gate']
    path=TOP/'replication'/seed
    archive=SCHOOL/f'joint_extended40_{seed}_20261130/models/strict'
    sealed=full.prior.read(archive/'complete.json')
    assert full.sha(archive/'adapter/adapter_model.safetensors')==sealed['final']
    assert sealed['initial']=='31d99b00278ea09070c564a3a6f6799d2bc72259378ff692b3e946318455990a'
    path.mkdir(parents=True,exist_ok=True)
    for file in ('preregistered.json','实验口径.md'):
        target=path/file
        content=(TOP/file).read_bytes()
        assert not target.exists() or target.read_bytes()==content
        target.write_bytes(content)
    full.ROOT,full.OUT,full.MODEL,full.INITIAL=path,path/'evidence',archive,sealed['final']
    scale.ROOT,scale.MODEL,scale.INITIAL=path,archive,sealed['final']
    if not (path/'scale.json').exists():
        scale.main()
    (full.OUT/'start').mkdir(parents=True,exist_ok=True)
    runner=Replica()
    initial,signals=full.metric_vectors(torch.stack([z['visual'] for z in runner.start_obs]),runner.fine,runner.rows,runner.pairs)
    names=('rank','protect','repair')
    learned,norms=[],[]
    for name,signal in zip(names,signals,strict=True):
        file=full.OUT/'gradients'/(name+'.pt')
        gradient=torch.load(file,map_location='cpu',weights_only=True) if file.is_file() else runner.gradient(runner.start_obs,signal,name)
        norm=full.norm(gradient)
        assert norm>0
        norms.append(norm)
        for g in gradient.values():
            g.div_(-norm)
        learned.append(gradient)
    gram=np.array([[c.dot(a,b) for b in learned] for a in learned])
    joint=c.project(gram)
    result=dict(initial_sha256=sealed['final'],initial_metrics=initial,arms={},norms=norms,gram=gram.tolist(),
                replica=seed,protocol=full.sha(TOP/'复现口径.md'))
    for arm,amplitudes in [('rank',np.array([1.,0.,0.])),('joint',joint)]:
        if amplitudes is None:
            result['arms'][arm]=dict(accepted=False,multiplier=0.,adapter=str(archive/'adapter'),sha256=sealed['final'])
            continue
        update={key:sum(float(a)*g[key] for a,g in zip(amplitudes,learned,strict=True) if a) for key in learned[0]}
        assert abs(full.norm(update)-1.)<1e-10
        actual=runner.move(update,2.*runner.scale)
        _,stats,_=runner.generate(arm+'_fixed_double')
        directory=path/'models'/arm/'adapter'
        runner.model.save_pretrained(directory)
        result['arms'][arm]=dict(accepted=True,multiplier=2.,adapter=str(directory),sha256=full.sha(directory/full.WEIGHT),
                                 actual=actual,metrics=stats,direction=amplitudes.tolist())
    assert all(p.grad is None and p._version==version for p,version in runner.frozen)
    full.save(path/'training_decision.json',result)
    (path/'training.done').touch()


if __name__=='__main__':
    main(sys.argv[1])
