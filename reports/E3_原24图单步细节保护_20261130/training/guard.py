"""Branch an RFPO update without carrying the rejected weights, moments, RNG or gallery."""
from collections import namedtuple
from pathlib import Path
import hashlib
import inspect
import random
import sys
import numpy as np
import torch
from bind import ARCHIVE, BASE, PANELS, read, sha
from common import PromptCheck, QUERY, pixels, tensor_sha
from train import G, sequence_logp

GATES = (5, 14, 21)
Update = namedtuple("Update", "total advantage norm errors")


def clone_cpu(obj):
    if isinstance(obj, torch.Tensor):
        return obj.detach().cpu().clone()
    if isinstance(obj, dict):
        return {k:clone_cpu(v) for k,v in obj.items()}
    if isinstance(obj, list):
        return [clone_cpu(v) for v in obj]
    if isinstance(obj, tuple):
        return tuple(clone_cpu(v) for v in obj)
    return obj


def rng_state():
    n=np.random.get_state()
    return dict(python=random.getstate(), numpy=[n[0],n[1].tolist(),n[2],n[3],n[4]],
                cpu=torch.get_rng_state(), cuda=torch.cuda.get_rng_state_all())


def set_rng(rng):
    random.setstate(rng["python"])
    name,keys,pos,normal,value=rng["numpy"]
    np.random.set_state((name,np.array(keys,dtype=np.uint32),pos,normal,value))
    torch.set_rng_state(rng["cpu"])
    torch.cuda.set_rng_state_all(rng["cuda"])


def snapshot(named,optim):
    return dict(weights=clone_cpu(named),opt=clone_cpu(optim.state_dict()),rng=rng_state())


def restore(state,named,optim):
    for n,p in named.items():
        p.data.copy_(state["weights"][n])
    optim.load_state_dict(clone_cpu(state["opt"]))
    optim.zero_grad(set_to_none=True)
    set_rng(state["rng"])


def digest_nested(value):
    h=hashlib.sha256()
    def feed(x):
        if isinstance(x,torch.Tensor):
            h.update(repr((str(x.dtype),list(x.shape))).encode())
            h.update(x.detach().cpu().reshape(-1).contiguous().view(torch.uint8).numpy().tobytes())
        elif isinstance(x,dict):
            for k,v in x.items():
                feed(k)
                feed(v)
        elif isinstance(x,(tuple,list)):
            for v in x:
                feed(v)
        else:
            h.update(repr(x).encode()+b'\0')
    feed(value)
    return h.hexdigest()


def update(model,params,optim,history,context,fmt,reward):
    total=fmt+reward
    adv=(total-total.mean())/(total.std(ddof=1)+1e-8)
    optim.zero_grad(set_to_none=True)
    errors=[]
    for i,trajectory in enumerate(history):
        if abs(adv[i])>1e-10:
            for ci,trace in trajectory:
                lp,err=sequence_logp(model,context[ci],trace)
                (-lp*float(adv[i])/G).backward()
                errors.extend(err)
    norm=float(torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True))
    if norm>0:
        optim.step()
    return Update(total, adv, norm, errors)


class DetailCheck:
    def __init__(self, roster, imgs, cfg):
        # These are the same fixed greedy rollout and frozen CUP used by the real decoder.
        sys.path.insert(0,str(BASE/'dual_input_rfpo_20261126/code'))
        from model_run import greedy,reader,TRANS
        lock=read(BASE/'image_only_pair_reward_20261128/image_only/inputs/server_lock.json')
        for fn in (greedy,reader):
            assert sha(Path(inspect.getfile(fn)))==lock['functions'][fn.__name__]
        self.greedy=greedy
        self.native=reader()
        self.transform=TRANS
        self.images=imgs
        self.template=cfg["template"]
        self.cases=[]
        vectors={tag:torch.load(p/'inputs/vectors.pt',map_location='cpu',weights_only=True) for tag,p in PANELS.items()}
        for r in roster:
            tag=str(r['panel'])
            old=torch.load(ARCHIVE/'records'/tag/(r['image']+'.pt'),weights_only=True,map_location='cpu')
            self.cases.append((r,vectors[tag][r['image']][:4].double(),old['context_ids'][0],old['pixel_values']))
        assert len(self.cases)==24

    @torch.inference_mode()
    def run(self,model,proc):
        rows=[]
        for r,hard,first_ids,pixel_hash in self.cases:
            image=pixels(self.images,{k:r[k] for k in ('image','row','rgb_sha256','split')})
            checked=PromptCheck(proc)
            generate=model.generate
            first=[]
            def observe(**kwargs):
                if not first:
                    t=kwargs['input_ids'].detach().cpu()
                    assert torch.equal(t,first_ids) and torch.equal(t,checked.first_ids)
                    assert tensor_sha(kwargs['pixel_values'])==pixel_hash
                    first.append(tensor_sha(t))
                return generate(**kwargs)
            model.generate=observe
            try:
                prior,actions,calls,_=self.greedy(model,checked,image,QUERY,r['feedback'])
            finally:
                model.generate=generate
            assert first and hashlib.sha256(checked.template.encode()).hexdigest()==self.template
            assert all(v==r['feedback'] for v in calls)
            v=self.native(self.transform(image)[None].cuda(),prior.float()[None].cuda())[0].cpu()
            sim=hard@v.double()
            ab=sim[::2]-sim[1::2]
            assert v.shape==(768,) and prior.shape==(3584,) and torch.isfinite(ab).all()
            rows.append(dict(image=r['image'],rgb=r['rgb_sha256'],panel=str(r['panel']),
                 tokens=first[0],pixel_values=pixel_hash,query=QUERY,actions=actions,calls=calls,
                 prior=prior,v=v,ab=ab.tolist(),correct=(ab>0).tolist()))
        return rows
