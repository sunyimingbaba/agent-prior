"""Export exactly the matched out-of-fold teachers used for pure rank and detail distillation."""
from pathlib import Path

import numpy as np
import torch

import cached_residual as cache


def main():
    cfg=cache.n.read(cache.ROOT/'训练图对缓存折外.json')
    assert cfg['pass_gate'] and cfg['entry']==cache.n.sha(cache.ROOT/'code/cached_residual.py')
    data=cache.bundle()
    assert cfg['proof']==data['proof']
    v=data['visual']
    index=np.arange(len(data['members']))
    r=np.empty_like(v)
    f=np.empty_like(v)
    mapping={}
    for case in range(5):
        keep=index[index%5!=case]
        omit=data['members'][index[case::5]].ravel()
        assert not np.isin(omit,data['members'][keep]).any()
        r[omit],f[omit]=cache.prediction(v[omit],data,keep)
        for i in omit:
            mapping[data['rows'][i]['image']]=case
    assert len(mapping)==216 and len(set(mapping.values()))==5
    rank=cache.adjust(v,r,f,cfg['alpha'],0.)
    joint=cache.adjust(v,r,f,cfg['alpha'],cfg['beta'])
    assert float(np.max(np.abs(rank-joint)))>0
    dest=cache.ROOT/'teacher'
    dest.mkdir(parents=True,exist_ok=True)
    torch.save(dict(index=[r['image'] for r in data['rows']],rank=torch.from_numpy(rank),joint=torch.from_numpy(joint),
                    base=cfg['proof'],fold=mapping),dest/'targets.pt')
    cache.save('教师锁.json',dict(proof=cache.n.sha(dest/'targets.pt'),source=cfg['proof'],
             protocol=cache.n.sha(cache.ROOT/'先验蒸馏口径.md'),generator=cache.n.sha(Path(__file__)),
             source_model=cache.n.sha(cache.ROOT/'训练图对缓存折外.json')))


if __name__=='__main__':
    torch.set_num_threads(2)
    main()
