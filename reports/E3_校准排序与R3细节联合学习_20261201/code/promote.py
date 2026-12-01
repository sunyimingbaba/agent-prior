"""Restore the original two-displacement joint candidate from archived gradients."""
import hashlib
from pathlib import Path
import shutil

import torch
from safetensors.torch import load_file, save_file

import constrained as c


def main():
    full=c.full
    trial=c.ROOT/'evidence/joint_double'
    pointer=trial/'visuals.pt'
    recorded=full.prior.read(trial/'metrics.json')
    assert full.sha(pointer)==recorded['visuals_sha256']
    opt=full.prior.read(c.ROOT/'training_decision.json')
    start=opt['initial_metrics']
    assert all(recorded[k]>start[k] for k in ('mR','ab_correct','pair_wordings_correct'))
    assert opt['arms']['rank']['multiplier']==2.
    geom=full.prior.read(c.ROOT/'evidence/gradients/geometry.json')
    base=load_file(full.MODEL/'adapter'/full.WEIGHT)
    grads=[]
    for label,norm,coefficient in zip(geom['names'],geom['gradient_norms'],geom['joint_direction'],strict=True):
        if coefficient:
            x=torch.load(c.ROOT/'evidence/gradients'/(label+'.pt'),map_location='cpu',weights_only=True)
            assert full.norm(x)==norm
            for p in x.values():
                p.div_(-norm)
            grads.append((coefficient,x))
    def bare(key):
        return key.replace('.default.','.')
    sha=hashlib.sha256()
    output={}
    # Trial creation uses parameter enumeration order, which is preserved in the raw gradient archive.
    for key in grads[0][1]:
        w=base[bare(key)]
        delta=sum(coefficient*x[key] for coefficient,x in grads)
        value=w.double().add_(delta,alpha=2.*geom['l2']).float()
        output[bare(key)]=value
        sha.update(key.encode())
        sha.update(value.contiguous().view(torch.uint8).numpy().tobytes())
    replay=torch.load(pointer,map_location='cpu',weights_only=True)
    assert sha.hexdigest()==replay['weights_digest'] and len(output)==584
    rank=Path(opt['arms']['rank']['adapter'])
    folder=c.ROOT/'batches/a/models/joint_checked/adapter'
    folder.mkdir(parents=True,exist_ok=True)
    shutil.copy2(rank/'adapter_config.json',folder/'adapter_config.json')
    save_file(output,folder/full.WEIGHT,metadata={'format':'pt'})
    opt['arms']['joint']=dict(accepted=True,multiplier=2.,adapter=str(folder),sha256=full.sha(folder/full.WEIGHT),
                           stats=recorded,states_digest=sha.hexdigest(),protocol=full.sha(c.ROOT/'按实际指标验证口径.md'))
    full.save(c.ROOT/'training_decision_discrete.json',opt)


if __name__=='__main__':
    main()
