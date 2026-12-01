"""Same full-batch correction, with each visible training-caption occurrence retaining its owner."""
from pathlib import Path
import hashlib
import json
import sys

import numpy as np
import torch
from torch.nn import functional as F

ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT.parent
sys.path.insert(0,str(BASE/'training'))
import full

full.ROOT=ROOT
full.OUT=ROOT/'evidence'
REFERENCE=BASE/'training/full.py'


def save(p,data):
    full.save(p,data)


def metric_vectors(visual,fine,rows,pairs):
    x=visual.detach().cpu().double().requires_grad_()
    gallery=fine.directions
    ix=torch.tensor([r['gallery_index'] for r in rows])
    unique=gallery.frozen.index_copy(0,ix,x@gallery.texts.T)
    occurrence=full.prior.read(ROOT/'inputs/visible_occurrences.json')
    assert occurrence['gallery']==full.sha(full.SOURCE/'inputs/gallery.npz')
    owner=torch.tensor(occurrence['owners'])
    columns=torch.tensor(occurrence['columns'])
    assert len(owner)==len(columns)==656
    scores=unique[:,columns]
    gold=torch.arange(len(unique))[:,None]==owner[None,:]
    i2t=full.cutoff_loss(scores,gold);t2i=full.cutoff_loss(scores.T,gold.T)
    rank=(i2t+t2i)/2
    targets=torch.stack([fine.targets[r['panel']][r['image']][:4] for r in rows]).double().view(40,2,2,-1)
    members=torch.tensor([[m['index'] for m in p['members']] for p in pairs])
    assert torch.equal(targets[members[:,0]],targets[members[:,1]].flip(2))
    margins=((targets[:,:,0]-targets[:,:,1])*x[:,None]).sum(-1)
    paired=margins[members];detail=F.softplus(-paired.amin(dim=1)/.02).mean()
    gr=torch.autograd.grad(rank,x)[0];gd=torch.autograd.grad(detail,x)[0]
    both=(paired.detach()>0).all(1)
    recall={k:float(v.mean()) for k,v in full.prior.evaluate(scores.detach().numpy(),gold.numpy()).items()}
    stats=dict(rank_loss=rank.item(),rank_i2t=i2t.item(),rank_t2i=t2i.item(),detail_loss=detail.item(),
               mR=float(np.mean(list(recall.values()))),recall=recall,ab_correct=int((margins>0).sum()),
               pair_wordings_correct=int(both.sum()),ab_by_wording=(margins>0).sum(0).tolist(),
               paired_by_wording=both.sum(0).tolist(),margins=margins.detach().tolist())
    return stats,(gr,gd)


if __name__=='__main__':
    assert full.sha(REFERENCE)==full.prior.read(ROOT/'preregistered.json')['base_implementation']
    assert full.sha(ROOT/'inputs/visible_occurrences.json')==full.prior.read(ROOT/'preregistered.json')['visible_occurrences']
    full.metric_vectors=metric_vectors
    full.main()
