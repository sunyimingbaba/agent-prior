"""Training-only geometry of retrieval cutoffs and opposed-detail margins in CUP output space."""
import argparse
from pathlib import Path
import sys
import json

import numpy as np
import torch
import torch.nn.functional as F

from fit_retrieval import OLD, ROOT, BANK_RECORD, read, sha, measure


def cutoff_loss(scores, gold):
    # A query has a top-k positive if its best positive beats its k-th negative.
    best=scores.masked_fill(~gold,-torch.inf).amax(1)
    negative=scores.masked_fill(gold,-torch.inf).topk(10,dim=1).values[:,[0,4,9]]
    assert torch.isfinite(negative).all() and torch.isfinite(best).all()
    return F.softplus((negative-best[:,None])/.02).mean()


def project_tangent(x,raw):
    return raw-(x*raw).sum(1,keepdim=True)*x


def direction(x,raw):
    tangent=project_tangent(x,raw)
    return F.normalize(-tangent,dim=1),tangent.norm(dim=1)


def main(bank_path):
    torch.set_num_threads(1)
    assert sha(bank_path)==read(BANK_RECORD)['bank_npz_sha256']
    previous=read(Path(__file__).parent/'fit_retrieval.json')
    gallery=OLD/'inputs/gallery.npz'
    assert previous['inputs']['gallery']==sha(gallery)
    roster=read(OLD/'inputs/roster.json')['rows']
    rows=torch.tensor([r['gallery_index'] for r in roster])
    vectors={}
    for path,key in read(ROOT/'inputs/manifest.json')['original_sources'].items():
        if path.endswith('vectors.pt'):
            source=ROOT.parent/path
            assert sha(source)==key
            vectors.update(torch.load(source,map_location='cpu',weights_only=True))
    ab=torch.stack([vectors[r['image']][:4].double()[::2]-vectors[r['image']][:4].double()[1::2] for r in roster])
    with np.load(bank_path) as bank,np.load(gallery) as g:
        initial=torch.from_numpy(g['sim'])
        captions=torch.from_numpy(bank['features'][g['visible_ids']]).double()
        gold=torch.from_numpy(g['gold'])
    assert previous['inputs']['visible_text_bank']==sha(bank_path)
    def scores(x):
        return initial.index_copy(0,rows,x@captions.T)
    def losses(x):
        matrix=scores(x)
        ret=(cutoff_loss(matrix,gold)+cutoff_loss(matrix.T,gold.T))/2
        detail=F.softplus(-(ab*x[:,None]).sum(-1)/.02).mean()
        return ret,detail
    def details(x):
        ret,detail=losses(x)
        hard=(ab*x[:,None]).sum(-1)
        return dict(visible_gallery_mR=measure(scores(x).detach().numpy(),gold.numpy())['mR'],
                    training_AB_correct=int((hard>0).sum()),cutoff_loss=float(ret.detach()),detail_loss=float(detail.detach()))
    out={'batches':{},'basis':'40 synthetic unit image vectors only, step angle fixed to the observed angle between matched new-R3 and fixed-loss trained endpoints. Recomputed rankings in 216 x 260 training gallery; frozen backgrounds. No holdout or official information used.'}
    for b in 'abc':
        features=[]
        for arm in ('new_baseline','margin'):
            file=ROOT/'batch'/b/'fit/outputs'/arm/'features.pt'
            assert sha(file)==previous['batches'][b][arm]['sha256']
            f=torch.load(file,map_location='cpu',weights_only=True)
            assert f['images']==[r['image'] for r in roster]
            features.append(f['features'].double())
        original,observed=features
        original=F.normalize(original).requires_grad_()
        observed=F.normalize(observed)
        angle=torch.acos((original.detach()*observed).sum(1).clamp(-1,1))
        ret,detail=losses(original)
        dr,nr=direction(original,torch.autograd.grad(ret,original)[0])
        dd,nd=direction(original,torch.autograd.grad(detail,original)[0])
        both=F.normalize(dr+dd,dim=1)
        assert torch.all(nd>0) and torch.all(both.norm(dim=1)>.999999)
        with torch.no_grad():
            views={'baseline':details(original),'observed_trained':details(observed)}
            for name,vec in [('detail_direction',dd),('retrieval_cutoffs_direction',dr),('joint_direction',both)]:
                # If the retrieval surrogate is locally flat for a row, leave it stationary.
                stepped=torch.where((vec.norm(dim=1)>0)[:,None], original*angle.cos()[:,None]+vec*angle.sin()[:,None], original)
                assert torch.allclose(stepped.norm(dim=1),torch.ones(len(stepped),dtype=stepped.dtype),atol=1e-9)
                views[name]=details(stepped)
            for arm,key in [('new_baseline','baseline'),('margin','observed_trained')]:
                # Tiny norm corrections must preserve the measured recall for these inputs.
                assert abs(previous['batches'][b][arm]['training_gallery']['mR']-views[key]['visible_gallery_mR'])<1e-10
            c=(dr*dd).sum(1)
            out['batches'][b]=dict(views=views,nonzero_retrieval_gradient=int((nr>0).sum()),
                negative_cosine=int((c<0).sum()),mean_cosine=float(c[nr>0].mean()),angles_degrees=angle.rad2deg().tolist())
    out['means']={name:{k:float(np.mean([batch['views'][name][k] for batch in out['batches'].values()]))
                         for k in obs} for name,obs in views.items()}
    Path(__file__).with_suffix('.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
    print(out['means'])
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('bank',type=Path)
    main(p.parse_args().bank)
