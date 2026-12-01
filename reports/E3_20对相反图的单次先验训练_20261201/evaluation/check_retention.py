"""For a given pair compare the actual priors just before its update and at the final checkpoint."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[1]
OLD=ROOT.parent/'E3_原24图扩至40图同起点_20261130'
REF=ROOT.parent/'E3_先验选答的双向召回对照_20261130/training_signal/replay.json'


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rank_loss(scores,gold):
    pos=np.where(gold,scores,-np.inf).max(1)
    neg=np.sort(np.where(gold,-np.inf,scores),axis=1)[:,[-1,-5,-10]]
    return np.logaddexp(0,(neg-pos[:,None])/.02).mean()


def main(bank,seed):
    assert sha(bank)==read(REF)['bank_npz_sha256']
    gallery=OLD/'inputs/gallery.npz'
    assert sha(gallery)==read(ROOT/'inputs/manifest.json')['files']['gallery.npz']
    with np.load(bank) as bank_data,np.load(gallery) as d:
        text=bank_data['features'][d['visible_ids']].astype(float)
        frozen=d['sim'];gold=d['gold']
        ids={name:i for i,name in enumerate(d['images'])}
        np.testing.assert_allclose(d['strict_visual'].astype(float)@text.T,frozen,atol=1e-12,rtol=0)
    result={}
    for arm in ('rank','pair'):
        train=ROOT/'batches'/seed/'models'/arm
        fit=ROOT/'batch'/seed/'fit/outputs'/arm
        cp=read(train/'complete.json')
        assert sha(train/'steps.json')==cp['scores'] and cp['steps']==20
        assert sha(fit/'features.pt')==read(fit/'complete.json')['features']
        f=torch.load(fit/'features.pt',map_location='cpu',weights_only=True)
        assert f['adapter']==cp['final']
        vectors=f['features'].double().numpy()
        norms=np.linalg.norm(vectors,axis=1,keepdims=True)
        assert np.allclose(norms,1,atol=1e-6)
        feats=dict(zip(f['images'],vectors/norms,strict=True))
        margins={r['image']:np.array(r['margins'])/norms[i,0] for i,r in enumerate(read(fit/'ab_fit.json')['per_image']) if r['image']==f['images'][i]}
        assert len(margins)==len(feats)==40
        pairs=[]
        steps=read(train/'steps.json')
        for s in steps:
            names=[r['image'] for r in s['members']]
            before=s['geometry']
            after=np.array([margins[k] for k in names])
            z=after.mean(0);b=(after[0]-after[1])/2
            matrix=frozen.copy()
            matrix[[ids[k] for k in names]]=np.array([feats[k] for k in names])@text.T
            rank=(rank_loss(matrix,gold)+rank_loss(matrix.T,gold.T))/2
            detail=np.logaddexp(0,(abs(b)-z)/.02).mean()
            pre=np.asarray(before['margins'])
            np.testing.assert_allclose(np.logaddexp(0,-pre.min(0)/.02).mean(),before['pair_loss'],atol=1e-12)
            pairs.append(dict(step=s['step'],pair=s['pair'],retrieval_loss_change=float(rank-before['rank_loss']),
                harder_side_loss_change=float(detail-before['pair_loss']),both_correct_before=int((pre>0).all(0).sum()),
                both_correct_final=int((after>0).all(0).sum()),two_margins_increased=int((after>pre).all(0).sum())))
        result[arm]=dict(pairs=pairs,both_losses_decreased=sum(r['retrieval_loss_change']<0 and r['harder_side_loss_change']<0 for r in pairs),
            both_correct_on_visit=sum(r['both_correct_before'] for r in pairs),both_correct_final=sum(r['both_correct_final'] for r in pairs),
            mean_retrieval_loss_change=float(np.mean([r['retrieval_loss_change'] for r in pairs])),
            mean_harder_side_loss_change=float(np.mean([r['harder_side_loss_change'] for r in pairs])))
        rf=np.array([s['rf_norm'] for s in steps])
        aux=np.array([s['aux_norm']*s['coefficient'] for s in steps])
        combined=np.array([s['norm'] for s in steps])
        valid=rf>0
        # Dot of combined and auxiliary gradients, recovered before clipping and AdamW.
        alignment=(combined**2-rf**2+aux**2)/2
        result[arm]['gradient_facts']=dict(nonzero_rfpo=int(valid.sum()),
            median_aux_to_rfpo=float(np.median(aux[valid]/rf[valid])),
            combined_opposes_aux=int(np.sum(alignment<0)))
    out=Path(__file__).parent/('retention_'+seed+'.json')
    out.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('bank',type=Path);p.add_argument('seed',choices='abc')
    args=p.parse_args();main(args.bank,args.seed)
