"""For each actual final image, compare matched embedding changes with training targets."""
from pathlib import Path
import argparse
import hashlib
import json
import sys

import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[1]
PRIOR=ROOT.parent/'E3_40图单次先验细节损失'
OLD=ROOT.parent/'E3_原24图扩至40图同起点_20261130'
BANK=ROOT.parent/'E3_先验选答的双向召回对照_20261130/training_signal/replay.json'
sys.path.insert(0,str(PRIOR/'training'))
from evaluate import evaluate

TEMP=.02
KS=np.array([1,5,10])


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def read(p):
    return json.loads(p.read_bytes())


def unit(v):
    norm=np.linalg.norm(v)
    return v/norm if norm else np.zeros_like(v)


def sigmoid(x):
    return np.exp(-np.logaddexp(0., -x))


def row_loss(scores,gold):
    pos=np.where(gold,scores,-np.inf).max(1)
    neg=np.sort(np.where(gold,-np.inf,scores),axis=1)[:,-KS]
    z=(neg-pos[:,None])/TEMP
    return np.logaddexp(0.,z).mean(),pos,neg,sigmoid(z)/(3*TEMP)


def measure(features,gold):
    return float(np.mean([a.mean() for a in evaluate(features,gold).values()]))


def direction_data(img,i,base,gold,captions,detail,check=False):
    # Only the current row varies. All other rows are those of the original 216-image bank.
    matrix=base.copy()
    s=captions@img
    matrix[i]=s
    match=gold[i]
    _,bi,ni,gi=row_loss(s[None],match[None])
    positive=match&(s==bi[0])
    grad_i=-gi[0].sum()*positive/positive.sum()
    for cutoff,factor in zip(ni[0],gi[0],strict=True):
        tied=(~match)&(s==cutoff)
        grad_i+=factor*tied/tied.sum()
    _,bt,nt,gt=row_loss(matrix.T,gold.T)
    positive=match&(s==bt)
    grad_t=-gt.sum(1)*positive/np.count_nonzero(gold&(matrix==bt[None]),axis=0)
    for k in range(len(KS)):
        tied=(~match)&(s==nt[:,k])
        count=np.count_nonzero((~gold)&(matrix==nt[:,k][None]),axis=0)
        grad_t+=gt[:,k]*tied/count
    grad=(grad_i/len(matrix)+grad_t/matrix.shape[1])@captions/2
    margins=detail@img
    grad_d=-np.mean(sigmoid(-margins/TEMP)[:,None]*detail,axis=0)/TEMP
    r=-unit(grad-img*(img@grad));d=-unit(grad_d-img*(img@grad_d))
    if check:
        # Use a small step to avoid changing which negative occupies a cutoff.
        e=1e-8
        def value(v):
            m=base.copy()
            m[i]=v@captions.T
            return (row_loss(m,gold)[0]+row_loss(m.T,gold.T)[0])/2
        observed=(value(img+e*r)-value(img-e*r))/(2*e)
        np.testing.assert_allclose(observed,r@grad,atol=2e-7,rtol=2e-3)
    return r,d,unit(r+d)


def load_inputs(bank):
    manifest=read(OLD/'inputs/manifest.json')
    assert sha(bank)==read(BANK)['bank_npz_sha256']
    files={k:OLD/'inputs'/k for k in ('gallery.npz','roster.json')}
    assert all(sha(f)==manifest['files'][k] for k,f in files.items())
    roster=read(files['roster.json'])['rows']
    with np.load(files['gallery.npz']) as g,np.load(bank) as b:
        captions=b['features'][g['visible_ids']].astype(float)
        base=g['sim'];gold=g['gold']; rows=[r['gallery_index'] for r in roster]
        np.testing.assert_allclose(g['strict_visual'].astype(float)@captions.T,base,atol=1e-12,rtol=0)
        assert g['images'][rows].tolist()==[r['image'] for r in roster]
    vectors={}
    for key,hash_ in manifest['original_sources'].items():
        if key.endswith('vectors.pt'):
            file=ROOT.parent/key
            assert sha(file)==hash_
            vectors.update(torch.load(file,map_location='cpu',weights_only=True))
    hard=np.stack([vectors[r['image']][:4].double().numpy().reshape(2,2,-1) for r in roster])
    return roster,rows,base,gold,captions,hard[:,:,0]-hard[:,:,1]


def features(b,arm,names):
    folder=(PRIOR if arm=='new_baseline' else ROOT)/'batch'/b/'fit/outputs'/arm
    file=folder/'features.pt'
    assert sha(file)==read(folder/'complete.json')['features']
    raw=torch.load(file,map_location='cpu',weights_only=True)
    assert raw['images']==names and raw['adapter']==read(folder/'complete.json')['adapter']
    x=raw['features'].double().numpy()
    np.testing.assert_allclose(np.linalg.norm(x,axis=1),1,atol=2e-7)
    return x,sha(file)


def pair_motion(before,after,hard,roster):
    """Separate common wording preference from image-specific separation on opposite train pairs."""
    bypair={}
    for i,row in enumerate(roster):
        bypair.setdefault(row['pair'],[]).append(i)
    assert len(bypair)==20
    shared=[];separation=[];both=[]
    current=(hard*(after-before)[:,None]).sum(-1)
    for indices in bypair.values():
        left,right=sorted(indices,key=lambda i:roster[i]['side'])
        np.testing.assert_array_equal(hard[left],-hard[right])
        shared.extend((current[left]-current[right])/2)
        separation.extend((current[left]+current[right])/2)
        both.extend((current[left]>0)&(current[right]>0))
    motion=after-before
    return dict(worded_pairs=len(shared),both_true_margins_increased=int(np.sum(both)),
                mean_abs_shared_wording_shift=float(np.abs(shared).mean()),
                mean_abs_image_separation_shift=float(np.abs(separation).mean()),
                signed_mean_separation_shift=float(np.mean(separation)),
                fraction_shared_over_all_squared_motion=float(np.sum(motion.mean(0)**2)/np.mean(np.sum(motion**2,axis=1))))


def main(bank,validate_only=False):
    roster,rows,base,gold,captions,hard=load_inputs(bank)
    names=[r['image'] for r in roster]
    result={'inputs':{'text_bank':sha(bank)},'batches':{}}
    for b in 'abc':
        arms={};metrics={}
        for arm in (['new_baseline'] if validate_only else ['new_baseline','rank','joint']):
            x,source=features(b,arm,names)
            arms[arm]=x
            mixed=base.copy();mixed[rows]=x@captions.T
            margins=(hard*x[:,None]).sum(-1)
            metrics[arm]=dict(features=source,mixed_216_gallery_mR=measure(mixed,gold),training_AB_correct=int((margins>0).sum()))
        comparisons={}
        for previous,target in ([('new_baseline','new_baseline')] if validate_only else [('new_baseline','rank'),('rank','joint'),('new_baseline','joint')]):
            per_image=[]
            for j,i in enumerate(rows):
                p=unit(arms[previous][j]);q=unit(arms[target][j])
                r,d,both=direction_data(p,i,base,gold,captions,hard[j],check=validate_only or j<2)
                if validate_only:continue
                movement=q-p*(q@p)
                axis=unit(movement)
                per_image.append(dict(image=names[j],rgb=roster[j]['rgb_sha256'],arc_degrees=float(np.rad2deg(np.arccos(np.clip(q@p,-1,1)))),
                                     toward_rank=float(axis@r),toward_detail=float(axis@d),toward_joint=float(axis@both),rank_detail_cos=float(r@d)))
            if validate_only:continue
            stats={k:float(np.mean([x[k] for x in per_image])) for k in ('toward_rank','toward_detail','toward_joint','arc_degrees','rank_detail_cos')}
            stats['toward_both_images']=sum(x['toward_rank']>0 and x['toward_detail']>0 for x in per_image)
            comparisons[target+'-'+previous]=dict(summary=stats,paired_motion=pair_motion(arms[previous],arms[target],hard,roster),per_image=per_image)
        result['batches'][b]=dict(metrics=metrics,comparisons=comparisons)
    if validate_only:print('120 independent rank-direction finite differences verified.');return
    Path(__file__).with_suffix('.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('bank',type=Path);p.add_argument('--verify-baselines',action='store_true')
    args=p.parse_args();main(args.bank,args.verify_baselines)
