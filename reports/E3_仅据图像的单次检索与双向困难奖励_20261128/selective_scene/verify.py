"""Cross-check the official gains using direct two-key pair ranking and independent binomial tie probabilities."""
from math import comb
from pathlib import Path
import numpy as np
import torch
from score import context,score_inputs,ROOT,HERE,IMAGE,read,load,save,metric
from calibrate import classify,sha

def hits(scores,demoted,positive):
    positive=np.asarray(positive)
    mark=demoted[positive].min();aps=positive[demoted[positive]==mark]
    best=scores[aps].max()
    better=int(sum(demoted<mark)+sum((demoted==mark)&(scores>best)))
    tied=int(sum((demoted==mark)&(scores==best)));nt=int(sum(scores[aps]==best))
    points=[]
    for k in [1,5,10]:
        rem=k-better
        if rem<=0:points.append(0.)
        elif rem>tied-nt:points.append(1.)
        else:points.append(1-comb(tied-nt,rem)/comb(tied,rem))
    return sum(points)/3

def main():
    model,lock,classes=context();official,fine,ix,banks,gal=score_inputs()
    receipts=read(IMAGE/'feedback_verified.json')['checks']; donors=read(ROOT/'scene_evidence/inputs/assignments.json')
    original=np.load(HERE/'固定样本指标.npz');report=read(HERE/'结果.json');diffs={}
    for p,rows in gal.items():
        groups=[r['image'] if p=='official' else r['pair'] for r in rows]
        cols=np.asarray([r['panel_positive_ids'] for r in rows]).ravel();features=banks[p]['captions']
        textid,confidence=classify(features,model);variants={}
        for s in 'ab':
            f=ROOT/'first_round/evaluation/records'/(s+'_strict')/p/'features.pt'
            v=load(f)['features'];raw=(v.double()@features.double().T).numpy()[:,cols]
            for cond in ('none','real','shuffled'):
                mask=np.zeros_like(raw,dtype=bool)
                for i,r in enumerate(rows):
                    pixel=r['rgb_sha256'] if cond!='shuffled' else donors[r['rgb_sha256']]
                    z=receipts[pixel]['feedback'].split(', ')[0].split(' (')
                    label=classes.index(z[0]);value=float(z[1][:-1])
                    if cond!='none' and label in lock['supported'] and value>=lock['image']['cutoff']:
                        mask[i]=(textid[cols]!=label)&(confidence[cols]>=lock['text']['cutoff'])
                vals=[]
                for i in range(len(rows)):
                    true=list(range(5*i,5*i+5))
                    it=hits(raw[i],mask[i],true)
                    ti=np.mean([hits(raw[:,j],mask[:,j],[i]) for j in true])
                    vals.append((it+ti)/2)
                vals=np.asarray(vals);panel='official' if p=='official' else 'extra164'
                np.testing.assert_allclose(vals,original[panel+'_'+s+'_strict_'+cond+'_mR'],atol=1e-13,rtol=0)
                variants[cond,s]=vals
        for b in ('none','shuffled'):
            x=np.stack([variants['real',s]-variants[b,s] for s in 'ab'])
            summary=metric(x,groups,p=='extra');panel='official' if p=='official' else 'extra164'
            result=report['differences']['strict_real-strict_'+b][panel]['mR']
            for k in ('mean','seeds','interval'):np.testing.assert_allclose(summary[k],result[k],atol=1e-13,rtol=0)
            diffs[p+'_real_minus_'+b]=summary
    save(HERE/'配对mR独立重排复核.json',dict(checked_groups=2*2*3,source=sha(HERE/'结果.json'),differences=diffs))
if __name__=='__main__':
    torch.set_num_threads(2);main()
