"""Demote corroborated cross-scene mismatches lexicographically while retaining all original ties."""
from collections import Counter,defaultdict
from pathlib import Path
import hashlib,json,sys
import numpy as np
import torch
from calibrate import HERE,ASSETS,read,load,sha,save,classify
from image_inputs import IMAGE,ROOT
from image_metrics import score_inputs,metric,cross

def context():
    lock=read(HERE/'校准锁定.json')
    assert sha(HERE/'事前口径.md')==lock['protocol'] and sha(HERE/'文本覆盖补充口径.md')==lock['amendment']
    assert sha(HERE/'文本场景线性头.npz')==lock['model'] and sha(HERE/'训练与校准名册.json')==lock['roster']
    model=dict(np.load(HERE/'文本场景线性头.npz'));assert model['supported'].tolist()==lock['supported']
    labels=load(ASSETS/'experiment_archive_2026-09/models_aux/ucm_scene_cls.pt')['classes']
    return model,lock,labels

def conflicts(pred,confidence,labels_image,image_conf,model,lock):
    t=lock['text']['cutoff'];v=lock['image']['cutoff']
    if t is None or v is None:return np.zeros((len(labels_image),len(pred)),bool)
    good=(image_conf>=v)&np.isin(labels_image,model['supported'])
    return good[:,None]&(confidence>=t)[None,:]&(labels_image[:,None]!=pred[None,:])

def ordered(s,invalid):
    if not invalid.any():return s
    # The integer bands preserve both directions' original within-band ranks and exact ties.
    values,codes=np.unique(s,return_inverse=True)
    rel=codes.reshape(s.shape)+len(values)*(~invalid)
    assert rel[invalid].max()<rel[~invalid].min() if (~invalid).any() else True
    return rel

def rank_metrics(rows,sim,hs):
    n=len(rows);pos=np.array([r['panel_positive_ids'] for r in rows]);sim5=sim[:,pos.ravel()]
    labels=np.array([(int(Path(r['image']).stem)-1)//100 for r in rows])
    six=np.zeros((n,6));within=np.full((n,2),np.nan);rr=np.full(n,np.nan);de=np.full(n,np.nan)
    for i,r in enumerate(rows):
        cols=np.arange(5*i,5*i+5);six[i,:3]=cross.hits(sim5[i],cols)
        six[i,3:]=np.mean([cross.hits(sim5[:,j],[i]) for j in cols],axis=0)
        keep=np.flatnonzero(labels==labels[i])
        if len(keep)>1:
            j=np.flatnonzero(keep==i)[0]
            small=sim5[np.ix_(keep,np.array([np.arange(5*k,5*k+5) for k in keep]).ravel())]
            eligible=np.arange(5*j,5*j+5)
            within[i,0]=cross.hits(small[j],eligible)[0];within[i,1]=np.mean([cross.hits(small[:,col],[j])[0] for col in eligible])
        unique=set(pos[i]);negative=[j for j in range(sim.shape[1]) if j not in unique];alt=unique-{pos[i,0]}
        if alt:
            scores=sim[i,negative];means=[]
            for j in alt:
                start=1+np.sum(scores>sim[i,j]);tie=np.sum(scores==sim[i,j])
                means.append(np.mean(1/np.arange(start,start+tie+1)))
            rr[i]=np.mean(means)
        cols=r['panel_de_ids'];de[i]=np.mean([hs[i,cols[k]]>hs[i,cols[k+1]] for k in (0,2)])
    keys=['I2T_R1','I2T_R5','I2T_R10','T2I_R1','T2I_R5','T2I_R10']
    return dict(**dict(zip(keys,six.T,strict=True)),I2T=six[:,:3].mean(1),T2I=six[:,3:].mean(1),mR=six.mean(1),mrr=rr,DE=de,
                R1_within=within.mean(1),R1_within_I2T=within[:,0],R1_within_T2I=within[:,1])

def main():
    model,lock,classes=context();official,fine,subix,banks,galleries=score_inputs()
    units={'official':[r['image'] for r in official],'first106':[r['pair'] for r in fine],'extra164':[r['pair'] for r in galleries['extra']]}
    proofs=read(IMAGE/'feedback_verified.json')['checks'];donor=read(ROOT/'scene_evidence/inputs/assignments.json')
    first=ROOT/'first_round/evaluation'; baseline=read(first/'results/单次检索.json')
    previous=read(ROOT/'semantic_fusion/结果.json')
    groups=defaultdict(dict);counts={};allobs={}
    for p,rows in galleries.items():
        b=banks[p];x=b['captions'];h=b['details'];fuseids={(r['rgb_sha256']) for r in rows};n=len(rows)
        pr,pc=classify(x,model);phr,phc=classify(h,model)
        assert set(donor[k] for k in fuseids)==fuseids
        for cond in ('none','real','shuffled'):
            keys=[r['rgb_sha256'] if cond!='shuffled' else donor[r['rgb_sha256']] for r in rows]
            firstcat=[proofs[k]['feedback'].split(', ')[0].rsplit(' (',1) for k in keys]
            il=np.array([classes.index(k) for k,_ in firstcat]);ic=np.array([float(v[:-1]) for _,v in firstcat])
            low=conflicts(pr,pc,il,ic,model,lock);detail=conflicts(phr,phc,il,ic,model,lock)
            if cond=='none':low[:]=False;detail[:]=False
            pos=np.array([r['panel_positive_ids'] for r in rows]); cols=np.arange(n)[:,None]
            valid=np.asarray(subix if p=='official' else range(n)); detailcols=np.array([r['panel_de_ids'] for r in rows])[valid]
            dmask=detail[valid[:,None],detailcols]
            counts[p+'_'+cond]=dict(images=n,candidate_comparisons=n*n*5,demoted_comparisons=int(low[:,pos.ravel()].sum()),
                positive_caption_slots=n*5,demoted_positive_caption_slots=int(low[cols,pos].sum()),
                detail_pairs=len(valid)*2,demoted_true_detail_sentences=int(dmask[:,::2].sum()),
                demoted_false_detail_sentences=int(dmask[:,1::2].sum()),differentially_demoted_pairs=int(np.count_nonzero(dmask[:,::2]!=dmask[:,1::2])))
            for tag in ('a_r2','b_r2','a_strict','b_strict'):
                seed,arm=tag.split('_');fp=first/'records'/tag/p/'features.pt';pp=read(fp.parent/'complete.json')
                assert sha(fp)==pp['features'];v=load(fp)['features'].double().numpy()
                sc=v@x.double().numpy().T;ds=v@h.double().numpy().T
                metrics=rank_metrics(rows,ordered(sc,low),ordered(ds,detail))
                for panel,ii in ([('official',np.arange(210)),('first106',subix)] if p=='official' else [('extra164',np.arange(164))]):
                    wanted=['DE','mrr'] if panel=='first106' else [k for k in metrics if k not in ('DE','mrr') or panel=='extra164']
                    for k in wanted:
                        val=metrics[k][ii];groups[panel,arm+'_'+cond,k][seed]=val;allobs[panel+'_'+tag+'_'+cond+'_'+k]=val
    levels={};deltas={}
    for panel,ids in units.items():
        levels_for_panel=sorted(set(a for pp,a,k in groups if pp==panel))
        diff=[(a+'_real',a+'_'+c) for a in ('strict','r2') for c in ('shuffled','none')]
        diff+=[('strict_'+c,'r2_'+c) for c in ('none','real','shuffled')]
        for a,b in [(a,None) for a in levels_for_panel]+diff:
            measured={}
            for pp,arm,k in groups:
                if pp!=panel or arm!=a:continue
                v=np.stack([groups[panel,a,k][s]-(groups[panel,b,k][s] if b else 0) for s in 'ab'])
                result=metric(v,ids,panel=='extra164');measured[k]=result
                if b is None and a.endswith('none'):
                    prev=previous['levels'][a][panel][k]
                    for fld in ('mean','seeds','interval'):np.testing.assert_allclose(result[fld],prev[fld],rtol=0,atol=1e-13)
            target=deltas if b else levels;target.setdefault(a+'-'+b if b else a,{})[panel]=measured
    main1=deltas['strict_real-strict_none'];main2=deltas['strict_real-strict_shuffled'];reward=deltas['strict_real-r2_real']
    checks={name+'_mR_210_lower':d['official']['mR']['interval'][0]>0 for name,d in [('real_vs_none',main1),('real_vs_shuffled',main2)]}
    checks.update({name+'_mR_164':d['extra164']['mR']['mean']>0 for name,d in [('real_vs_none',main1),('real_vs_shuffled',main2)]})
    preserved={'within_210':main1['official']['R1_within']['mean']>=0,'within_164':main1['extra164']['R1_within']['mean']>=0,
               'DE_106':main1['first106']['DE']['mean']>=0,'DE_164':main1['extra164']['DE']['mean']>=0}
    policy=[reward['first106']['DE']['interval'][0]>0,reward['official']['mR']['mean']>=0,reward['first106']['mrr']['mean']>=0]
    policy.extend(reward['extra164'][k]['mean']>=0 for k in ('DE','mR','mrr'))
    out=dict(calibration=sha(HERE/'校准锁定.json'),levels=levels,differences=deltas,trigger_counts=counts,system_checks=checks,
             retention_checks=preserved,system_gain=all(checks.values()),all_retained=all(preserved.values()),reward_pass=all(policy))
    np.savez_compressed(HERE/'固定样本指标.npz',**allobs)
    save(HERE/'结果.json',out)
if __name__=='__main__':
    torch.set_num_threads(2);main()
