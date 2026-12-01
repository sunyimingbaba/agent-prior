"""Pair-held-out action checks restricted to the forty training images and observed path endpoints."""
from pathlib import Path
import json
import numpy as np
import torch
import natural_routes as n


def diagnostics(sim,ab,gold,base,t,attempt):
    use=np.array([tt if can and tt>=0 else ss for ss,tt,can in zip(base,t,attempt)],int)
    ids=np.arange(len(base))
    reg=n.evaluate(sim[ids,base],gold);new=n.evaluate(sim[ids,use],gold)
    before=ab[ids,base]>0;after=ab[ids,use]>0
    return dict(applied=int((use!=base).sum()),unobserved=int(np.sum(np.array(attempt)&(t<0))),
                recalls={k:dict(before=reg[k].mean(),after=new[k].mean(),delta_pp=100*(new[k].mean()-reg[k].mean())) for k in reg},
                details=dict(before=int(before.sum()),after=int(after.sum()),gains=int((after&~before).sum()),losses=int((before&~after).sum())))


def main():
    roster=n.read(n.GAL/'roster.json')['rows'];names=[row['image'] for row in roster]
    assert len(set(names))==40
    text=torch.load(n.BASE/'relation_candidates_20261120/native/features.pt',map_location='cpu',weights_only=True)['features'].double().numpy()
    with np.load(n.GAL/'gallery.npz') as data:
        ii=[data['images'].tolist().index(i) for i in names]
        gold=data['gold'][ii];text=text[data['visible_ids']]
    banks={}
    for panel,folder in [('98','joint_answer_pairs_20261127/fresh98'),('118','hard_reward_calibration_20261127/followup_pool')]:
        rawindex=n.read(n.SOURCE/'records'/panel/'complete.json')
        feat=n.BASE/'candidate_joint_mr_20261130/features/data'/(panel+'.npz')
        hard=torch.load(n.BASE/folder/'inputs/vectors.pt',map_location='cpu',weights_only=True)
        with np.load(feat) as d:
            for name in [r['image'] for r in roster if r['panel']==panel]:
                file=n.SOURCE/'records'/panel/(name+'.pt')
                assert n.sha(file)==rawindex['files'][name]
                rec=torch.load(file,weights_only=True,map_location='cpu')
                v=d['visual'][d['images'].tolist().index(name)].astype(float)
                diff=hard[name][:4].double().numpy()
                ab=v @ (diff[::2]-diff[1::2]).T
                sig=[n.sig(p) for p in rec['actions']]
                e=sig.index(n.EOS);t=sig.index(n.TOOL) if n.TOOL in sig else -1
                h=rec['terminal_hidden'][e].double().numpy()
                banks[name]=(v,ab,e,t,h)
    v=np.stack([banks[k][0] for k in names]);ab=np.stack([banks[k][1] for k in names])
    e=np.array([banks[k][2] for k in names]);t=np.array([banks[k][3] for k in names]);hidden=np.stack([banks[k][4] for k in names])
    sim=v@text.T;ids=np.arange(40)
    def sub(idx):
        which=gold[idx].any(0)
        return sim[idx][:,:,which],ab[idx],gold[idx][:,which],e[idx],[[i] if i>=0 else [] for i in t[idx]]
    single=np.zeros(40,dtype=bool);centroid=single.copy()
    for pair in dict.fromkeys(r['pair'] for r in roster):
        inn=np.array([i for i in ids if roster[i]['pair']!=pair]);out=np.array([i for i in ids if roster[i]['pair']==pair])
        dataset=sub(inn);_,label=n.choose(*dataset,inn,False)
        avail=t[inn]>=0;inn=inn[avail];y=np.array(label)[avail]
        vis=v[inn,e[inn]];vis=vis/np.linalg.norm(vis,axis=1,keepdims=True)
        x=hidden[inn];mid=x.mean(axis=0);x=x-mid;x=x/np.linalg.norm(x,axis=1,keepdims=True)
        # A policy's first hidden state selects the action. Compare the two class centroids, with equal class weights.
        proto0=x[~y].mean(0);proto1=x[y].mean(0)
        proto0/=np.linalg.norm(proto0);proto1/=np.linalg.norm(proto1)
        for j in out:
            single[j]=y[np.argmax(vis@v[j,e[j]])]
            centroid[j]=(hidden[j]-mid)@(proto1-proto0)>0
    result={'source':'R0 A; frozen first-token scenarios, original 40, pair leave-one-out; no other labels','variants':{}}
    for group,idx in [('all40',ids),('both_observed',ids[t>=0])]:
        s,a,g,b,tt=sub(idx)
        rec={}
        for k,act in [('all',np.ones(40,bool)),('nearest_cup',single),('policy_centroids',centroid)]:
            rec[k]=diagnostics(s,a,g,b,t[idx],act[idx])
        result['variants'][group]=rec
    result['images']=[dict(image=k,pair=roster[i]['pair'],observed_tool_slot=int(t[i]),nearest=bool(single[i]),centroid=bool(centroid[i])) for i,k in enumerate(names)]
    f=Path(__file__).with_name('paired_training_check.json')
    f.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(json.dumps(result['variants']))
if __name__=='__main__':main()
