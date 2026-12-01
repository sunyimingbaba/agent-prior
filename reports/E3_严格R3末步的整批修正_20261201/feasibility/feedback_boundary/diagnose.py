"""Change only tool feedback boundaries, evaluating fixed OOF routes and matched centroid refits."""
from pathlib import Path
import json
import sys
import numpy as np
import torch

HERE=Path(__file__).resolve().parent
OLD=HERE.parent/'strict_centroids'
sys.path.insert(0,str(OLD))
from crossfit_centroids import load,read,sha,base,predict,BASE,STAGE

ARMS=('rank','joint')


class Trials:
    def __init__(self):
        old=read(OLD/'result.json'); self.old=old
        gal=BASE/'greedy_joint_rank40/inputs'
        r=BASE/'strict_feedback40_20261201'
        info=read(r/'records/complete.json');self.certificate=sha(r/'records/complete.json')
        assert info['model']==read(OLD/'holdout/frozen.json')['adapter'] and info['preregistration']==sha(r/'preregistered.json') and info['source']==sha(r/'sources.json')
        assert all(sha(r/'records'/nm)==info[k] for nm,k in [('closed.pt','full'),('visuals.pt','visual'),('continuations.json','continuations')])
        before=BASE/'strict_full40_action_20261201/records'
        cp=read(before/'complete.json'); assert sha(before/'complete.json')==old['inputs']['paired_paths']
        assert cp['tool']==info['reused_inline']==sha(before/'tool.pt')
        initial=STAGE/'evidence/start/greedy.pt'
        assert sha(initial)==old['inputs']['greedy']
        eos=load(initial); inline=load(before/'tool.pt'); closed=load(r/'records/closed.pt'); vv=load(r/'records/visuals.pt')
        self.rows=read(gal/'roster.json')['rows']
        assert sha(gal/'roster.json')==old['inputs']['training']
        self.ids=np.array([r['gallery_index'] for r in self.rows])
        self.names=[r['image'] for r in self.rows]
        assert vv['images']==self.names and len(set(self.names))==len(set(self.ids))==40
        vectors={k:torch.stack([v['visual'] for v in obj]).double() for k,obj in [('eos',eos),('inline',inline),('closed',closed)]}
        assert torch.equal(vectors['closed'],vv['closed'].double())
        for a,b,c,w in zip(eos,inline,closed,self.rows,strict=True):
            assert a['image']==b['image']==c['image']==w['image'] and a['rgb']==b['rgb']==c['rgb']==w['rgb_sha256']
            assert a['actions']==[[151645]] and not a['calls'] and b['actions'][0]==c['actions'][0]
            assert b['source']==c['source'] and b['adapter']==c['adapter']==info['model']
            assert a['prefix_ids'][0]==b['prefix_ids'][0]==c['prefix_ids'][0]
            assert b['calls']==[w['feedback']] and c['calls'] and all(f==w['feedback'] for f in c['calls'])
            assert all('<|im_start|>user\n<result>'+w['feedback']+'</result><|im_end|>\n<|im_start|>assistant\n' in text for text in c['rendered_continuation'])
        self.hidden=torch.stack([v['hidden'] for v in eos]).double().numpy();assert self.hidden.shape==(40,3584)
        occ=BASE/'strict_full40_owner_20261201/inputs/visible_occurrences.json'; assert sha(occ)==old['inputs']['occurrences']
        oc=read(occ);assert oc['gallery']==sha(gal/'gallery.npz')
        self.owner,self.cols=np.array(oc['owners']),np.array(oc['columns']);assert self.owner.shape==self.cols.shape==(656,)
        native=BASE/'relation_candidates_20261120/native/features.pt'
        assert sha(native)=='5c0dcbba85f01c5a60ee68d0bbcd61911e49d2d575c3645e6b9c432eedc2af63'
        with np.load(gal/'gallery.npz') as g:
            self.frozen=g['sim'].astype(float);texts=load(native)['features'][g['visible_ids']].double()
        targets={}
        for panel,loc in [('98','joint_answer_pairs_20261127/fresh98'),('118','hard_reward_calibration_20261127/followup_pool')]:
            f=BASE/loc/'inputs/vectors.pt';assert sha(f)==read(f.parent/'manifest.json')['compiled']['vectors.pt'];targets[panel]=load(f)
        hard=torch.stack([targets[r['panel']][r['image']][:4] for r in self.rows]).double()
        self.hits={k:((v[:,None]*(hard[:,::2]-hard[:,1::2])).sum(-1)>0).numpy() for k,v in vectors.items()}
        self.sim={k:(v@texts.T).numpy() for k,v in vectors.items()}
        self.pair_names=list(dict.fromkeys(r['pair'] for r in self.rows))
        self.pairs=np.asarray([[i for i,r in enumerate(self.rows) if r['pair']==p] for p in self.pair_names])
        assert self.pairs.shape==(20,2)

    def measure(self,idx,removed,route,branch):
        keep=~np.isin(np.arange(216),self.ids[removed]);cap=keep[self.owner]
        s=self.frozen.copy();s[self.ids[idx]]=np.where(route[:,None],self.sim[branch][idx],self.sim['eos'][idx])
        scores=s[keep][:,self.cols[cap]];mask=np.arange(216)[keep,None]==self.owner[cap][None]
        assert mask.any(0).all() and mask.any(1).all()
        rc={k:float(v.mean()) for k,v in base.evaluate(scores,mask).items()}
        q=np.where(route[:,None],self.hits[branch][idx],self.hits['eos'][idx])
        selector={v:i for i,v in enumerate(idx)}
        groups=[[selector[i],selector[j]] for i,j in self.pairs if i in selector and j in selector]
        return dict(mR=float(np.mean(list(rc.values()))),correct=int(q.sum()),simultaneous=int(q[groups].all(1).sum()),
            recall=rc,calls=int(route.sum()),invoked=[self.names[i] for i in idx[route]])

    def labels(self,idx,removed):
        route=np.zeros(len(idx),dtype=bool)
        m=self.measure(idx,removed,route,'closed')
        dmr=[];dab=[]
        for i in range(len(idx)):
            route[i]=True
            alt=self.measure(idx,removed,route,'closed')
            dmr.append(alt['mR']-m['mR']);dab.append(alt['correct']-m['correct']);route[i]=False
        dm=np.asarray(dmr);da=np.asarray(dab)
        return {'rank':dm>1e-12,'joint':(dm>=-1e-12)&(da>=0)&((dm>1e-12)|(da>0))},dmr,dab


def difference(a,b):
    return dict(mR_pp=100*(a['mR']-b['mR']),AB=a['correct']-b['correct'],simultaneous=a['simultaneous']-b['simultaneous'])


def main():
    torch.set_num_threads(1);data=Trials();idx=np.arange(40)
    old=data.old
    locked={k:np.zeros(40,dtype=bool) for k in ARMS};refit={k:np.zeros(40,dtype=bool) for k in ARMS}
    folds=[]
    for p,pair in enumerate(data.pairs):
        name=data.pair_names[p];prev=old['folds'][p]
        assert prev['pair']==name and prev['heldout']==[data.names[j] for j in pair]
        train=np.setdiff1d(idx,pair);y,dmr,dab=data.labels(train,pair)
        fit={}
        for arm in ARMS:
            locked[arm][pair]=prev['fit'][arm]['tool']
            margins,flags=predict(data.hidden,train,pair,y[arm]);refit[arm][pair]=flags
            fit[arm]=dict(positive=int(y[arm].sum()),margin=margins.tolist(),tool=flags.tolist(),previous_tool=locked[arm][pair].tolist())
        folds.append(dict(pair=name,removed=prev['heldout'],labels=[dict(image=data.names[j],mR_change=dmr[i],AB_change=dab[i],
             rank=bool(y['rank'][i]),joint=bool(y['joint'][i])) for i,j in enumerate(train)],fit=fit))
    def panel(routes,branch):return {k:data.measure(idx,[],a,branch) for k,a in routes.items()}
    initial=data.measure(idx,[],np.zeros(40,dtype=bool),'inline')
    inline=panel(locked,'inline');fixed=panel(locked,'closed');updated=panel(refit,'closed')
    for a in ARMS:
        assert inline[a]==old['levels'][a]
    assert initial==old['levels']['strict']
    effects={k:difference(fixed[k],inline[k]) for k in ARMS}
    contrasts={k:difference(updated[k],initial) for k in ARMS};contrasts['joint-rank']=difference(updated['joint'],updated['rank'])
    d=contrasts['joint']
    out=dict(protocol=sha(HERE/'事前协议.md'),scorer=sha(Path(__file__)),old_folds=sha(OLD/'result.json'),paired_source=data.certificate,
         strict=initial,inline_old_routing=inline,role_feedback_old_routing=fixed,pure_format_effect=effects,
         fixed_vs_strict={a:difference(fixed[a],initial) for a in ARMS},oof=updated,contrasts=contrasts,
         disagreements=int((refit['rank']!=refit['joint']).sum()),folds=folds,
         passed=bool(d['mR_pp']>1e-10 and d['AB']>=0 and d['simultaneous']>=0))
    (HERE/'result.json').write_text(json.dumps(out,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
    print(json.dumps({k:out[k] for k in ('pure_format_effect','fixed_vs_strict','contrasts','disagreements','passed')}))


if __name__=='__main__':main()
