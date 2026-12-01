"""Real EOS-referenced single-row counterfactuals for the frozen 216 × 656 owner-preserving gallery."""
from pathlib import Path
from collections import Counter
from math import comb
import json
import numpy as np
import torch
import natural_routes as n


def alternative_recall(matrix,gold):
    """Average hits at each cutoff by counting scores above the strongest positive and ties at it."""
    out={}
    for name,s,positive in [('I2T',matrix,gold),('T2I',matrix.T,gold.T)]:
        top=np.where(positive,s,-np.inf).max(1,keepdims=True)
        above=(s>top).sum(1);nb=(s==top).sum(1);np_=((s==top)&positive).sum(1)
        for k in (1,5,10):
            data=[]
            for a,b,p in zip(above,nb,np_):
                j=k-int(a);b=int(b);p=int(p)
                if j<=0: data.append(0.)
                elif j>b-p:data.append(1.)
                else:data.append(1-comb(b-p,j)/comb(b,j))
            out[name+'_R'+str(k)]=float(np.mean(data))
    return out


def main():
    lock=n.read(n.HERE/'background_lock.json')
    rows=n.read(n.GAL/'rows.json'); train={r['image'] for r in n.read(n.GAL/'roster.json')['rows']}
    with np.load(n.GAL/'gallery.npz') as g:
        names=g['images'].tolist();ids=g['visible_ids'];gold_260=g['gold']
    assert names==[r['image'] for r in rows] and len(names)==216
    bank=n.BASE/'relation_candidates_20261120/native/features.pt'
    assert n.sha(bank)=='5c0dcbba85f01c5a60ee68d0bbcd61911e49d2d575c3645e6b9c432eedc2af63'
    t=torch.load(bank,map_location='cpu',weights_only=True)['features'][ids].double().numpy()
    col={int(v):i for i,v in enumerate(ids)}
    pairs=[(i,col[j]) for i,r in enumerate(rows) for j in r['native_ids'] if j in col]
    owner,expanded=np.array(pairs,dtype=int).T
    check=np.zeros_like(gold_260);check[owner,expanded]=True
    assert np.array_equal(gold_260,check) and len(owner)==656
    gold=np.arange(216)[:,None]==owner[None,:]
    assert gold.shape==(216,656) and gold.any(1).all() and np.all(gold.sum(0)==1)
    loaded={}
    for tag,folder in [('98','joint_answer_pairs_20261127/fresh98'),('118','hard_reward_calibration_20261127/followup_pool')]:
        source=n.BASE/'candidate_joint_mr_20261130/features/data'/(tag+'.npz')
        assert n.sha(source)==lock['feature_sha'][tag]
        hard=torch.load(n.BASE/folder/'inputs/vectors.pt',map_location='cpu',weights_only=True)
        manifest=n.read(n.SOURCE/'records'/tag/'complete.json')
        with np.load(source) as data:
            for name,x in zip(data['images'].tolist(),data['visual']):
                f=n.SOURCE/'records'/tag/(name+'.pt')
                assert n.sha(f)==manifest['files'][name]
                raw=torch.load(f,map_location='cpu',weights_only=True)
                assert raw['adapter']==lock['initial'] and raw['query']==lock['question']
                action=[n.sig(p) for p in raw['actions']]
                z=x.astype(float)
                hv=hard[name][:4].double().numpy()
                ab=z@(hv[::2]-hv[1::2]).T
                loaded[name]=(z,ab,action.index(n.EOS),[i for i,s in enumerate(action) if s==n.TOOL])
    visuals=np.stack([loaded[nm][0] for nm in names]); ab=np.stack([loaded[nm][1] for nm in names])
    eos=np.array([loaded[nm][2] for nm in names])
    sim260=visuals@t.T
    base=sim260[np.arange(216),eos][:,expanded].copy()
    base_metrics=n.evaluate(base,gold);base_six={k:float(v.mean()) for k,v in base_metrics.items()}
    independent=alternative_recall(base,gold)
    assert all(abs(independent[k]-v)<1e-13 for k,v in base_six.items())
    base_mr=np.mean(list(base_six.values()));mat=base.copy();all_rows=[];checks=[]
    for i,row in enumerate(rows):
        cache={}
        hits=(ab[i]>0).sum(1);scores=[]
        for s in range(8):
            key=sim260[i,s].tobytes()
            if key not in cache:
                mat[i]=sim260[i,s,expanded]
                metrics=n.evaluate(mat,gold)
                d=float(np.mean([v.mean() for v in metrics.values()])-base_mr)
                if i in (0,52,109,160,215) and s in (0,5,7):
                    alt=alternative_recall(mat,gold)
                    err=max(abs(alt[k]-v.mean()) for k,v in metrics.items())
                    assert err<1e-13;checks.append(dict(index=i,slot=s,max_abs=float(err)))
                cache[key]=d
            scores.append(dict(slot=s,delta_mr=cache[key],delta_correct=int(hits[s]-hits[eos[i]])))
        mat[i]=base[i];assert abs(scores[eos[i]]['delta_mr'])<1e-14
        all_rows.append(dict(image=row['image'],pair=row['pair'],attribute=row['attribute'],train=row['image'] in train,
                             eos=int(eos[i]),tool_slots=loaded[row['image']][3],ab_before=int(hits[eos[i]]),slots=scores))
    tests={'mR_up_AB_up':lambda m,a:m>1e-12 and a>0,
           'mR_up_AB_preserved':lambda m,a:m>1e-12 and a>=0,
           'AB_up_mR_preserved':lambda m,a:a>0 and m>=-1e-12}
    summary={}
    for group,condition in [('train40',True),('other176',False)]:
        group_rows=[r for r in all_rows if r['train']==condition]; assert len(group_rows)==(40 if condition else 176)
        bymode={}
        for mode in ['all_eight','canonical_tool']:
            tab={}
            for crit,rule in tests.items():
                cases=[]
                for r in group_rows:
                    use=range(8) if mode=='all_eight' else r['tool_slots']
                    if any(rule(r['slots'][j]['delta_mr'],r['slots'][j]['delta_correct']) for j in use):cases.append(r)
                pairs_hit=Counter(r['pair'] for r in cases)
                tab[crit]=dict(images=len(cases),pairs=len(pairs_hit),pairs_both_images=sum(v==2 for v in pairs_hit.values()),
                               attributes=len({r['attribute'] for r in cases}))
            bymode[mode]=tab
        summary[group]=dict(images=len(group_rows),pairs=len({r['pair'] for r in group_rows}),
                            with_canonical=sum(bool(r['tool_slots']) for r in group_rows),counts=bymode)
    result=dict(reference='Archive R0 A, all 216 direct EOS. One actual candidate replaces one row, 215 fixed.',
                shapes=[216,656],unique_text_ids=len(ids),positive_q_threshold=1e-12,base_mR=float(base_mr),
                base_recall=base_six,base_AB_correct=int(sum(r['ab_before'] for r in all_rows)),summary=summary,
                independent_tie_checks=checks,source=dict(roster=n.sha(n.GAL/'roster.json'),gallery=n.sha(n.GAL/'gallery.npz'),
                rows=n.sha(n.GAL/'rows.json'),text=n.sha(bank),feature_sha=lock['feature_sha']),records=all_rows)
    (n.HERE/'opportunity_216.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(summary)
if __name__=='__main__':main()
