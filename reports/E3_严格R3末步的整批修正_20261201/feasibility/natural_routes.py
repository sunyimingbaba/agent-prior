"""Training-only test of a one-trajectory routing alternative using recorded natural prior endpoints."""
from pathlib import Path
import hashlib, json, sys
from collections import Counter
import numpy as np
import torch

HERE=Path(__file__).resolve().parent
BASE=HERE.parents[1]
SOURCE=BASE/'image_only_candidates_20261130'
GAL=BASE/'greedy_joint_rank40/inputs'
sys.path.insert(0,str(BASE/'greedy_joint_rank40/training'))
from evaluate import evaluate
EOS=((151645,),)
TOOL=((151657,22483,4790,1437,151645),(151645,))


def read(p):return json.loads(p.read_bytes())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def sig(path):return tuple(tuple(a['ids']) for a in path)
def mr(sim,gold):return np.mean([v.mean() for v in evaluate(sim,gold).values()])
def hit(ab):return np.asarray(ab>0,dtype=int).sum(axis=-1)


def choose(sim,ab,gold,eos,tools,ids,allslots=False):
    """Greedy constructive oracle, compared to the current same-gallery state at each image."""
    mat=np.stack([sim[i,eos[i]] for i in range(len(ids))])
    slots=eos.copy();start=mr(mat,gold);single=[];admitted=[];active=start
    origin=mat.copy()
    for i in range(len(ids)):
        candidates=range(8) if allslots else tools[i]
        choices=[];singles=[]
        s0=eos[i];h0=hit(ab[i,s0])
        for s in candidates:
            h=hit(ab[i,s])
            if h<h0:continue
            mat[i]=sim[i,s];m=mr(mat,gold)
            if m>=active-1e-12 and (m>active+1e-12 or h>h0):
                choices.append((h-h0,m,-s,s))
            origin[i]=sim[i,s];m0=mr(origin,gold)
            if m0>=start-1e-12 and (m0>start+1e-12 or h>h0):singles.append(s)
        origin[i]=sim[i,s0]
        single.append(bool(singles))
        if choices:
            _,active,_,slots[i]=max(choices);admitted.append(i)
        mat[i]=sim[i,slots[i]]
    final=mr(mat,gold)
    assert abs(final-active)<1e-10
    a=hit(ab[np.arange(len(ids)),eos]);z=hit(ab[np.arange(len(ids)),slots])
    return dict(images=len(ids),opportunity_single_row=sum(single),switched=len(admitted),mr_before=float(start),mr_after=float(final),
                correct_before=int(a.sum()),correct_after=int(z.sum()),questions=2*len(ids)),single


def effect(sim,ab,gold,eos,toolslot,route):
    chosen=np.array([t if allow and t>=0 else s for s,t,allow in zip(eos,toolslot,route)])
    ids=np.arange(len(eos));base=sim[ids,eos];after=sim[ids,chosen]
    x=hit(ab[ids,eos]);y=hit(ab[ids,chosen])
    return dict(images=len(eos),switched=int(np.sum(eos!=chosen)),mr_before=float(mr(base,gold)),mr_after=float(mr(after,gold)),
                delta_mr_pp=float(100*(mr(after,gold)-mr(base,gold))),correct_before=int(x.sum()),correct_after=int(y.sum()),
                correct_delta=int((y-x).sum()),gain_questions=int(np.sum((ab[ids,chosen]>0)&(ab[ids,eos]<=0))),
                lost_questions=int(np.sum((ab[ids,chosen]<=0)&(ab[ids,eos]>0))))


def main():
    roster=read(GAL/'roster.json')['rows'];train_names={r['image'] for r in roster}
    manifest=read(GAL/'manifest.json')
    assert all(sha(GAL/k)==v for k,v in manifest['files'].items())
    with np.load(GAL/'gallery.npz') as f:
        names=f['images'].tolist();pos=f['gold'];visible=f['visible_ids']
    original=BASE/'relation_candidates_20261120/native/features.pt'
    assert sha(original)=='5c0dcbba85f01c5a60ee68d0bbcd61911e49d2d575c3645e6b9c432eedc2af63'
    text=torch.load(original,map_location='cpu',weights_only=True)['features'][visible].double().numpy()
    rows={};source_hash={}
    for panel,where in [('98','joint_answer_pairs_20261127/fresh98'),('118','hard_reward_calibration_20261127/followup_pool')]:
        bank=BASE/'candidate_joint_mr_20261130/features/data'/(panel+'.npz')
        vec=BASE/where/'inputs/vectors.pt'
        declared=read(BASE/where/'inputs/manifest.json')
        assert sha(vec)==declared['compiled']['vectors.pt']
        rawidx=read(SOURCE/'records'/panel/'complete.json')
        source_hash[panel]=dict(candidate_vectors=sha(bank),raw_index=sha(SOURCE/'records'/panel/'complete.json'),detail_vectors=sha(vec))
        hard=torch.load(vec,map_location='cpu',weights_only=True)
        with np.load(bank) as data:
            for nm,rgb,pair,side,vis in zip(data['images'],data['rgb'],data['pair'],data['side'],data['visual']):
                name=str(nm); rawfile=SOURCE/'records'/panel/(name+'.pt')
                assert sha(rawfile)==rawidx['files'][name]
                raw=torch.load(rawfile,weights_only=True,map_location='cpu')
                assert raw['image']==name and raw['rgb']==str(rgb) and raw['adapter']==manifest['adapter']
                actions=[sig(a) for a in raw['actions']]
                hs=hard[name][:4].double().numpy();v=vis.astype(np.float64)
                a=(v@(hs[::2]-hs[1::2]).T)
                groups={k:[j for j,s in enumerate(actions) if s==k] for k in set(actions)}
                rows[name]=dict(eos=groups.get(EOS,[]),tool=groups.get(TOOL,[]),all=actions,vis=v,ab=a,
                                pair=str(pair),side=int(side),rgb=str(rgb),count=len(groups))
    assert set(names)==set(rows) and len(names)==216 and len(train_names)==40
    allvis=np.stack([rows[n]['vis'] for n in names]);allsim=allvis@text.T
    allab=np.stack([rows[n]['ab'] for n in names])
    train=[names.index(r['image']) for r in roster];other=[i for i in range(len(names)) if names[i] not in train_names]
    assert not ({rows[names[i]]['pair'] for i in train}&{rows[names[j]]['pair'] for j in other})
    def indexes(ids,both=False):return [i for i in ids if rows[names[i]]['eos'] and (not both or rows[names[i]]['tool'])]
    def gallery(ids,excludes=None):
        cols=pos[ids].any(0)
        if excludes is not None:cols &= ~pos[excludes].any(0)
        held=pos[ids][:,cols]
        assert held.any(1).all()
        return allsim[ids][:,:,cols],allab[ids],held,np.array([rows[names[i]]['eos'][0] for i in ids]),[rows[names[i]]['tool'] for i in ids]
    def probes(ids,exclude=None):
        sim,ab,g,e,t=gallery(ids,exclude)
        allc,_=choose(sim,ab,g,e,t,ids,True);two,labels=choose(sim,ab,g,e,t,ids,False)
        return dict(all_eight=allc,two_paths=two),dict(zip(ids,labels))
    def coverage(ids):
        return dict(total=len(ids),with_direct=len(indexes(ids)),with_both=len(indexes(ids,True)),mean_unique=float(np.mean([rows[names[i]]['count'] for i in ids])))
    et=indexes(train);eo=indexes(other)
    assert len(et)==40
    training,labels=probes(et)
    # Determine gate targets only in the 40-image training gallery with training-owned caption IDs.
    # Single nearest *other natural pair's* direct image vector; no threshold or fitted model.
    # Evaluate the disjoint reward-gallery remainder on its own images and caption IDs, excluding IDs shared with training.
    def nearest(trainlabels,targets):
        keys=[i for i in trainlabels if rows[names[i]]['tool']]
        v=np.stack([allvis[j,rows[names[j]]['eos'][0]] for j in keys]);v=v/np.linalg.norm(v,axis=-1,keepdims=True)
        rt=[]
        for i in targets:
            q=allvis[i,rows[names[i]]['eos'][0]];idx=int(np.argmax(v@(q/np.linalg.norm(q))))
            assert rows[names[keys[idx]]]['pair']!=rows[names[i]]['pair']
            rt.append(trainlabels[keys[idx]])
        return rt
    route_by_id={}
    for pair in dict.fromkeys(rows[names[i]]['pair'] for i in train):
        out=[i for i in train if rows[names[i]]['pair']==pair];inner=[i for i in train if i not in out]
        s,a,g,e,t=gallery(inner)
        _,l=choose(s,a,g,e,t,inner,False)
        route_by_id.update(zip(out,nearest(dict(zip(inner,l)),out)))
    def evaluate_gate(ids,route,exclude=None):
        s,a,g,e,t=gallery(ids,exclude)
        return dict(always_tool_if_observed=effect(s,a,g,e,[v[0] if v else -1 for v in t],[True]*len(ids)),
                    nearest=effect(s,a,g,e,[v[0] if v else -1 for v in t],route),
                    attempted_unobserved=int(sum(o and not v for o,v in zip(route,t))),captions=g.shape[1])
    train_gate=evaluate_gate(et,[route_by_id[i] for i in et])
    # Remove any held images that have no remaining positive text; exclusions are frozen by caption IDs alone.
    novel_cols=~pos[train].any(0)
    eo=[j for j in eo if pos[j,novel_cols].any()]
    other_gate=evaluate_gate(eo,nearest(labels,eo),train)
    # Fully trace-observed subset: gate never relies on putative fallback when a branch was absent from 8 draws.
    both=[j for j in eo if rows[names[j]]['tool']]
    conditional=evaluate_gate(both,nearest(labels,both),train)
    strict_route=Counter('eos' if rows[r['image']]['all'][r['initial_strict_slot']]==EOS else 'canonical_tool' if rows[r['image']]['all'][r['initial_strict_slot']]==TOOL else 'other' for r in roster)
    result=dict(train=training,coverage=dict(train=coverage(train),other=coverage(other)),train_pair_crossfit=train_gate,
                disjoint_reward_remaining=other_gate,disjoint_fully_observed=conditional,strict_selected_path=dict(strict_route),
                source_hashes=source_hash,train_roster_sha256=sha(GAL/'roster.json'),raw_routes=dict(direct=EOS,tool=TOOL))
    (HERE/'natural_routes.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k not in ('source_hashes','train_roster_sha256','raw_routes')},indent=2))


if __name__=='__main__':main()
