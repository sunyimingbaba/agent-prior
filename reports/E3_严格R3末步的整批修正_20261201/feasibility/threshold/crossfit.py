"""Fit a one-dimensional first-action threshold with one natural pair removed per fold."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
STAGE = HERE.parents[1]
BASE = STAGE.parent
SOURCE = BASE / 'strict_full40_action_20261201'
GAL = BASE / 'greedy_joint_rank40/inputs'
sys.path.insert(0, str(GAL.parent / 'training'))
from evaluate import evaluate


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def load(path):
    return torch.load(path, map_location='cpu', weights_only=True)


def thresholds(scores):
    s = np.unique(scores)
    return [np.inf, *((s[:-1]+s[1:])/2)[::-1], -np.inf]


def label(t):
    return 'all_natural' if t==np.inf else 'all_tool' if t==-np.inf else float(t)


def main():
    torch.set_num_threads(1)
    manifest=read(GAL/'manifest.json')
    assert all(sha(GAL/k)==v for k,v in manifest['files'].items())
    occurrence=BASE/'strict_full40_owner_20261201/inputs/visible_occurrences.json'
    occ=read(occurrence)
    assert occ['gallery']==sha(GAL/'gallery.npz')
    owners,cols=np.array(occ['owners']),np.array(occ['columns'])
    assert owners.shape==cols.shape==(656,)
    roster=read(GAL/'roster.json')['rows']
    records=SOURCE/'records'
    cp=read(records/'complete.json')
    for k in ('routes','tool','visuals'):
        assert sha(records/(k+('.json' if k=='routes' else '.pt')))==cp[k]
    routes=read(records/'routes.json')
    archive=load(records/'tool.pt')
    new=load(records/'visuals.pt')
    ids=np.asarray(new['gallery_indices'])
    names=new['images']
    assert names==[r['image'] for r in roster]==[r['image'] for r in routes]==[r['image'] for r in archive]
    assert np.array_equal(ids,[r['gallery_index'] for r in roster]) and len(set(ids))==40
    natural_tokens=Counter()
    equivalents=Counter()
    for row,act in zip(routes,archive):
        assert act['calls'] and len(act['calls'])==len(act['actions'])-1
        for k,(token,proc) in enumerate(zip(act['actions'][0],act['forced_steps'],strict=True)):
            equivalents[k,proc['natural_argmax']==token]+=1
            if k==0:natural_tokens[int(proc['natural_argmax'])]+=1
        assert act['actions'][0][0]==151657 and act['forced_steps'][0]['natural_argmax']==row['logits']['processed_argmax']
    assert equivalents=={(0,False):40,**{(k,True):40 for k in range(1,5)}}
    assert natural_tokens=={151645:40}
    s=np.array([r['logits']['raw_tool']-r['logits']['raw_eos'] for r in routes])
    assert np.isfinite(s).all()
    native=BASE/'relation_candidates_20261120/native/features.pt'
    assert sha(native)=='5c0dcbba85f01c5a60ee68d0bbcd61911e49d2d575c3645e6b9c432eedc2af63'
    with np.load(GAL/'gallery.npz') as g:
        frozen=g['sim'].astype(np.float64)
        texts=load(native)['features'][g['visible_ids']].double()
        assert [g['images'][i] for i in ids]==names
    positives=np.arange(216)[:,None]==owners[None]
    assert frozen.shape==(216,260)
    targets={}
    for panel,where in [('98','joint_answer_pairs_20261127/fresh98'),('118','hard_reward_calibration_20261127/followup_pool')]:
        folder=BASE/where/'inputs'
        assert sha(folder/'vectors.pt')==read(folder/'manifest.json')['compiled']['vectors.pt']
        targets[panel]=load(folder/'vectors.pt')
    hard=torch.stack([targets[r['panel']][r['image']][:4] for r in roster]).double()
    margin_axis=hard[:,::2]-hard[:,1::2]
    pair_ids=[r['pair'] for r in roster]
    pairs=np.array([[i for i,r in enumerate(roster) if r['pair']==p] for p in dict.fromkeys(pair_ids)])
    assert pairs.shape==(20,2) and all([roster[i]['side'],roster[j]['side']] in ([0,1],[1,0]) for i,j in pairs)
    similarities=np.stack([(new[k].double()@texts.T).numpy() for k in ('direct','tool')],axis=1)
    hits=np.stack([((new[k].double()[:,None]*margin_axis).sum(-1)>0).numpy() for k in ('direct','tool')],axis=1)
    ix=np.arange(40)
    def subset_measures(active,selected_pairs,route,remove):
        route=np.array(route,dtype=int)
        assert len(route)==len(active) and set(remove).isdisjoint(ids[active])
        mask=np.ones(216,dtype=bool)
        mask[remove]=False
        cmask=mask[owners]
        scores=frozen.copy()
        scores[ids[active]]=similarities[active,route]
        scores=scores[mask][:,cols[cmask]]
        pos=positives[mask][:,cmask]
        assert pos.any(1).all() and pos.any(0).all()
        recall={k:float(v.mean()) for k,v in evaluate(scores,pos).items()}
        correct=hits[active,route]
        selected_map={idx:i for i,idx in enumerate(active)}
        pair_pos=[[selected_map[i] for i in pair] for pair in selected_pairs]
        pair_correct=correct[pair_pos].all(1)
        return dict(mR=float(np.mean(list(recall.values()))),recall=recall,correct=int(correct.sum()),
                    simultaneous=int(pair_correct.sum()),calls=int(route.sum()),images=len(mask.nonzero()[0]),captions=len(cols[cmask]))
    choices={arm:np.zeros(40,dtype=bool) for arm in ('rank','joint')}
    folds=[]
    for k,test in enumerate(pairs):
        train=np.setdiff1d(ix,test)
        allowed=pairs[np.arange(20)!=k]
        fit=s[train]
        candidates=[]
        for t in thresholds(fit):
            flag=fit>t
            ms=subset_measures(train,allowed,flag,ids[test])
            candidates.append((t,ms))
        assert candidates[0][1]['calls']==0 and candidates[-1][1]['calls']==38
        assert len(set(row['calls'] for _,row in candidates))==len(candidates)
        before=candidates[0][1]
        selected={}
        for arm in choices:
            eligible=[(t,m) for t,m in candidates if arm=='rank' or (
                m['correct']>=before['correct'] and m['simultaneous']>=before['simultaneous'])]
            best=max(m['mR'] for _,m in eligible)
            t,m=min([(t,m) for t,m in eligible if best-m['mR']<=1e-12],key=lambda x:x[1]['calls'])
            choices[arm][test]=s[test]>t
            selected[arm]=dict(threshold=label(t),fit=m,tool=[bool(z) for z in choices[arm][test]])
        folds.append(dict(heldout_pair=pair_ids[test[0]],heldout_images=[names[i] for i in test],
            heldout_logits=s[test].tolist(),excluded_gallery_rows=ids[test].tolist(),candidates=[
                dict(threshold=label(t),metrics=m) for t,m in candidates], selected=selected))
    q={}
    direct=subset_measures(ix,pairs,np.zeros(40),[])
    historic=read(BASE/'strict_full40_owner_20261201/training_decision.json')['initial_metrics']
    assert abs(historic['mR']-direct['mR'])<1e-12 and historic['ab_correct']==direct['correct'] and historic['pair_wordings_correct']==direct['simultaneous']
    for arm,routing in choices.items():
        q[arm]=subset_measures(ix,pairs,routing,[])
        q[arm].update(mR_delta_pp=100*(q[arm]['mR']-direct['mR']),correct_delta=q[arm]['correct']-direct['correct'],
                      simultaneous_delta=q[arm]['simultaneous']-direct['simultaneous'],
                      images_routed=[n for n,z in zip(names,routing) if z])
    differing=[n for n,x in zip(names,choices['rank']!=choices['joint']) if x]
    report=dict(inputs=dict(routes_completion=sha(records/'complete.json'),protocol=sha(HERE/'事前协议.md'),script=sha(Path(__file__)),
        roster=sha(GAL/'roster.json'),occurrences=sha(occurrence)),raw_logit_gaps=dict(sorted_unique=np.unique(s).tolist()),
        raw_argmax_histogram=dict(Counter(row['logits']['raw_argmax'] for row in routes)),natural_first_tokens=dict(natural_tokens),
        first_token_sufficient=dict(remaining_greedy_tokens=160,verified_equal=160),direct=direct,crossfit=q,
        disagreements=len(differing),disagreeing_images=differing,folds=folds)
    out=HERE/'result.json'
    out.write_text(json.dumps(report,ensure_ascii=False,allow_nan=False,indent=2)+'\n')
    print(json.dumps({k:report[k] for k in ('direct','crossfit','disagreements','raw_argmax_histogram')}))


if __name__=='__main__':
    main()
