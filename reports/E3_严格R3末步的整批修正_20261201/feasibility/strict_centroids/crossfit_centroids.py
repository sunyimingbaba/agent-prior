"""Leave one pair out, fit the previously fixed Qwen centroid rule on strict-A single-row labels."""
import json
from pathlib import Path
import sys

import numpy as np
import torch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'threshold'))
import crossfit as base
read,sha,load=base.read,base.sha,base.load
STAGE,BASE=HERE.parents[1],HERE.parents[2]


def predict(hidden, train, test, labels):
    if labels.all() or not labels.any():
        return np.zeros(len(test)), np.zeros(len(test),dtype=bool)
    x=hidden[train]
    center=x.mean(axis=0)
    normalized=x-center
    normalized/=np.linalg.norm(normalized,axis=1,keepdims=True)
    proto0=normalized[~labels].mean(0)
    proto1=normalized[labels].mean(0)
    proto0/=np.linalg.norm(proto0)
    proto1/=np.linalg.norm(proto1)
    scores=(hidden[test]-center)@(proto1-proto0)
    assert np.isfinite(scores).all()
    return scores, scores>0


def main():
    torch.set_num_threads(1)
    records=BASE/'strict_full40_action_20261201/records'
    cp=read(records/'complete.json')
    assert cp['terminal_hidden_checks']==cp['baseline_visual_checks']==40
    assert all(sha(records/p)==cp[k] for p,k in [('tool.pt','tool'),('visuals.pt','visuals'),('routes.json','routes')])
    archive=load(records/'visuals.pt')
    forced=load(records/'tool.pt')
    initial=STAGE/'evidence/start/greedy.pt'
    start=load(initial)
    assert sha(initial)==read(STAGE/'evidence/start/metrics.json')['greedy_sha256']
    assert all(v['actions']==[[151645]] and not v['calls'] for v in start)
    assert torch.equal(archive['direct'],torch.stack([v['visual'] for v in start]))
    assert torch.equal(archive['tool'],torch.stack([v['visual'] for v in forced]))
    assert all(f['prefix_ids'][0]==o['prefix_ids'][0] and f['calls'] and
        all(x['natural_argmax']==t for x,t in zip(f['forced_steps'][1:],f['actions'][0][1:],strict=True)) for f,o in zip(forced,start,strict=True))
    hidden=torch.stack([r['hidden'] for r in start]).double().numpy()
    assert hidden.shape==(40,3584) and np.isfinite(hidden).all()
    threshold=read(HERE.parent/'threshold/result.json')
    gal=BASE/'greedy_joint_rank40/inputs'
    roster=read(gal/'roster.json')['rows']
    names=[r['image'] for r in roster]
    assert names==archive['images']==[r['image'] for r in start]==[r['image'] for r in forced]
    assert all(a['rgb']==b['rgb']==r['rgb_sha256'] for a,b,r in zip(start,forced,roster,strict=True))
    ids=np.asarray(archive['gallery_indices'])
    occ_file=BASE/'strict_full40_owner_20261201/inputs/visible_occurrences.json'
    occ=read(occ_file)
    assert sha(occ_file)==threshold['inputs']['occurrences'] and sha(gal/'roster.json')==threshold['inputs']['roster']
    assert sha(gal/'gallery.npz')==occ['gallery'] and sha(records/'complete.json')==threshold['inputs']['routes_completion']
    owners,cols=np.array(occ['owners']),np.array(occ['columns'])
    assert owners.shape==cols.shape==(656,)
    native=BASE/'relation_candidates_20261120/native/features.pt'
    assert sha(native)=='5c0dcbba85f01c5a60ee68d0bbcd61911e49d2d575c3645e6b9c432eedc2af63'
    with np.load(gal/'gallery.npz') as g:
        frozen=g['sim'].astype(float);texts=load(native)['features'][g['visible_ids']].double()
        assert [g['images'][i] for i in ids]==names and ids.tolist()==[r['gallery_index'] for r in roster]
    targets={}
    for panel,p in [('98','joint_answer_pairs_20261127/fresh98'),('118','hard_reward_calibration_20261127/followup_pool')]:
        folder=BASE/p/'inputs'
        assert sha(folder/'vectors.pt')==read(folder/'manifest.json')['compiled']['vectors.pt']
        targets[panel]=load(folder/'vectors.pt')
    hard=torch.stack([targets[r['panel']][r['image']][:4] for r in roster]).double()
    sims=np.stack([(archive[k].double()@texts.T).numpy() for k in ('direct','tool')],axis=1)
    hits=np.stack([((archive[k].double()[:,None]*(hard[:,::2]-hard[:,1::2])).sum(-1)>0).numpy() for k in ('direct','tool')],axis=1)
    groups=[r['pair'] for r in roster]
    ids40=np.arange(40)
    pairids=list(dict.fromkeys(groups))
    pairs=np.array([[i for i,r in enumerate(roster) if r['pair']==p] for p in pairids])
    assert pairs.shape==(20,2)
    def measure(train,removed,choices):
        mask=~np.isin(np.arange(216),ids[removed])
        cap=mask[owners]
        unique=frozen.copy()
        unique[ids[train]]=sims[train,choices.astype(int)]
        smat=unique[mask][:,cols[cap]]
        pos=np.arange(216)[mask][:,None]==owners[cap][None,:]
        assert pos.any(0).all() and pos.any(1).all() and smat.shape==pos.shape
        rc={k:float(v.mean()) for k,v in base.evaluate(smat,pos).items()}
        return rc,float(np.mean(list(rc.values())))
    def outcome(route):
        rc,m=measure(ids40,[],route)
        good=hits[ids40,route.astype(int)]
        return dict(mR=m,correct=int(good.sum()),simultaneous=int(good[pairs].all(1).sum()),calls=int(route.sum()),recall=rc,
                    invoked=[k for k,f in zip(names,route,strict=True) if f])
    oof={k:np.zeros(40,dtype=bool) for k in ('rank','joint')}
    folds=[]
    for name,test in zip(pairids,pairs):
        train=np.setdiff1d(ids40,test)
        assert len(train)==38 and name not in {groups[i] for i in train}
        route=np.zeros(38,dtype=bool)
        _,m0=measure(train,test,route)
        dmr=[]
        dab=(hits[train,1].astype(int)-hits[train,0].astype(int)).sum(1)
        for i in range(len(train)):
            route[i]=True
            _,m=measure(train,test,route)
            dmr.append(m-m0)
            route[i]=False
        delta=np.array(dmr)
        labels={'rank':delta>1e-12,'joint':(delta>=-1e-12)&(dab>=0)&((delta>1e-12)|(dab>0))}
        info={}
        for arm,lab in labels.items():
            scores,selection=predict(hidden,train,test,lab)
            oof[arm][test]=selection
            info[arm]=dict(positive=int(lab.sum()),empty_class=bool(lab.all() or not lab.any()),scores=scores.tolist(),tool=selection.tolist())
        folds.append(dict(pair=name,heldout=[names[i] for i in test],removed_caption_instances=int(np.isin(owners,ids[test]).sum()),base_mR=m0,
            labels=[dict(image=names[j],delta_mR=dmr[i],delta_AB=int(dab[i]),rank=bool(labels['rank'][i]),joint=bool(labels['joint'][i])) for i,j in enumerate(train)],
            fit=info))
    levels={'strict':outcome(np.zeros(40,dtype=bool)),**{k:outcome(v) for k,v in oof.items()}}
    assert levels['strict']['mR']==threshold['direct']['mR'] and levels['strict']['correct']==threshold['direct']['correct'] and levels['strict']['simultaneous']==threshold['direct']['simultaneous']
    contrasts={}
    for a,b in [('rank','strict'),('joint','strict'),('joint','rank')]:
        contrasts[a+'-'+b]=dict(mR_pp=100*(levels[a]['mR']-levels[b]['mR']),AB=levels[a]['correct']-levels[b]['correct'],
                                simultaneous=levels[a]['simultaneous']-levels[b]['simultaneous'])
    change=contrasts['joint-strict']
    result=dict(inputs=dict(protocol=sha(HERE/'事前协议.md'),script=sha(Path(__file__)),greedy=sha(initial),paired_paths=sha(records/'complete.json'),
        occurrences=sha(occ_file),training=sha(gal/'roster.json'),previous_classifier=sha(HERE.parent/'paired_training_check.py')),
        levels=levels,contrasts=contrasts,folds=folds,disagreements=int((oof['rank']!=oof['joint']).sum()),
        passed=bool(change['mR_pp']>1e-10 and change['AB']>=0 and change['simultaneous']>=0))
    (HERE/'result.json').write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k not in ('folds','inputs')}))


if __name__=='__main__':
    main()
