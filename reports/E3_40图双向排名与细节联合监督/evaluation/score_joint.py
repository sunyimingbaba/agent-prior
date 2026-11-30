"""Score each fixed policy, using the matched no-auxiliary control and an independent metric implementation."""
import argparse
from collections import defaultdict
import gzip
import json
from pathlib import Path
import sys

import numpy as np
import torch

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
REPORTS=ROOT.parent
MARGIN=REPORTS/'E3_40图单次先验细节损失'
sys.path.insert(0,str(MARGIN/'evaluation'))
import score_margin as baseline
sys.path.insert(0,str(MARGIN/'decode'))
import score_fit

OLD=baseline.OLD
ref=baseline.ref
read,sha=baseline.read,baseline.sha
score_holdout,score_formal=baseline.score_holdout,baseline.score_formal
COMP=[('joint','rank'),('rank','new40'),('joint','strict40'),('joint','new40'),('rank','strict40'),('new40','strict40')]
FIT_COMP=[('joint','rank'),('rank','new40'),('joint','new40')]


def verify_training(batch,arm,old):
    src=ROOT/'batches'/batch/'models'/arm
    complete=read(src/'complete.json')
    old_cp=read(old/'models/new/complete.json')
    assert complete['steps']==old_cp['steps']==40 and complete['initial']==old_cp['initial']
    assert complete['train']==old_cp['train']==sha(OLD/'inputs/roster.json')
    assert complete['lock']==sha(ROOT/'training_lock.json') and complete['scores']==sha(src/'steps.json')
    seed={'a':231000000,'b':231100000,'c':231200000}[batch]
    assert complete['batch']==batch and complete['arm']==arm and complete['seed_base']==seed
    roster=read(OLD/'inputs/roster.json')['rows']
    steps=read(src/'steps.json'); assert len(steps)==len(roster)
    for i,(r,s) in enumerate(zip(roster,steps,strict=True)):
        assert (r['image'],r['rgb_sha256'],seed+1000*i)==(s['image'],s['rgb'],s['rng'])
    return complete['final'],sha(src/'complete.json')


def fit_vectors(folder,expected,rows,hard):
    feature=folder/'features.pt'
    data=torch.load(feature,map_location='cpu',weights_only=True)
    assert data['images']==[r['image'] for r in rows] and data['adapter']==expected
    assert data['features'].shape==(40,768) and torch.isfinite(data['features']).all()
    proof=read(folder/'ab_fit.json')
    assert proof['adapter']==expected and proof['feature']==sha(feature)
    assert proof['temperature']==score_fit.TAU and proof['questions']==80
    margin=[]
    for row,vec,r in zip(rows,data['features'],proof['per_image'],strict=True):
        assert row['image']==r['image'] and row['pair']==r['pair'] and row['rgb_sha256']==r['rgb']
        vals=hard[row['image']].numpy()@vec.double().numpy()
        diff=vals[::2]-vals[1::2]
        np.testing.assert_allclose(diff,r['margins'],rtol=0,atol=1e-12)
        np.testing.assert_array_equal(diff>0,r['correct'])
        margin.append(diff)
    margin=np.asarray(margin);total=int(np.sum(margin>0))
    loss=np.logaddexp(0.,-margin/score_fit.TAU)
    assert total==proof['success']
    np.testing.assert_allclose(loss.mean(),proof['mean_loss'],rtol=0,atol=1e-12)
    return dict(A=(margin[:,0]>0).astype(float),B=(margin[:,1]>0).astype(float),AB=(margin>0).mean(1),
                mean_margin=margin.mean(1),mean_loss=loss.mean(1))


def fit_summary(rows,arms):
    units=[r['pair'] for r in rows]
    out={'images':len(rows),'levels':{},'contrasts':{},'question_flips':{}}
    for name,ds in arms.items():out['levels'][name]={k:float(v.mean()) for k,v in ds.items()}
    for a,b in FIT_COMP:
        diff={k:v-arms[b][k] for k,v in arms[a].items()}
        tag=a+'-'+b
        out['contrasts'][tag]=score_formal.estimates(diff,units)
        x=np.array([arms[a][k] for k in 'AB']);y=np.array([arms[b][k] for k in 'AB'])
        out['question_flips'][tag]={f'{p}_to_{t}':int(((y==p)&(x==t)).sum()) for p in (0,1) for t in (0,1)}
    return out


def score(batch,mode):
    torch.set_num_threads(1)
    old=OLD if batch=='a' else OLD/'replication'/batch
    folder=ROOT/'batch'/batch
    out=HERE/batch/mode;out.mkdir(exist_ok=True,parents=True)
    proof={};arms={};baseline.COMPARE=COMP
    if mode in ('formal','holdout'):
        obs,meta,index=baseline.prior_outputs(old,mode)
        proof['baseline_summary']=index
        for tag in ('new','strict'):
            e=meta['assets'][tag+'40'] if mode=='formal' else meta['arms'][tag+'40']
            assert e['adapter']==read(old/'models'/tag/'complete.json')['final']
    if mode=='formal':
        panels,assets=score_formal.checked_rows()
    elif mode=='holdout':
        rows=ref.load_rows();bank,ids,hard=ref.text_bank(rows)
        bounds={'176':slice(0,176),'24':slice(176,200),'200':slice(0,200)}
        panels={k:rows[sl] for k,sl in bounds.items()}
    else:
        rows,hard=score_fit.load_rows();panels={'train40':rows}
        oldfit=MARGIN/'batch'/batch/'fit/outputs/new_baseline'
        oldhash=read(old/'models/new/complete.json')['final']
        arms['new40']={'train40':fit_vectors(oldfit,oldhash,rows,hard)}
        proof['baseline_fit']=sha(oldfit/'ab_fit.json')
    for arm in ('rank','joint'):
        expected,train_proof=verify_training(batch,arm,old)
        assets_arm={'adapter':expected,'completion':train_proof};measures={}
        if mode=='formal':
            sub=folder/'formal/outputs'/arm
            assets_arm['official']=score_holdout.check_archive(sub,210)
            score_holdout.check_interface(sub/'complete.json',old/'formal/outputs/new/complete.json')
            record=torch.load(sub/'features.pt',map_location='cpu',weights_only=True)
            assert record['adapter']==expected and record['images']==[r['image'] for r in panels['official']]
            vec=record['features'];assert vec.shape==(210,768) and torch.isfinite(vec).all()
            measures=score_formal.official.measure(vec,panels,assets)
            cross=score_formal.independent_scores(vec,panels,assets)
            for k,ds in measures.items():
                for m,x in ds.items():np.testing.assert_allclose(x,cross[k][m],rtol=0,atol=1e-12)
        elif mode=='holdout':
            ref.ROOT=folder
            vec,p=ref.features(arm,rows)
            assert p['adapter']==expected
            for k,v in p['panels'].items():
                sub=folder/'decode/outputs'/arm/k
                score_holdout.check_interface(sub/'complete.json',old/'decode/outputs/new'/k/'complete.json')
                v['archive']=score_holdout.check_archive(sub,int(k))
            assets_arm['panels']=p['panels']
            measures={k:ref.measure(ids[sl],bank,hard[sl],vec[sl]) for k,sl in bounds.items()}
        else:
            sub=folder/'fit/outputs'/arm
            assets_arm['fit40']=score_holdout.check_archive(sub,40)
            measures['train40']=fit_vectors(sub,expected,rows,hard)
        arms[arm]=measures;proof[arm]=assets_arm
    sums={}
    data=out/'per_image.jsonl.gz'
    with gzip.open(data,'wt') as f:
        for k,rows in panels.items():
            vals={a:d[k] for a,d in arms.items()}
            if mode=='fit':
                sums[k]=fit_summary(rows,vals)
            else:
                vals.update(baseline.controls(rows,obs[k],meta,k))
                sums[k]=baseline.describe(rows,vals,k)
            for i,r in enumerate(rows):
                f.write(json.dumps(dict(panel=k,image=r['image'],rgb=r['rgb_sha256'],pair=r.get('pair'),
                    arms={a:{m:float(x[i]) for m,x in ds.items()} for a,ds in vals.items()}),allow_nan=False)+'\n')
    report=dict(batch=batch,panels=sums,inputs=proof,independent_crosscheck=True,per_image=sha(data),scorer=sha(Path(__file__)))
    (out/'summary.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('batch',choices=list('abc'));p.add_argument('mode',choices=['formal','holdout','fit'])
    a=p.parse_args();score(a.batch,a.mode)
