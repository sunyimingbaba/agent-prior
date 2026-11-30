"""Score the single fixed auxiliary-loss model against both frozen controls for one training batch."""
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
OLD=ROOT.parent/'E3_原24图扩至40图同起点_20261130'
sys.path.insert(0,str(OLD/'replication/evaluation'))
from pool import load as prior_outputs, summarize
from score_batch import score_formal, score_holdout

sha,read=score_holdout.sha,score_holdout.read
ref=score_holdout.ref
COMPARE=[('margin','strict40'),('margin','new40'),('new40','strict40')]


def controls(rows,old,prior_summary,panel_id):
    assert [r['rgb_sha256'] for r in rows]==[r['rgb'] for r in old]
    assert [r['image'] for r in rows]==[r['image'] for r in old]
    numeric={}
    for arm in ('strict40','new40'):
        numeric[arm]={k:np.array([r['arms'][arm][k] for r in old]) for k in old[0]['arms'][arm]}
        for k,v in numeric[arm].items():
            np.testing.assert_allclose(v.mean(),prior_summary['panels'][panel_id]['levels'][arm][k],atol=1e-12,rtol=0)
    return numeric


def describe(rows,vals,panel):
    if panel not in ('official','first106'):
        ref.CONTRASTS=COMPARE
        return ref.compare(rows,vals)
    ids=[r['image'] if panel=='official' else r['pair'] for r in rows]
    out={'images':len(rows),'bootstrap_units':len(set(ids)),'levels':{},'contrasts':{},'question_flips':{}}
    for a,ds in vals.items():
        out['levels'][a]={k:float(v.mean()) for k,v in ds.items()}
    for newer,older in COMPARE:
        tag=newer+'-'+older
        diffs={k:y-vals[older][k] for k,y in vals[newer].items()}
        out['contrasts'][tag]=score_formal.estimates(diffs,ids)
        if panel=='first106':
            old=np.array([vals[older][k] for k in 'DE'])
            new=np.array([vals[newer][k] for k in 'DE'])
            out['question_flips'][tag]={f'{a}_to_{b}':int(((old==a)&(new==b)).sum()) for a in (0,1) for b in (0,1)}
    return out


def score(batch,mode):
    torch.set_num_threads(1)
    previous=OLD if batch=='a' else OLD/'replication'/batch
    folder=ROOT/'batch'/batch
    training=ROOT/'batches'/batch/'models/margin'
    cp=read(training/'complete.json')
    lock=read(ROOT/'training_lock.json')
    old_lock=read(previous/'training_lock.json')
    batch_seed={'a':231000000,'b':231100000,'c':231200000}[batch]
    assert cp['seed_base']==old_lock['seed_base']==batch_seed
    assert cp['initial']==old_lock['adapter']
    assert cp['lock']==sha(ROOT/'training_lock.json') and cp['steps']==40 and cp['scores']==sha(training/'steps.json')
    assert cp['train']==sha(OLD/'inputs/roster.json')
    steps=read(training/'steps.json')
    original=read(OLD/'inputs/roster.json')['rows']
    assert len(steps)==40
    for i, (s,r) in enumerate(zip(steps,original,strict=True)):
        assert(s['image'],s['rgb'],s['rng'])==(r['image'],r['rgb_sha256'],batch_seed+1000*i)
    bypanel,prior,index=prior_outputs(previous,mode)
    for tag in ('strict','new'):
        record=read(previous/'models'/tag/'complete.json')
        assert record['initial']==cp['initial'] and record['train']==cp['train']
        entry=prior['assets'][tag+'40'] if mode=='formal' else prior['arms'][tag+'40']
        assert entry['adapter']==record['final']
    out=HERE/batch/mode
    out.mkdir(parents=True,exist_ok=True)
    proofs={'baseline_summary':index,'train_completion':sha(training/'complete.json'),'training_lock':cp['lock'],'adapter':cp['final']}
    if mode=='holdout':
        rows=ref.load_rows()
        bank,ids,hard=ref.text_bank(rows)
        ref.ROOT=folder
        vec,provenance=ref.features('margin',rows)
        assert provenance['adapter']==cp['final']
        for k in ('110','66','24'):
            p=folder/'decode/outputs/margin'/k
            score_holdout.check_interface(p/'complete.json',previous/'decode/outputs/new'/k/'complete.json')
            provenance['panels'][k]['archive']=score_holdout.check_archive(p,int(k))
        proofs['holdout']=provenance
        bounds={'176':slice(0,176),'24':slice(176,200),'200':slice(0,200)}
        panels={k:rows[part] for k,part in bounds.items()}
        measures={k:ref.measure(ids[part],bank,hard[part],vec[part]) for k,part in bounds.items()}
    else:
        p=folder/'formal/outputs/margin'
        meta=read(p/'complete.json')
        record=torch.load(p/'features.pt',weights_only=True,map_location='cpu')
        assert cp['final']==meta['adapter']==record['adapter']
        assert sha(p/'features.pt')==meta['features']
        score_holdout.check_interface(p/'complete.json',previous/'formal/outputs/new/complete.json')
        proofs['official']=score_holdout.check_archive(p,210)
        panels,assets=score_formal.checked_rows()
        expected=[r['image'] for r in panels['official']]
        assert record['images']==expected and set(meta['images'])==set(expected)
        vec=record['features'];assert vec.shape==(210,768) and torch.isfinite(vec).all()
        measures=score_formal.official.measure(vec,panels,assets)
        cross=score_formal.independent_scores(vec,panels,assets)
        for k,ds in measures.items():
            for m,v in ds.items():
                np.testing.assert_allclose(v,cross[k][m],rtol=0,atol=1e-12)
    summaries={}
    data=out/'per_image.jsonl.gz'
    with gzip.open(data,'wt') as f:
        for k,rows in panels.items():
            vals=controls(rows,bypanel[k],prior,k);vals['margin']=measures[k]
            summaries[k]=describe(rows,vals,k)
            for i,r in enumerate(rows):
                item=dict(panel=k,image=r['image'],rgb=r['rgb_sha256'],pair=r.get('pair'),
                          arms={a:{m:float(x[i]) for m,x in ds.items()} for a,ds in vals.items()})
                f.write(json.dumps(item,allow_nan=False)+'\n')
    summary=dict(batch=batch,panels=summaries,inputs=proofs,primary_and_independent_scores_verified=True,
                 per_image_hash=sha(data),scorer_hash=sha(Path(__file__)))
    (out/'summary.json').write_text(json.dumps(summary,allow_nan=False,indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('batch',choices=list('abc'));p.add_argument('panel',choices=['holdout','formal'])
    a=p.parse_args();score(a.batch,a.panel)
