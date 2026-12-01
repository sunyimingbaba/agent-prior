"""One matched pilot on opposite natural pairs. The sole promotion decision uses the 200-image gallery."""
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
PREVIOUS=REPORTS/'E3_40图双向排名与细节联合监督'
sys.path.insert(0,str(PREVIOUS/'evaluation'))
import score_joint as shared

read,sha=shared.read,shared.sha
ref=shared.ref
BASELINE=shared.OLD
DRAW='a'
EPS=1e-12


def dump(p,value):
    p.write_text(json.dumps(value,indent=2,ensure_ascii=False,allow_nan=False)+'\n')


def training_certificate(arm):
    p=ROOT/'batches'/DRAW/'models'/arm/'complete.json'
    cp=read(p)
    base=read(BASELINE/'models/strict/complete.json')
    assert cp['initial']==base['initial'] and cp['train']==base['train']
    assert cp['steps']==20 and cp['scores']==sha(p.parent/'steps.json')
    assert cp['lock']==sha(ROOT/'training_lock.json')
    assert (cp['images'],cp['batch'],cp['arm'],cp['seed_base'])==(40,'a',arm,231000000)
    assert cp['pairs']==sha(ROOT/'inputs/pairs.json')
    roster=read(BASELINE/'inputs/roster.json')['rows']
    groups=defaultdict(list)
    for i,r in enumerate(roster):
        groups[r['pair']].append((r['side'],i,r))
    records=read(p.parent/'steps.json')
    assert len(groups)==len(records)==20
    for j,((pair,ix),step) in enumerate(zip(groups.items(),records,strict=True)):
        assert step['step']==j+1 and step['pair']==pair
        assert [v[0] for v in sorted(ix)]==[0,1]
        for (side,i,r),item in zip(sorted(ix),step['members'],strict=True):
            assert (i,side,231000000+1000*i,r['image'],r['rgb_sha256'])==(
                item['index'],item['side'],item['rng'],item['image'],item['rgb'])
    return cp['final'],sha(p)


def load_vectors(arm,panel,expected):
    output=ROOT/'batch'/DRAW
    if panel=='train40':
        folder=output/'fit/outputs'/arm
    else:folder=output/'decode/outputs'/arm/panel
    n=40 if panel=='train40' else int(panel)
    cp=read(folder/'complete.json')
    file=folder/'features.pt'
    rec=torch.load(file,map_location='cpu',weights_only=True)
    assert sha(file)==cp['features'] and cp['adapter']==rec['adapter']==expected
    assert rec['features'].shape==(n,768) and torch.isfinite(rec['features']).all()
    assert set(rec['images'])==set(cp['images']) and len(set(rec['images']))==n
    archive=shared.score_holdout.check_archive(folder,n)
    return rec,dict(features=sha(file),complete=sha(folder/'complete.json'),archive=archive)


def paired_fit(rows,hard,records):
    groups=defaultdict(list)
    for i,r in enumerate(rows):groups[r['pair']].append(i)
    assert len(groups)==20
    detail=[]
    measures=defaultdict(list)
    levels=defaultdict(lambda: defaultdict(list))
    for pair,idx in groups.items():
        ix=sorted(idx,key=lambda i:rows[i]['side'])
        assert [rows[i]['side'] for i in ix]==[0,1]
        r0,r1=[rows[i] for i in ix]
        for letter in 'AB':
            assert r0[letter]==list(reversed(r1[letter]))
        torch.testing.assert_close(hard[r0['image']].reshape(2,2,-1),hard[r1['image']].reshape(2,2,-1).flip(1),rtol=0,atol=0)
        data={}
        for a in ('rank','pair'):
            x=records[a][ix]
            signs=x>0
            both=signs.all(axis=0)
            levels[a]['both_images_right_A'].append(int(both[0]))
            levels[a]['both_images_right_B'].append(int(both[1]))
            levels[a]['both_images_right_per_wording'].append(float(both.mean()))
            levels[a]['both_images_right_both_wordings'].append(int(both.all()))
            levels[a]['sum_of_two_margins_positive'].append(float((x.sum(axis=0)>0).mean()))
            data[a]=dict(margins=x.tolist(),both_images_right=both.tolist(),all_four_right=bool(both.all()))
        x,y=(records[a][ix] for a in ('pair','rank'))
        delta=x-y
        both=(delta>EPS).all(axis=0)
        measures['both_margins_increased'].append(float(both.mean()))
        measures['both_margins_increased_both_wordings'].append(int(both.all()))
        one=(((delta>EPS).sum(axis=0))==1)
        measures['only_one_margin_increased'].append(float(one.mean()))
        detail.append(dict(pair=pair,images=[r0['image'],r1['image']],arms=data,margin_difference=delta.tolist(),
                           both_margins_increased=both.tolist()))
    for k,val in levels['pair'].items():
        measures[k]=np.asarray(val)-np.asarray(levels['rank'][k])
    ids=list(groups)
    deltas={k:np.asarray(v) for k,v in measures.items()}
    estimates=shared.score_formal.estimates(deltas,ids)
    return dict(pairs=20,pair_wordings=40,levels={a:{k:float(np.mean(v)) for k,v in ds.items()}
                 for a,ds in levels.items()},metrics=estimates,detail=detail)


def paired_holdout(rows,vals):
    groups=defaultdict(list)
    for i,r in enumerate(rows):groups[r['pair']].append(i)
    ix=np.array(list(groups.values()))
    assert ix.shape==(100,2)
    for i,j in ix:
        assert all(rows[i][k][::-1]==rows[j][k] for k in 'DE')
    complete={};data={}
    for arm,ds in vals.items():
        a=np.column_stack((ds['D'],ds['E'])).astype(bool)[ix]
        simultaneous=a.all(axis=1)
        data[arm]=simultaneous
        complete[arm]=dict(D=int(simultaneous[:,0].sum()),E=int(simultaneous[:,1].sum()),
               total_pair_wordings=int(simultaneous.sum()),all_four_questions=int(simultaneous.all(1).sum()))
    contrasts={}
    for arm in ('rank','strict40'):
        ds=data['pair'].astype(float)-data[arm].astype(float)
        contrasts['pair-'+arm]=dict(
             common_correctness=shared.score_formal.estimates({'both_by_wording':ds.mean(1)},list(groups)),
             gained=int((ds>0).sum()),lost=int((ds<0).sum()))
    return dict(pairs=len(groups),pair_wordings=2*len(groups),simultaneously_correct=complete,contrasts=contrasts,
       per_pair=[dict(pair=pair,images=[rows[i]['image'] for i in groups[pair]],
                      both_correct={arm:details[j].tolist() for arm,details in data.items()})
                 for j,pair in enumerate(groups)])


def fit(arms,inputs):
    rows,hard=shared.score_fit.load_rows()
    ids=[r['image'] for r in rows]
    margins={};metrics={}
    for a,(expected,_) in arms.items():
        v,proof=load_vectors(a,'train40',expected)
        inputs[a]['train40']=proof
        assert v['images']==ids
        vec=v['features'].double().numpy()
        hard_array=np.stack([hard[name].numpy() for name in ids])
        score=np.einsum('ik,ihk->ih',vec,hard_array)
        x=score[:,::2]-score[:,1::2]
        alt=np.sum((hard_array[:,::2]-hard_array[:,1::2])*vec[:,None,:],axis=-1)
        np.testing.assert_allclose(x,alt,rtol=0,atol=1e-12)
        margins[a]=x
        loss=np.logaddexp(0.,-x/shared.score_fit.TAU)
        output=ROOT/'batch'/DRAW/'fit/outputs'/a
        ab=dict(adapter=expected,feature=proof['features'],temperature=shared.score_fit.TAU,questions=80,
                success=int((x>0).sum()),mean_margin=float(x.mean()),mean_loss=float(loss.mean()),
                per_image=[dict(image=r['image'],rgb=r['rgb_sha256'],pair=r['pair'],margins=x[i].tolist(),
                                correct=(x[i]>0).tolist(),losses=loss[i].tolist()) for i,r in enumerate(rows)])
        dump(output/'ab_fit.json',ab)
        metrics[a]=shared.fit_vectors(output,expected,rows,hard)
    shared.FIT_COMP=[('pair','rank')]
    return shared.fit_summary(rows,metrics),paired_fit(rows,hard,margins)


def main():
    torch.set_num_threads(1)
    manifest=read(BASELINE/'inputs/manifest.json')
    trainfile=BASELINE/'inputs/roster.json'
    assert sha(trainfile)==manifest['files']['roster.json']
    arms={a:training_certificate(a) for a in ('pair','rank')}
    assert arms['pair'][0]!=arms['rank'][0]
    inputs={a:dict(weights=v[0],training=v[1]) for a,v in arms.items()}
    rows=ref.load_rows()
    bank,ids,text=ref.text_bank(rows)
    bounds={'176':slice(0,176),'24':slice(176,200),'200':slice(0,200)}
    vals={p:{} for p in bounds}
    lookup={r['rgb_sha256'] for r in rows}
    train=read(trainfile)['rows']
    assert lookup.isdisjoint(r['rgb_sha256'] for r in train)
    obs,meta,h=shared.baseline.prior_outputs(BASELINE,'holdout')
    assert read(BASELINE/'models/strict/complete.json')['final']==meta['arms']['strict40']['adapter']
    nameplate=[('pair','rank'),('pair','strict40'),('rank','strict40')]
    for a,(expected,_) in arms.items():
        blocks=[];start=0
        for panel in ('110','66','24'):
            rec,proof=load_vectors(a,panel,expected)
            inputs[a][panel]=proof
            assert rec['images']==[r['image'] for r in rows[start:start+int(panel)]]
            blocks.append(rec['features'])
            start+=int(panel)
        allvec=torch.cat(blocks)
        for p,part in bounds.items():
            vals[p][a]=ref.measure(ids[part],bank,text[part],allvec[part])
    results={};gate={}
    raw=HERE/'per_image.jsonl.gz'
    with gzip.open(raw,'wt',encoding='utf-8') as f:
        for p,sl in bounds.items():
            subset=rows[sl]
            old=shared.baseline.controls(subset,obs[p],meta,p)
            vals[p]['strict40']=old['strict40']
            ref.CONTRASTS=nameplate
            results[p]=ref.compare(subset,vals[p])
            for i,r in enumerate(subset):
                line=dict(panel=p,image=r['image'],rgb=r['rgb_sha256'],pair=r['pair'],arms={})
                for a,ms in vals[p].items():
                    line['arms'][a]={k:float(v[i]) for k,v in ms.items()}
                f.write(json.dumps(line,allow_nan=False)+'\n')
    for a in ('rank','strict40'):
        contrast=results['200']['contrasts']['pair-'+a]
        flips=results['200']['question_flips']['pair-'+a]['DE']
        correct=flips['0_to_1']-flips['1_to_0']
        assert abs(correct/400-contrast['DE']['mean'])<EPS
        gate[a]=dict(mR_increased=bool(contrast['mR']['mean']>EPS),detail_preserved=bool(correct>=0),
                     mR_difference=contrast['mR']['mean'],net_correct=correct)
    flips_by_image={}
    for other in ('rank','strict40'):
        changed=[]
        for i,r in enumerate(rows):
            gained=[k for k in 'DE' if vals['200'][other][k][i]<vals['200']['pair'][k][i]]
            lost=[k for k in 'DE' if vals['200'][other][k][i]>vals['200']['pair'][k][i]]
            if gained or lost:
                changed.append(dict(image=r['image'],rgb=r['rgb_sha256'],pair=r['pair'],attribute=r['attribute'],
                                    wrong_to_right=gained,right_to_wrong=lost))
        key='pair-'+other
        q=results['200']['question_flips'][key]['DE']
        assert sum(len(x['wrong_to_right']) for x in changed)==q['0_to_1']
        assert sum(len(x['right_to_wrong']) for x in changed)==q['1_to_0']
        flips_by_image[key]=dict(changes=changed,unchanged_images=len(rows)-len(changed),tallies=q)
    dump(HERE/'detail_changes.json',flips_by_image)
    dump(HERE/'per_pair_holdout.json',paired_holdout(rows,vals['200']))
    train_summary,pairs=fit(arms,inputs)
    dump(HERE/'per_pair_train.json',pairs)
    summary=dict(inputs=inputs,baseline=h,panels=results,train40=train_summary,
                 detail_changes=sha(HERE/'detail_changes.json'),holdout_pair_archive=sha(HERE/'per_pair_holdout.json'),train_pair_archive=sha(HERE/'per_pair_train.json'),per_image=sha(raw),score_script=sha(Path(__file__)))
    dump(HERE/'summary.json',summary)
    dump(HERE/'decision.json',dict(criteria=gate,
        pass_to_formal=all(v['mR_increased'] and v['detail_preserved'] for v in gate.values()),
        protocol=sha(ROOT/'实验口径.md'),score=sha(HERE/'summary.json'),tolerance=EPS))


if __name__=='__main__':main()
