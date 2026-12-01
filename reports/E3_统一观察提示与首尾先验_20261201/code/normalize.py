"""Calibrate CUP similarities against an independent, frozen training reference bank."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT.parent
ARCHIVE = REPORTS/'E3_原24图扩至40图同起点_20261130'
PRIOR = REPORTS/'E3_严格R3末步的整批修正_20261201'
sys.path.insert(0,str(REPORTS/'E3_40图双向排名与细节联合监督/evaluation'))
import score_joint as shared

ref = shared.ref
read,sha = shared.read,shared.sha
N = 10
STRENGTHS = (0.,.25,.5,1.)
RECALL = (1,5,10)
NORMALIZATION_PLAN = ROOT/'近邻归一化口径.md'


def frozen_basis(native):
    train,labels=shared.score_fit.load_rows()
    ids=np.array([r['gallery_index'] for r in train])
    archive=ARCHIVE/'inputs/gallery.npz'
    source=read(ARCHIVE/'inputs/manifest.json')
    assert sha(archive)==source['files']['gallery.npz']
    with np.load(archive) as b:
        ids_by_row=b['images'].tolist()
        assert all(ids_by_row[i]==r['image'] for i,r in zip(ids,train,strict=True))
        visual=b['strict_visual'].astype(np.float64)
        unique=native[b['visible_ids']]
        is_reference=np.ones(len(visual),dtype=bool)
        is_reference[ids]=False
        eligible_text=~b['gold'][ids].any(0)
    actual=PRIOR/'evidence/start/visuals.pt'
    assert sha(actual)==read(actual.parent/'metrics.json')['visuals_sha256']
    current=torch.load(actual,map_location='cpu',weights_only=True)
    assert current['images']==[r['image'] for r in train]
    visual[ids]=current['visual'].double().numpy()
    training_detail=torch.stack([labels[r['image']] for r in train]).numpy()
    occurrence=read(PRIOR/'ownership/inputs/visible_occurrences.json')
    assert occurrence['gallery']==sha(archive)
    captions=unique[occurrence['columns']]
    owners=np.array(occurrence['owners'])
    assert (len(visual),len(captions),is_reference.sum())==(216,656,176)
    hold={r['rgb_sha256'] for r in ref.load_rows()}
    original=read(ARCHIVE/'inputs/rows.json')
    assert hold.isdisjoint(r['rgb_sha256'] for r in original)
    proof=dict(gallery=sha(archive),visual=sha(actual),reference_images=int(is_reference.sum()),
               reference_texts=int(eligible_text.sum()),train_images=len(ids),top_k=N,
               occurrence=sha(PRIOR/'ownership/inputs/visible_occurrences.json'),protocol=sha(NORMALIZATION_PLAN))
    return dict(train=train,indices=ids,visual=visual,captions=captions,owners=owners,detail=training_detail,
                vref=visual[is_reference],tref=unique[eligible_text],proof=proof,
                train_gallery=original)


def mean_topk(scores):
    return np.partition(scores,scores.shape[-1]-N,axis=-1)[...,-N:].mean(-1)


def measure(visual,captions,owners,detail,detail_idx,reference,alpha):
    gallery=visual@captions.T
    if alpha:
        gallery-=alpha*mean_topk(visual@reference['tref'].T)[:,None]
        gallery-=alpha*mean_topk(captions@reference['vref'].T)[None,:]
    gold = np.arange(len(visual))[:,None]==owners[None,:]
    i2t,t2i = ref.recalls(gallery,gold),ref.recalls(gallery.T,gold.T)
    per_image={f'I2T_R{k}':i2t[k] for k in RECALL}
    per_image.update({f'T2I_R{k}':np.bincount(owners,weights=t2i[k])/np.bincount(owners) for k in RECALL})
    visual_at_detail=visual[detail_idx]
    scores=np.einsum('nwd,nd->nw',detail,visual_at_detail)
    if alpha:
        scores-=alpha*mean_topk(detail@reference['vref'].T)
    correct=scores[:,::2]>scores[:,1::2]
    per_image['mR']=np.stack(tuple(per_image.values())).mean(0)
    return per_image,correct


def fit(data):
    trials={}
    indices=data['indices']
    for alpha in STRENGTHS:
        retrieval,correct=measure(data['visual'],data['captions'],data['owners'],data['detail'],indices,data,alpha)
        groups=[r['pair'] for r in data['train']]
        ix=[[i for i,g in enumerate(groups) if g==p] for p in dict.fromkeys(groups)]
        trials[alpha]=dict(mR=float(retrieval['mR'][indices].mean()), ab=int(correct.sum()),
                           simultaneous=int(correct[ix].all(1).sum()),
                           recalls={k:float(v[indices].mean()) for k,v in retrieval.items() if k!='mR'})
    start=trials[0.]
    rank=max(trials,key=lambda a: (round(trials[a]['mR'],12),-a))
    acceptable=[a for a,z in trials.items() if z['ab']>=start['ab'] and z['simultaneous']>=start['simultaneous']]
    joint=max(acceptable,key=lambda a: (round(trials[a]['mR'],12),-a))
    return {'trials':trials,'rank':rank,'joint':joint,'inputs':data['proof'],'code':sha(Path(__file__))}


def book_held(data, fit_obj, native, rows, ids, detail):
    holdout={}
    captions=native[ids.reshape(-1)]
    boundary={'176':slice(0,176),'24':slice(176,200),'200':slice(0,200)}
    ref.ROOT=ARCHIVE
    for policy in ('strict','new'):
        feature,proof=ref.features(policy,rows)
        holdout[policy]={}
        for panel,sl in boundary.items():
            n=len(rows[sl]);names=['raw','rank','joint']
            conditions=[0.,fit_obj['rank'],fit_obj['joint']]
            values={}
            for label,alpha in zip(names,conditions,strict=True):
                m,c=measure(feature[sl].double().numpy(),captions.reshape(200,5,-1)[sl].reshape(n*5,-1),
                            np.arange(n).repeat(5),detail[sl],np.arange(n),data,alpha)
                m.update({k:c[:,j].astype(float) for j,k in enumerate('DEFG')})
                m.update(DE=c[:,:2].mean(1),FG=c[:,2:].mean(1))
                values[label]=m
            raw=ref.measure(ids[sl],torch.from_numpy(native),torch.from_numpy(detail[sl]),feature[sl])
            for k,v in values['raw'].items():
                np.testing.assert_allclose(raw[k],v,atol=1e-12,rtol=0)
            ref.CONTRASTS=[('rank','raw'),('joint','raw'),('joint','rank')]
            holdout[policy][panel]=ref.compare(rows[sl],values)
            holdout[policy][panel]['provenance']=proof
    return holdout


def archived_formal(data, cfg):
    rows,assets=shared.score_formal.checked_rows()
    idx,cols,native,hard=assets
    official,fine=rows['official'],rows['first106']
    assert {r['rgb_sha256'] for r in official}.isdisjoint(r['rgb_sha256'] for r in data['train_gallery'])
    captions=native['native'][cols.flatten()].double().numpy()
    evidence={}
    detail=np.stack([hard['hard'][
        [p for k in 'DE' for p in hard['maps']['primary'][r['image']][k]]].double().numpy() for r in fine])
    di=np.array([idx[r['rgb_sha256']] for r in fine])
    samples={}
    for seed in 'abc':
        source=ARCHIVE if seed=='a' else ARCHIVE/'replication'/seed
        samples[seed]={}
        evidence[seed]={}
        for policy in ('strict','new'):
            prefix=source/'formal/outputs'/policy
            p=prefix/'features.pt'
            cp=read(prefix/'complete.json')
            assert sha(p)==cp['features']
            v=torch.load(p,weights_only=True,map_location='cpu')
            assert v['images']==[r['image'] for r in official] and v['adapter']==cp['adapter']
            evidence[seed][policy]=dict(adapter=cp['adapter'],features=sha(p))
            raw=shared.score_formal.independent_scores(v['features'],rows,assets)
            for key,alpha in [('raw',0.),('rank',cfg['rank']),('joint',cfg['joint'])]:
                m,c=measure(v['features'].double().numpy(),captions,np.arange(210).repeat(5),detail,di,data,alpha)
                if not alpha:
                    np.testing.assert_allclose(m['mR'],raw['official']['mR'],atol=1e-12,rtol=0)
                    np.testing.assert_array_equal(c[:,0],raw['first106']['D'])
                    np.testing.assert_array_equal(c[:,1],raw['first106']['E'])
                samples[seed][policy+'_'+key]=(m,c)
    combinations=[('strict_joint','strict_raw'),('new_joint','new_raw'),('new_joint','strict_joint'),
                  ('new_rank','strict_rank'),('new_joint','strict_raw'),('strict_joint','strict_rank')]
    result={}
    unit=[[i] for i in range(len(official))]
    group=[r['pair'] for r in fine]
    pairs=[[i for i,p in enumerate(group) if p==pair] for pair in dict.fromkeys(group)]
    def interval(values,groups):
        per_group=np.asarray(values)[np.asarray(groups)].mean(1)
        draw=np.random.default_rng(20261125).integers(len(groups),size=(20_000,len(groups)))
        return [float(x) for x in np.quantile(per_group[draw].mean(1),[.025,.975])]
    cases={seed:samples[seed] for seed in 'abc'}
    cases['mean']={k:({m:np.mean([samples[s][k][0][m] for s in 'abc'],axis=0) for m in v[0]},
                      np.mean([samples[s][k][1].astype(float) for s in 'abc'],axis=0)) for k,v in samples['a'].items()}
    for seed,z in cases.items():
        levels={k:dict(**{q:float(x.mean()) for q,x in row.items()},DE=float(c.mean()),correct=float(c.sum()))
                for k,(row,c) in z.items()}
        diffs={}
        for a,b in combinations:
            r=z[a][0]['mR']-z[b][0]['mR'];d=z[a][1].astype(float)-z[b][1].astype(float)
            diffs[a+'-'+b]=dict(mR=float(r.mean()),mR_ci=interval(r,unit),DE=float(d.mean()),DE_ci=interval(d.mean(1),pairs))
        result[seed]=dict(levels=levels,contrasts=diffs)
    return dict(batches=result,inputs=evidence)


def save(file, value):
    (ROOT/file).write_text(json.dumps(value,ensure_ascii=False,allow_nan=False,indent=2)+'\n')


def main():
    p=argparse.ArgumentParser()
    p.add_argument('stage',choices=['fit','holdout','official'])
    args=p.parse_args()
    torch.set_num_threads(1)
    native_file=ref.CANONICAL/'features.pt'
    assert sha(native_file)==read(ref.CANONICAL/'index.json')['sha256']
    native=torch.load(native_file,weights_only=True,map_location='cpu')['features'].double().numpy()
    data=frozen_basis(native)
    if args.stage=='fit':
        result=fit(data)
        save('归一化训练选择.json',result)
        print(json.dumps(result,indent=2))
    else:
        cfg=read(ROOT/'归一化训练选择.json')
        assert cfg['inputs']==data['proof'] and cfg['code']==sha(Path(__file__)) and cfg['joint']>0.
        if args.stage=='holdout':
            rows=ref.load_rows()
            bank,ids,detail=ref.text_bank(rows)
            assert np.array_equal(bank.double().numpy(),native)
            result=book_held(data,cfg,native,rows,ids,detail.double().numpy())
            save('归一化留出.json',result)
            for k,v in result.items():
                print(k,json.dumps(v['200']['levels']))
        else:
            stage=read(ROOT/'归一化留出.json')['strict']['200']['contrasts']['joint-raw']
            assert stage['mR']['mean']>1e-12 and stage['DE']['mean']>=-1e-12
            result=archived_formal(data,cfg)
            save('归一化正式.json',result)
            print(json.dumps(result['batches']['mean']['levels'],indent=2))


if __name__=='__main__':
    main()
