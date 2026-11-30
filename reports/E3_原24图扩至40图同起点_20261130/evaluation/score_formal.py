"""Reconstruct both directions and fine-grained trials for the sole matched 40-image experiment."""
from collections import defaultdict
import gzip
import json
from pathlib import Path
import sys

import numpy as np
import torch

from score_holdout import check_archive, check_interface, ROOT, HERE, REPORTS, cp_path, completion, read, sha
PREVIOUS = REPORTS/'E3_双收益24图同起点单次生成_20261130/evaluation'
sys.path.insert(0,str(PREVIOUS))
import score_official as official
from recalculate import RECALL, hits


def independent_scores(vec, rows, inputs):
    ids,cols,native,hard=inputs
    qualified=rows['first106']
    lookup=defaultdict(set)
    for i,r in enumerate(rows['official']):
        for c,num in zip(r['captions'],cols[i],strict=True):
            lookup[c].add(num)
    assert len(lookup)==377 and len({next(iter(v)) for v in lookup.values()})==377
    assert all(len(v)==1 for v in lookup.values())
    raw=vec.double().numpy()
    sims=raw@native['native'].double().numpy().T
    mask=np.arange(210)[:,None]==np.repeat(np.arange(210),5)
    matrix=sims[:,cols.flatten()]
    recalls=np.concatenate((hits(matrix,mask),hits(matrix.T,mask.T).reshape(3,210,5).mean(2)))
    whole=dict(zip(RECALL,recalls))
    whole.update(I2T=recalls[:3].mean(0),T2I=recalls[3:].mean(0),mR=recalls.mean(0))
    observations=[]
    ranks=[]
    for row in qualified:
        i=ids[row['rgb_sha256']]
        ds=[]
        for k in 'DE':
            good,bad=hard['maps']['primary'][row['image']][k]
            assert [hard['text'][good],hard['text'][bad]]==row[k]
            axis=(hard['hard'][good].double()-hard['hard'][bad].double()).numpy()
            ds.append(int(raw[i]@axis>0))
        observations.append(ds)
        positive=cols[i];others=np.setdiff1d(positive,positive[:1])
        neg=np.delete(sims[i],np.unique(positive))
        expected=[]
        for j in others:
            above=(neg>sims[i,j]).sum()
            tie=(neg==sims[i,j]).sum()
            expected.append(np.reciprocal(np.arange(1+above,2+above+tie,dtype=float)).mean())
        ranks.append(np.mean(expected))
    d,e=np.asarray(observations).T.astype(float)
    return {'official':whole,'first106':dict(D=d,E=e,DE=(d+e)/2,mrr=np.array(ranks))}


def estimates(metrics, labels):
    groups=list(dict.fromkeys(labels))
    positions=[[i for i,k in enumerate(labels) if g==k] for g in groups]
    draws=np.random.default_rng(20261125).integers(len(groups),size=(20_000,len(groups)))
    summary=official.estimates(metrics,labels)
    for key,vec in metrics.items():
        avg=np.array([vec[ix].mean() for ix in positions])
        ci=np.quantile(avg[draws].mean(axis=1),[.025,.975])
        np.testing.assert_allclose(ci,summary[key]['interval'],atol=1e-12,rtol=0)
    return summary


def checked_rows():
    panels,inputs=official.inputs()
    train=read(ROOT/'inputs/roster.json')['rows']
    assert len(train)==40 and {r['rgb_sha256'] for r in train}.isdisjoint(r['rgb_sha256'] for r in panels['official'])
    return panels,inputs


def reference(panels):
    source=PREVIOUS/'results'
    r0=official.OLD/'matched/evaluation'
    files=[(source/'逐图指标.jsonl.gz',read(source/'complete.json')['files']['逐图指标.jsonl.gz']),
           (r0/'results/逐图指标.jsonl.gz',read(r0/'results/complete.json')['files']['results/逐图指标.jsonl.gz'])]
    records=defaultdict(dict)
    for i,(p,h) in enumerate(files):
        assert sha(p)==h
        with gzip.open(p,'rt') as f:
            for r in map(json.loads,f):
                if r['panel'] not in panels or r['seed']!='a':continue
                if i==1 and (r['arm']!='strict' or r['actual_policy']!='a_R0'):continue
                k=r['arm']+'24' if i==0 else 'R0A'
                records[k,r['panel']][r['rgb']]=r['metrics']
    vals={}
    for a in ('strict24','new24','R0A'):
        vals[a]={}
        for p,rows in panels.items():
            obs=records[a,p]
            ordered=[obs[r['rgb_sha256']] for r in rows]
            assert len(ordered)==len(obs)
            vals[a][p]={k:np.array([o[k] for o in ordered]) for k in ordered[0]}
    return vals,{str(f.relative_to(REPORTS)):h for f,h in files}


def main():
    torch.set_num_threads(1)
    panels,inputs=checked_rows()
    vals,assets=reference(panels)
    for tag in ('strict','new'):
        name=tag+'40'
        folder=ROOT/'formal/outputs'/tag
        feature=folder/'features.pt'
        cp=read(folder/'complete.json')
        check_interface(folder/'complete.json',REPORTS/'E3_训练侧细节覆盖与双收益核查_20261130/formal/outputs/mid/complete.json')
        assert sha(feature)==cp['features'] and completion(tag)['final']==cp['adapter']
        v=torch.load(feature,map_location='cpu',weights_only=True)
        ids=[r['image'] for r in panels['official']]
        assert v['adapter']==cp['adapter'] and v['images']==ids and set(cp['images'])==set(ids)
        assert v['features'].shape==(210,768) and torch.isfinite(v['features']).all()
        scores=official.measure(v['features'],panels,inputs)
        check=independent_scores(v['features'],panels,inputs)
        for p,metrics in scores.items():
            for k,arr in metrics.items():
                np.testing.assert_allclose(arr,check[p][k],atol=1e-12,rtol=0)
        vals[name]=scores
        assets[name]=dict(features=sha(feature),proof=sha(folder/'complete.json'),adapter=cp['adapter'],
                          train40=sha(cp_path(tag)), archive=check_archive(folder,210))
    out=HERE/'formal';out.mkdir(exist_ok=True)
    paired=[('new40','strict40'),('strict40','strict24'),('new40','new24'),('new40','strict24'),
            ('new40','R0A'),('strict40','R0A')]
    comparisons={}
    for p,rows in panels.items():
        labels=[r['image'] if p=='official' else r['pair'] for r in rows]
        section=dict(levels={},contrasts={},question_flips={})
        for arm,values in vals.items():
            section['levels'][arm]={k:float(z.mean()) for k,z in values[p].items()}
        for a,b in paired:
            key=a+'-'+b
            changes={k:z-vals[b][p][k] for k,z in vals[a][p].items()}
            section['contrasts'][key]=estimates(changes,labels)
            if p=='first106':
                newer=np.stack([vals[a][p][k] for k in 'DE'])
                older=np.stack([vals[b][p][k] for k in 'DE'])
                section['question_flips'][key]={f'{f}_to_{t}':int(((older==f)&(newer==t)).sum()) for f in [0,1] for t in [0,1]}
        comparisons[p]=section
    data=out/'per_image.jsonl.gz'
    with gzip.open(data,'wt') as f:
        for p,rows in panels.items():
            for i,r in enumerate(rows):
                f.write(json.dumps(dict(panel=p,image=r['image'],rgb=r['rgb_sha256'],
                    arms={a:{k:float(z[i]) for k,z in ds[p].items()} for a,ds in vals.items()}))+'\n')
    (out/'summary.json').write_text(json.dumps(dict(panels=comparisons,assets=assets,per_image=sha(data),
        two_implementations=True,scorer=sha(Path(__file__)),images=210,fine_images=106,fine_questions=212),
        indent=2)+'\n')


if __name__=='__main__':
    main()
