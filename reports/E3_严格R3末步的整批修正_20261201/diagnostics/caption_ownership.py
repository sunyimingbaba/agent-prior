"""Compare two ranking protocols on the same training-only texts and image features."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[1]
REPORTS=ROOT.parent
PREV=REPORTS/'E3_原24图扩至40图同起点_20261130'
sys.path.insert(0,str(REPORTS/'E3_40图单次先验细节损失/training'))
from evaluate import evaluate


def read(p):
    return json.loads(p.read_bytes())


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def levels(matrix,gold):
    metrics={k:float(hits.mean()) for k,hits in evaluate(matrix,gold).items()}
    return dict(mR=float(np.mean(list(metrics.values()))),**metrics)


def analyze(bank,extra):
    manifest=read(PREV/'inputs/manifest.json')['files']
    for name in ('gallery.npz','rows.json','roster.json'):
        assert sha(PREV/'inputs'/name)==manifest[name]
    info=read(PREV/'inputs/rows.json')
    roster=read(PREV/'inputs/roster.json')['rows']
    assert sha(bank)==read(REPORTS/'E3_先验选答的双向召回对照_20261130/training_signal/replay.json')['bank_npz_sha256']
    with np.load(bank) as b,np.load(PREV/'inputs/gallery.npz') as g:
        frozen=g['sim']
        gold=g['gold']
        ids={n:j for j,n in enumerate(g['visible_ids'])}
        text=b['features'][g['visible_ids']].astype(float)
        row_names=g['images'].tolist()
        np.testing.assert_allclose(g['strict_visual'].astype(float)@text.T,frozen,atol=1e-12,rtol=0)
    assert [r['image'] for r in info]==row_names
    owner,columns=zip(*[(i,ids[t]) for i,r in enumerate(info) for t in r['native_ids'] if t in ids])
    owner=np.array(owner);columns=np.array(columns)
    check=np.zeros_like(gold);check[owner,columns]=True
    assert np.array_equal(check,gold) and np.all(np.bincount(owner)>0)
    official_style=np.arange(len(info))[:,None]==owner[None,:]
    def measure(matrix):
        return {'unique_texts_any_annotated_owner':levels(matrix,gold),
                'visible_caption_occurrences_original_owner':levels(matrix[:,columns],official_style)}
    names=[r['image'] for r in roster]
    indices=[r['gallery_index'] for r in roster]
    paths={}
    for b in 'abc':
        for tag in ('new_baseline','margin'):
            paths[b+'_'+tag]=REPORTS/'E3_40图单次先验细节损失'/'batch'/b/'fit/outputs'/tag/'features.pt'
        for tag in ('rank','joint'):
            paths[b+'_'+tag]=REPORTS/'E3_40图双向排名与细节联合监督'/'batch'/b/'fit/outputs'/tag/'features.pt'
    for tag in ('rank','pair'):
        paths['paired_'+tag]=REPORTS/'E3_20对相反图的单次先验训练_20261201'/'batch/a/fit/outputs'/tag/'features.pt'
    paths.update(extra)
    out={'frozen':measure(frozen),'images':len(info),'visible_token_groups':len(ids),'visible_caption_occurrences':len(owner),
         'unique_owner_links':int(gold.sum()),'groups_shared_by_multiple_images':int((gold.sum(0)>1).sum()),
         'adapters':{},'contrasts':{}}
    for tag,path in paths.items():
        # Every item must be a real project fit export linked to its generating adapter.
        blob=torch.load(path,map_location='cpu',weights_only=True)
        if path.name=='visuals.pt':
            metrics=read(path.parent/'metrics.json')
            assert metrics['visuals_sha256']==sha(path) and blob['gallery_indices']==indices
            weight=blob['weights_digest']
            tensor=blob['visual']
        else:
            assert path.name=='features.pt'
            cp=read(path.parent/'complete.json')
            assert sha(path)==cp['features'] and cp['adapter']==blob['adapter']
            weight=cp['adapter']
            tensor=blob['features']
        vectors=dict(zip(blob['images'],tensor.double().numpy(),strict=True))
        assert set(names)==set(vectors)
        matrix=frozen.copy();matrix[indices]=np.stack([vectors[n] for n in names])@text.T
        source=str(path)
        if path.name=='visuals.pt':
            experiment='strict_full40_owner_20261201' if tag.startswith('owner_') else 'strict_full40_20261201'
            source=f'/private/AGSE_E3_1_rebuild_20261112/{experiment}/evidence/{path.parent.name}/visuals.pt'
        out['adapters'][tag]=dict(source=source,sha256=sha(path),weights=weight,levels=measure(matrix))
    for b in 'abc':
        for a,c in [('margin','new_baseline'),('rank','new_baseline'),('joint','rank')]:
            out['contrasts'][b+'_'+a+'-'+c]={k:out['adapters'][b+'_'+a]['levels'][k]['mR']-out['adapters'][b+'_'+c]['levels'][k]['mR'] for k in out['frozen']}
    out['contrasts']['paired_pair-rank']={k:out['adapters']['paired_pair']['levels'][k]['mR']-out['adapters']['paired_rank']['levels'][k]['mR'] for k in out['frozen']}
    return out


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('bank',type=Path)
    parser.add_argument('--extra',action='append',default=[],help='tag=path/to/fit/features.pt')
    args=parser.parse_args()
    out=analyze(args.bank,{k:Path(v) for k,v in (x.split('=',1) for x in args.extra)})
    (Path(__file__).parent/'caption_ownership.json').write_text(json.dumps(out,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
    for tag,row in out['contrasts'].items():print(tag,*[round(x*100,3) for x in row.values()])
