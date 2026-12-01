"""Score both frozen first-action policies on matched held-out rows and natural image pairs."""
import gzip
import json
from pathlib import Path
import sys

import numpy as np
import torch

HERE=Path(__file__).resolve().parent
HOLD=HERE.parent
STAGE=HERE.parents[3]
sys.path.insert(0,str(STAGE/'evaluation'))
import score_fullstep as prior

read,sha,write=prior.read,prior.sha,prior.write


def main():
    torch.set_num_threads(1)
    ref=prior.ref
    ref.CONTRASTS=prior.CONTRASTS
    frozen=read(HOLD/'frozen.json')
    assert sha(HOLD/'frozen.pt')==frozen['tensors'] and sha(HOLD/'事前协议.md')==frozen['protocol']
    bound=read(HERE/'input_verification.json')
    assert bound['frozen_pt']==frozen['tensors'] and bound['frozen_json']==sha(HOLD/'frozen.json')
    assert bound['adapter']==frozen['adapter'] and bound['unique_images']==200 and bound['new_image_decodes']==400
    rows=ref.load_rows()
    assert {r['rgb_sha256'] for r in rows}.isdisjoint(r['rgb'] for r in frozen['sources'])
    bank,ids,detail=ref.text_bank(rows)
    source,meta,baseline_digest=prior.shared.baseline.prior_outputs(prior.shared.OLD,'holdout')
    assert meta['arms']['strict40']['adapter']==frozen['adapter']
    values={p:{'strict40':prior.shared.baseline.controls(rows[sl],source[p],meta,p)['strict40']} for p,sl in prior.BOUNDS.items()}
    for arm in ('rank','joint'):
        blocks=[];first=0
        for panel in ('110','66','24'):
            d=HERE/'assets'/arm/panel
            cp=read(d/'complete.json')
            f=d/'features.pt';assert sha(f)==cp['features']==bound['arms'][arm][panel]['features_sha256']
            x=torch.load(f,weights_only=True,map_location='cpu')
            expected=[r['image'] for r in rows[first:first+int(panel)]]
            assert x['images']==expected and set(expected)==set(cp['images'])
            assert x['adapter']==cp['adapter']==frozen['adapter']
            assert x['features'].shape==(int(panel),768) and torch.isfinite(x['features']).all()
            blocks.append(x['features']);first+=int(panel)
        assert first==200
        z=torch.cat(blocks)
        for p,s in prior.BOUNDS.items():values[p][arm]=ref.measure(ids[s],bank,detail[s],z[s])
    summary={p:ref.compare(rows[sl],values[p]) for p,sl in prior.BOUNDS.items()}
    changes={};gates={}
    for arm,other in prior.CONTRASTS:
        key=arm+'-'+other
        changed=[]
        for i,r in enumerate(rows):
            ds={k:int(values['200'][arm][k][i])-int(values['200'][other][k][i]) for k in 'DE'}
            if any(ds.values()):
                changed.append(dict(image=r['image'],pair=r['pair'],rgb=r['rgb_sha256'],wrong_to_right=[k for k,d in ds.items() if d>0],
                                    right_to_wrong=[k for k,d in ds.items() if d<0]))
        changes[key]=changed
        fi=summary['200']['question_flips'][key]['DE']
        gained,lost=fi['0_to_1'],fi['1_to_0']
        assert gained==sum(len(r['wrong_to_right']) for r in changed) and lost==sum(len(r['right_to_wrong']) for r in changed)
        co=summary['200']['contrasts'][key]
        gates[key]=dict(mR=co['mR'],DE=co['DE'],wrong_to_right=gained,right_to_wrong=lost,net_correct=gained-lost)
    raw=HERE/'per_image.jsonl.gz'
    with gzip.GzipFile(filename=str(raw),mode='wb',mtime=0) as out:
        for p,s in prior.BOUNDS.items():
            for i,r in enumerate(rows[s]):
                arms={a:{k:float(xs[i]) for k,xs in ds.items()} for a,ds in values[p].items()}
                line=dict(panel=p,image=r['image'],rgb=r['rgb_sha256'],pair=r['pair'],arms=arms)
                out.write((json.dumps(line,allow_nan=False)+'\n').encode())
    write(HERE/'detail_changes.json',changes)
    write(HERE/'summary.json',dict(panels=summary,contrasts=gates,per_image=sha(raw),
         baseline_summary=baseline_digest,inputs=sha(HERE/'input_verification.json'),detail_changes=sha(HERE/'detail_changes.json'),
         scorer=sha(Path(__file__)),bootstrap=dict(unit='natural image pair',replicates=20000,seed=20261125,fixed_gallery=True)))
    main=gates['joint-strict40']
    passed=bool(main['mR']['mean']>1e-12 and main['net_correct']>=0)
    write(HERE/'decision.json',dict(pass_to_formal=passed,criterion=main,ablation=gates['joint-rank'],
         formal_new_decodes=['rank','joint'] if passed else [],protocol=frozen['protocol'],summary=sha(HERE/'summary.json')))
    print(json.dumps(gates))


if __name__=='__main__':main()
