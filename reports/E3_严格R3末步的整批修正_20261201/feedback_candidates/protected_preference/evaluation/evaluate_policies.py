"""Recompute paired retrieval, detail, and generation behavior from registered DPO endpoints."""
import gzip
import json
from pathlib import Path
import sys
import numpy as np
import torch

HERE=Path(__file__).resolve().parent
EXP=HERE.parent
STAGE=HERE.parents[2]
sys.path.insert(0,str(STAGE/'evaluation'))
import score_fullstep as prior

read,sha,write=prior.read,prior.sha,prior.write
CONTRASTS=[('rank','strict40'),('protected','strict40'),('protected','rank')]
BEHAVIOR=('first_eos','tool_used','final_nonempty','readable_final')


def main():
    torch.set_num_threads(1)
    proof=read(HERE/'input_verification.json')
    assert proof['pairs']==sha(EXP/'pairs.json') and proof['protocol']==sha(EXP/'事前协议.md')
    assert proof['unique_images']==200 and proof['evaluated_arm_images']==400
    assert proof['new_image_decodes'] in (0,200,400)
    hist=STAGE/'feasibility/strict_centroids/holdout/evaluation/assets/verified.json'
    reference=read(hist)
    assert reference['strict_adapter']==proof['initial']
    for arm in ('rank','joint'):
        reused=read(hist.parent/arm/'strict_reuse_check.json')
        assert reused['exact_eos_first_hiddens']==reused['compared_after_all_images']==200
    source,meta,baseline_digest=prior.shared.baseline.prior_outputs(prior.shared.OLD,'holdout')
    assert meta['arms']['strict40']['adapter']==proof['initial']
    ref=prior.ref;ref.CONTRASTS=CONTRASTS;rows=ref.load_rows();bank,ids,detail=ref.text_bank(rows)
    assert len(rows)==200 and len({r['pair'] for r in rows})==100
    selected=read(EXP/'pairs.json')['pairs']
    assert {r['rgb'] for r in selected}.isdisjoint(r['rgb_sha256'] for r in rows)
    v={}
    for panel,crop in prior.BOUNDS.items():
        group=rows[crop];baseline=prior.shared.baseline.controls(group,source[panel],meta,panel)['strict40']
        baseline.update({k:np.full(len(group),float(k=='first_eos')) for k in BEHAVIOR})
        v[panel]={'strict40':baseline}
    for arm in ('rank','protected'):
        expected=proof['arms'][arm]['adapter'];blocks=[];behavior=[]
        for panel in ('110','66','24'):
            folder=HERE/'assets'/arm/panel
            f=folder/'features.pt';c=read(folder/'raw_complete.json')
            assert sha(f)==proof['arms'][arm]['panels'][panel]['features_sha256']
            a=torch.load(f,weights_only=True,map_location='cpu')
            start=len(behavior);n=int(panel);names=[r['image'] for r in rows[start:start+n]]
            assert a['images']==names and set(c['images'])==set(names) and a['adapter']==c['adapter']==expected
            assert a['features'].shape==(n,768) and torch.isfinite(a['features']).all()
            blocks.append(a['features'])
            records=read(folder/'behavior_checked.json')
            assert [r['image'] for r in records]==names
            assert [r['rgb'] for r in records]==[r['rgb_sha256'] for r in rows[start:start+n]]
            behavior.extend(records)
        vectors=torch.cat(blocks)
        for panel,crop in prior.BOUNDS.items():
            obs=ref.measure(ids[crop],bank,detail[crop],vectors[crop])
            obs.update({k:np.array([float(b[k]) for b in behavior[crop]]) for k in BEHAVIOR})
            v[panel][arm]=obs
    out={panel:ref.compare(rows[crop],v[panel]) for panel,crop in prior.BOUNDS.items()}
    raw=HERE/'per_image.jsonl.gz'
    with gzip.GzipFile(filename=str(raw),mode='wb',mtime=0) as f:
        for p,sl in prior.BOUNDS.items():
            for i,r in enumerate(rows[sl]):
                level={a:{k:float(x[i]) for k,x in ds.items()} for a,ds in v[p].items()}
                f.write((json.dumps(dict(panel=p,image=r['image'],rgb=r['rgb_sha256'],pair=r['pair'],arms=level),allow_nan=False)+'\n').encode())
    changes={};statistics={}
    for arm,other in CONTRASTS:
        tag=arm+'-'+other;changes[tag]=[]
        for i,r in enumerate(rows):
            dif={k:int(v['200'][arm][k][i])-int(v['200'][other][k][i]) for k in 'DE'}
            if any(dif.values()):
                changes[tag].append(dict(image=r['image'],pair=r['pair'],rgb=r['rgb_sha256'],wrong_to_right=[k for k,x in dif.items() if x>0],
                                   right_to_wrong=[k for k,x in dif.items() if x<0]))
        fi=out['200']['question_flips'][tag]['DE'];g,l=fi['0_to_1'],fi['1_to_0']
        assert g==sum(len(x['wrong_to_right']) for x in changes[tag]) and l==sum(len(x['right_to_wrong']) for x in changes[tag])
        co=out['200']['contrasts'][tag]
        statistics[tag]=dict(mR=co['mR'],DE=co['DE'],wrong_to_right=g,right_to_wrong=l,net_correct=g-l)
    write(HERE/'detail_changes.json',changes)
    behavior_counts={p:{a:{k:int(ds[k].sum()) for k in BEHAVIOR} for a,ds in arms.items()} for p,arms in v.items()}
    write(HERE/'summary.json',dict(panels=out,generation_counts=behavior_counts,contrasts=statistics,
        baseline_summary=baseline_digest,strict_behavior_evidence=sha(hist),per_image=sha(raw),input_checks=sha(HERE/'input_verification.json'),
        detail_changes=sha(HERE/'detail_changes.json'),scorer=sha(Path(__file__)),
        bootstrap=dict(replicates=20000,seed=20261125,unit='natural image pair',fixed_gallery=True)))
    m=statistics['protected-strict40'];passed=bool(m['mR']['mean']>1e-12 and m['net_correct']>=0)
    write(HERE/'decision.json',dict(pass_to_formal=passed,formal_new_decodes=['rank','protected'] if passed else [],
                                   criterion=m,ablation=statistics['protected-rank'],protocol=proof['protocol'],summary=sha(HERE/'summary.json')))
    print(json.dumps(dict(contrasts=statistics,behavior=behavior_counts['200'],passed=passed)))


if __name__=='__main__':main()
