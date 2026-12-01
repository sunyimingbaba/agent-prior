"""Check if calibrated mR exposes a clean strict detail preference within a tool path."""
from collections import Counter
import json
import math
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT.parent
CANDIDATES = BASE/'feedback_candidates40_20261201'
UNIQUE = BASE/'strict_full40_20261201'
sys.path.insert(0,str(CANDIDATES/'code'))
import score as source

read,sha=source.read,source.sha
ALPHA=.25
TOL=1e-12
GALLERY=BASE/'joint_extended40_20261130/inputs/gallery.npz'


def preference(choices, require_ratio=True):
    out=[]
    for key,group in choices.items():
        if len(group)<2:
            continue
        peak=max(z['mR'] for z in group)
        tied=[z for z in group if peak-z['mR']<=TOL]
        winner=tied[0]
        best_details=max(z['AB'] for z in tied)
        pool=[z for z in group if z['AB']>best_details and z['mR']>=-TOL and
              (not require_ratio or max(z['tokens'],winner['tokens'])<=1.5*min(z['tokens'],winner['tokens']))]
        if pool:
            selected=max(pool,key=lambda z:(z['AB'],z['mR'],-z['slot']))
            out.append(dict(rank=winner,joint=selected))
    if not out:
        return None
    return max(out,key=lambda r:(r['joint']['AB']-r['rank']['AB'],r['joint']['mR'],-r['joint']['slot']))


def main():
    torch.set_num_threads(1)
    old=read(UNIQUE/'feasibility/opportunity_216.json')
    previous={r['image']:r for r in old['records']}
    roster=read(source.GAL/'roster.json')['rows']
    assert sha(source.GAL/'roster.json')==old['source']['roster']
    assert len(roster)==40 and sha(GALLERY)==old['source']['gallery']
    ids=np.array([r['gallery_index'] for r in roster])
    num=np.arange(216)
    archive=read(CANDIDATES/'samples/complete.json')
    raw=read(CANDIDATES/'raw/complete.json')
    outcome=read(CANDIDATES/'evaluation/slots.json')
    assert len(outcome)==40
    stats={r['image']:r for r in outcome}
    native=BASE/'relation_candidates_20261120/native/features.pt'
    assert sha(native)==old['source']['text']
    bank=torch.load(native,weights_only=True,map_location='cpu')['features'].double().numpy()
    with np.load(GALLERY) as g:
        names=g['images'].tolist()
        texts=bank[g['visible_ids']]
        refs=texts[~g['gold'][ids].any(0)]
    assert len(refs)==170
    occurrence=read(BASE/'strict_full40_owner_20261201/inputs/visible_occurrences.json')
    owners=np.asarray(occurrence['owners'])
    cols=np.asarray(occurrence['columns'])
    gold=num[:,None]==owners[None,:]
    eos={}
    for panel in ('98','118'):
        p=BASE/'candidate_joint_mr_20261130/features/data'/(panel+'.npz')
        assert sha(p)==old['source']['feature_sha'][panel]
        with np.load(p) as f:
            for name,z in zip(f['images'].tolist(),f['visual'],strict=True):
                eos[name]=z[previous[name]['eos']]
    def scores(v):
        regular=(v@texts.T)[:,cols]
        bias=np.sort(v@refs.T,axis=-1)[:,-10:].mean(1)
        return regular,regular-ALPHA*bias[:,None]
    def mr(a,b):
        # Separate directions with the same six-term weighting and tie handling.
        return (sum(x.mean() for k,x in source.evaluate(a,gold).items() if k.startswith('I2T'))+
                sum(x.mean() for k,x in source.evaluate(b,gold).items() if k.startswith('T2I')))/6.
    original,calibrated=scores(np.stack([eos[name] for name in names]).astype(np.float64))
    baseline=mr(original,calibrated)
    assert math.isclose(mr(original,original),old['base_mR'],abs_tol=1e-12)
    rows=[]
    for r in roster:
        name=r['image'];i=r['gallery_index']
        sample=CANDIDATES/'samples'/(name+'.pt')
        rollout=CANDIDATES/'raw'/(name+'.pt')
        assert sha(sample)==archive['files'][name] and sha(rollout)==raw['files'][name]
        cand=torch.load(sample,map_location='cpu',weights_only=True)
        trajectory=torch.load(rollout,map_location='cpu',weights_only=True)
        group={}
        norm_rows,cal_rows=scores(cand['visual'].double().numpy())
        rec=stats[name]['slots']
        for j,t in enumerate(trajectory['slots']):
            q=cand['quality'][j]
            if q['category'] not in source.READABLE or q['historical_first_noise'] or t['reused_whole'] or len(t['actions'])!=2:
                continue
            first,final=t['actions']
            a,b=original.copy(),calibrated.copy()
            a[i]=norm_rows[j];b[i]=cal_rows[j]
            group.setdefault(tuple(first['ids']),[]).append(dict(slot=j,mR=mr(a,b)-baseline,AB=rec[j]['correct'],
                                 category=q['category'],tokens=len(final['ids'])))
        rows.append(dict(image=name,pair=r['pair'],eligible=sum(map(len,group.values())),sample=sha(sample),
                         primary=preference(group),unrestricted_length=preference(group,False)))
    result=dict(rows=rows,gallery=[216,656],baseline_calibrated_mR=baseline,
                policy=str(source.read(CANDIDATES/'raw/complete.json')['adapter']),protocol=sha(ROOT/'校准后的候选核验口径.md'))
    for label in ('primary','unrestricted_length'):
        selected=[r for r in rows if r[label]]
        result[label]=dict(images=len(selected),pairs=len({r['pair'] for r in selected}),names=[r['image'] for r in selected])
    (ROOT/'校准后的候选核验.json').write_text(json.dumps(result,indent=2,ensure_ascii=False)+'\n')
    print({k:v for k,v in result.items() if k in ('primary','unrestricted_length')})


if __name__=='__main__':
    main()
