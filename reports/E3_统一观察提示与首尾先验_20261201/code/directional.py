"""Calibrate text-to-image ranking only, preserving every same-image caption comparison."""
import json
from pathlib import Path
import sys

import numpy as np
import torch

import normalize as n

raw_measure = n.measure


def directional(native, captions, owners, detail, detail_idx, reference, alpha):
    metrics, correct=raw_measure(native,captions,owners,detail,detail_idx,reference,0.)
    if alpha:
        matrix=native@captions.T-alpha*n.mean_topk(native@reference['tref'].T)[:,None]
        positives=np.arange(len(native))[:,None]==owners[None,:]
        recalibrated=n.ref.recalls(matrix.T,positives.T)
        for k in n.RECALL:
            metrics[f'T2I_R{k}']=np.bincount(owners,weights=recalibrated[k])/np.bincount(owners)
        metrics['mR']=np.stack([v for k,v in metrics.items() if k!='mR']).mean(0)
    return metrics,correct


def compare_rewards24(data,cfg):
    panels,assets=n.shared.score_formal.checked_rows()
    indices,cols,native,hard=assets
    official,fine=panels['official'],panels['first106']
    captions=native['native'][cols.flatten()].double().numpy()
    detail=np.stack([hard['hard'][
        [item for k in 'DE' for item in hard['maps']['primary'][r['image']][k]]].double().numpy() for r in fine])
    selected=[indices[r['rgb_sha256']] for r in fine]
    folder=n.REPORTS/'E3_仅据图像的单次检索与双向困难奖励_20261128/first_round/evaluation/records'
    results={}
    for seed in ('a','b'):
        results[seed]={}
        values={}
        for reward in ('r2','strict'):
            d=folder/f'{seed}_{reward}'/'official'
            p=d/'features.pt'
            lock=n.read(d/'complete.json')
            assert n.sha(p)==lock['features']
            blob=torch.load(p,map_location='cpu',weights_only=True)
            assert blob['adapter']==lock['adapter'] and blob['images']==[r['image'] for r in official]
            for s,a in [('raw',0.),('directional',cfg['joint'])]:
                m,c=directional(blob['features'].double().numpy(),captions,np.arange(210).repeat(5),detail,selected,data,a)
                values[reward,s]=(m['mR'],c)
                results[seed][reward+'_'+s]=dict(mR=float(m['mR'].mean()),D_E=int(c.sum()),
                                                inputs=dict(weights=lock['adapter'],features=n.sha(p)))
        for z in ['raw','directional']:
            x,xc=values['strict',z];y,yc=values['r2',z]
            report=n.shared.score_formal.estimates({'mR':x-y},[r['image'] for r in official])
            report.update(n.shared.score_formal.estimates({'DE':xc.astype(float).mean(1)-yc.astype(float).mean(1)},
                                                           [r['pair'] for r in fine]))
            results[seed]['strict_minus_r2_'+z]=report
    return results


def main():
    stage=sys.argv[1]
    torch.set_num_threads(1)
    f=n.ref.CANONICAL/'features.pt'
    assert n.sha(f)==n.read(n.ref.CANONICAL/'index.json')['sha256']
    native=torch.load(f,weights_only=True,map_location='cpu')['features'].double().numpy()
    data=n.frozen_basis(native)
    carry=n.measure
    n.measure=directional
    try:
        if stage=='fit':
            cfg=n.fit(data)
            cfg['protocol']=n.sha(n.ROOT/'文找图归一化口径.md')
            cfg['directional_code']=n.sha(Path(__file__))
            assert cfg['rank']==cfg['joint']
            n.save('文找图训练选择.json',cfg)
            print(json.dumps(cfg,indent=2))
            return
        cfg=n.read(n.ROOT/'文找图训练选择.json')
        assert cfg['directional_code']==n.sha(Path(__file__)) and cfg['inputs']==data['proof'] and cfg['joint']>0
        assert cfg['protocol']==n.sha(n.ROOT/'文找图归一化口径.md')
        if stage=='holdout':
            rows=n.ref.load_rows()
            bank,ids,detail=n.ref.text_bank(rows)
            assert np.array_equal(bank.double().numpy(),native)
            result=n.book_held(data,cfg,native,rows,ids,detail.double().numpy())
            for model in ('strict','new'):
                for panel,v in result[model].items():
                    for k,d in v['contrasts']['joint-raw'].items():
                        if k.startswith('I2T') or k in ('D','E','F','G','DE','FG'):
                            assert d['mean']==0.0 and d['ci']==[0.,0.]
            n.save('文找图留出.json',result)
            print(json.dumps(result['strict']['200']['contrasts']['joint-raw'],indent=2))
        elif stage=='official':
            result=n.read(n.ROOT/'文找图留出.json')['strict']['200']['contrasts']['joint-raw']
            assert result['mR']['mean']>1e-12 and result['DE']['mean']==0
            output=n.archived_formal(data,cfg)
            output['matched_rewards24']=compare_rewards24(data,cfg)
            for seed,g in output['batches'].items():
                assert g['contrasts']['strict_joint-strict_raw']['DE'] == 0
            n.save('文找图正式.json',output)
            for k,v in output['batches'].items():
                print(k,json.dumps(v['contrasts']['strict_joint-strict_raw']))
        else:
            raise ValueError(stage)
    finally:
        n.measure=carry


if __name__=='__main__':
    main()
