"""Residual evidence relative to a query's own training-caption neighbours."""
import sys

import numpy as np
import torch

import protected_calibration as base
from fit import basis, n, d, ROOT, store


def measure(visual,captions,owners,detail,detail_rows,data,unused,alpha):
    metrics,answers=d.directional(visual,captions,owners,detail,detail_rows,data,.25)
    if alpha==0:
        return metrics,answers
    reference=data['tref']
    selection=np.argsort(-(captions@reference.T),axis=1,kind='stable')[:,:10]
    local=reference[selection].mean(1)
    match=visual@captions.T
    bias=.25*n.mean_topk(visual@reference.T)
    column_score=match-bias[:,None]+alpha*(match-visual@local.T)
    target=np.arange(len(visual))[:,None]==owners
    values=n.ref.recalls(column_score.T,target.T)
    for k in n.RECALL:
        metrics[f'T2I_R{k}']=np.bincount(owners,weights=values[k])/np.bincount(owners)
    metrics['mR']=np.stack([v for k,v in metrics.items() if k!='mR']).mean(0)
    return metrics,answers


def main(stage):
    torch.set_num_threads(2)
    data=basis()
    script=n.sha(ROOT/'code/text_neighbourhood.py')
    protocol=n.sha(ROOT/'语义邻域核验口径.md')
    if stage=='fit':
        trials={}
        select=data['indices']
        for a in (0.,.1,.25,.5):
            stats,answers=measure(data['visual'],data['captions'],data['owners'],data['detail'],select,data,None,a)
            trials[a]=dict(mR=float(stats['mR'][select].mean()),AB=int(answers.sum()))
        alpha=max(trials,key=lambda a:(round(trials[a]['mR'],12),-a))
        result=dict(trials=trials,selected=alpha,protocol=protocol,script=script)
        store('语义邻域训练.json',result)
        print(result)
    else:
        model=n.read(ROOT/'语义邻域训练.json')
        assert model['selected']>0 and model['script']==script and model['protocol']==protocol
        base.measures=measure
        if stage=='official':
            assert n.read(ROOT/'语义邻域留出.json')['a']['contrasts']['joint-baseline']['mR']['mean']>1e-12
        result=base.evaluate_gallery(data,model['selected'],stage)
        store('语义邻域'+('留出' if stage=='holdout' else '正式')+'.json',result)
        for seed,result in result.items():
            print(seed,result['contrasts']['joint-baseline']['mR'],result['contrasts']['joint-baseline']['DE'])


if __name__=='__main__':
    main(sys.argv[1])
