"""Run independently tuned rank and detail-projected readouts with a matched-scale control."""
import sys

import numpy as np
import torch

import protected_calibration as p
from fit import basis, n, ROOT, store


def compare(sources, data, alpha, stage):
    result={}
    for seed,v in sources.items():
        if stage=='holdout':
            levels={} ; contrasts={}
            for arm,setting in [('baseline',(alpha,'baseline')),('rank_opt',(.5,'rank')),
                                ('rank_matched',(alpha,'rank')),('joint',(alpha,'joint'))]:
                cfg,a=setting
                bank=data[cfg][seed]
                levels[arm]=bank['levels'][a]
                if a!='baseline':
                    contrasts[arm+'-baseline']=bank['contrasts'][a+'-baseline']
            contrasts['joint-rank_matched']=data[alpha][seed]['contrasts']['joint-rank']
            result[seed]=dict(levels=levels,contrasts=contrasts)
        else:
            alpha_stat=data[alpha][seed]
            rank_stat=data[.5][seed]
            levels={a:alpha_stat['levels'][b] for a,b in [('baseline','baseline'),('rank_matched','rank'),('joint','joint')]}
            levels['rank_opt']=rank_stat['levels']['rank']
            contrasts={'rank_matched-baseline':alpha_stat['contrasts']['rank-baseline'],
                       'rank_opt-baseline':rank_stat['contrasts']['rank-baseline'],
                       'joint-baseline':alpha_stat['contrasts']['joint-baseline'],
                       'joint-rank_matched':alpha_stat['contrasts']['joint-rank']}
            result[seed]=dict(levels=levels,contrasts=contrasts)
    return result


def main(stage):
    torch.set_num_threads(2)
    training=n.read(ROOT/'文本偏置训练核验.json')
    base=training['joint']['0.0']
    ranked=float(training['chosen'])
    choices=[(float(c),m) for c,m in training['joint'].items() if m['AB']>=base['AB'] and m['both']>=base['both']]
    branch,value=max(choices,key=lambda cm:(round(cm[1]['mR'],12),-cm[0]))
    assert branch>0. and ranked==.5 and value['mR']>base['mR']+1e-12
    if stage=='official':
        prior=n.read(ROOT/'独立投影留出.json')
        assert prior['passed']
        assert prior['joint_alpha']==branch and prior['rank_alpha']==ranked
    data=basis()
    settings={a:p.evaluate_gallery(data,a,stage) for a in {branch,ranked}}
    results=compare(settings[branch],settings,branch,stage)
    q=results['a' if stage=='holdout' else 'mean']['contrasts']['joint-baseline']
    result=dict(results=results,passed=q['mR']['mean']>1e-12 and q['DE']['mean']>=-1e-12,
                rank_alpha=ranked,joint_alpha=branch,training=n.sha(ROOT/'文本偏置训练核验.json'),
                protocol=n.sha(ROOT/'投影独立选参口径.md'))
    store('独立投影'+('留出' if stage=='holdout' else '正式')+'.json',result)
    print(result['passed'],q['mR'],q['DE'])


if __name__=='__main__':
    main(sys.argv[1])
