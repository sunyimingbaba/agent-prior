"""Report the fixed ranking control against the previously calibrated strict R3."""
import torch

import protected_calibration as source
from fit import ROOT, basis, n, store


def main():
    torch.set_num_threads(2)
    decision=n.read(ROOT/'文本偏置训练核验.json')
    assert decision['chosen']==.5
    assert decision['code']==n.sha(ROOT/'code/protected_calibration.py')
    outer=n.read(ROOT/'独立投影留出.json')
    query=outer['results']['a']['contrasts']['rank_opt-baseline']
    assert query['mR']['mean']>1e-12 and query['DE']['mean']>=-1e-12
    reference=basis()
    values=source.evaluate_gallery(reference,float(decision['chosen']),'official')
    report={}
    for seed,g in values.items():
        report[seed]={'levels':{key:g['levels'][key] for key in ('baseline','rank')},
                      'contrast':g['contrasts']['rank-baseline']}
    report['selection']=n.sha(ROOT/'文本偏置训练核验.json')
    report['protocol']=n.sha(ROOT/'仅排名评分对照口径.md')
    store('仅排名评分正式.json',report)
    for seed in ('a','b','c','mean'):
        row=report[seed]
        print(seed,row['levels']['baseline']['mR'],row['levels']['rank']['mR'],
              row['levels']['baseline']['DE'],row['levels']['rank']['DE'],
              row['contrast']['mR'],row['contrast']['DE'])


if __name__=='__main__':
    main()
