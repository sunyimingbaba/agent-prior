"""Average per-image differences over the three fixed training draws and quantify paired image variation."""
from collections import defaultdict
import gzip
import json
from pathlib import Path

import numpy as np
from score_joint import HERE, ROOT, COMP, FIT_COMP, baseline, read, sha


def main():
    pooled={'inputs':{},'panels':{},'formal_direction':{},'scorer':sha(Path(__file__))}
    for mode in ('formal','holdout','fit'):
        bybatch={};summaries={};models={}
        for batch in 'abc':
            folder=HERE/batch/mode
            s=read(folder/'summary.json')
            assert s['batch']==batch and s['per_image']==sha(folder/'per_image.jsonl.gz')
            bypanel=defaultdict(list)
            with gzip.open(folder/'per_image.jsonl.gz','rt') as f:
                for r in map(json.loads,f):
                    bypanel[r['panel']].append(r)
            bybatch[batch]=bypanel;summaries[batch]=s['panels']
            pooled['inputs'][batch+'_'+mode]=sha(folder/'summary.json')
            for a in ('rank','joint'):models[batch,a]=s['inputs'][a]['adapter']
        assert len(set(models.values()))==6
        for p,rows in bybatch['a'].items():
            ids=[(r['rgb'],r['pair'],r['image']) for r in rows]
            assert len(ids)==len({rgb for rgb,_,_ in ids})
            for b in 'bc':assert ids==[(r['rgb'],r['pair'],r['image']) for r in bybatch[b][p]]
            units=[rgb if p=='official' else pair for rgb,pair,_ in ids]
            arms=list(rows[0]['arms'])
            metrics=list(rows[0]['arms']['joint'])
            result={'images':len(rows),'units':len(set(units)),'levels':{},'contrasts':{}}
            for a in arms:
                result['levels'][a]={m:float(np.mean([summaries[b][p]['levels'][a][m] for b in 'abc'])) for m in metrics}
            for a,c in FIT_COMP if mode=='fit' else COMP:
                name=a+'-'+c
                samples={}
                for m in metrics:
                    samples[m]=np.array([[r['arms'][a][m]-r['arms'][c][m] for r in bybatch[b][p]] for b in 'abc'])
                    means=[summaries[b][p]['contrasts'][name][m]['mean'] for b in 'abc']
                    np.testing.assert_allclose(samples[m].mean(1),means,atol=1e-12,rtol=0)
                result['contrasts'][name]=baseline.summarize(samples,units)
            pooled['panels'][p]=result
    for a,b in COMP:
        name=a+'-'+b
        m=pooled['panels']['official']['contrasts'][name]['mR']['batch_differences']
        d=pooled['panels']['first106']['contrasts'][name]['DE']['batch_differences']
        pooled['formal_direction'][name]={stage:dict(mR=m[i],DE=d[i],met_joint_direction=m[i]>1e-12 and d[i]>=-1e-12)
                                            for i,stage in enumerate('abc')}
    (HERE/'pooled.json').write_text(json.dumps(pooled,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':main()
