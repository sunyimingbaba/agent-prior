"""Report equal-batch image-level differences and across-batch variability from all fixed policies."""
from collections import defaultdict
import gzip
import json
from pathlib import Path

import numpy as np
from score_margin import COMPARE, HERE, read, sha, summarize


def main():
    results={'panels':{},'inputs':{},'within_batch_formal':{}}
    for mode in ('formal','holdout'):
        observations={};summaries={}
        for batch in 'abc':
            base=HERE/batch/mode
            data=base/'per_image.jsonl.gz'
            s=read(base/'summary.json')
            assert s['per_image_hash']==sha(data) and s['batch']==batch
            results['inputs'][batch+'_'+mode]=sha(base/'summary.json')
            bypanel=defaultdict(list)
            with gzip.open(data,'rt') as f:
                for r in map(json.loads,f):
                    bypanel[r['panel']].append(r)
            observations[batch]=bypanel
            summaries[batch]=s['panels']
        for name,items in observations['a'].items():
            keys=[(r['rgb'],r['pair'],r['image']) for r in items]
            n=len(keys)
            assert len(set(rgb for rgb,_,_ in keys))==n
            for batch in 'bc':
                assert [(r['rgb'],r['pair'],r['image']) for r in observations[batch][name]]==keys
            units=[rgb if name=='official' else pair for rgb,pair,_ in keys]
            assert len(set(units))==(n if name=='official' else n//2)
            out={'images':n,'bootstrap_units':len(set(units)),'contrasts':{},'levels':{}}
            metrics=list(items[0]['arms']['margin'])
            for a in ('margin','new40','strict40'):
                out['levels'][a]={m:float(np.mean([summaries[b][name]['levels'][a][m] for b in 'abc'])) for m in metrics}
            for newer,older in COMPARE:
                tag=newer+'-'+older
                diff={m:np.asarray([[r['arms'][newer][m]-r['arms'][older][m] for r in observations[b][name]]
                                    for b in 'abc']) for m in metrics}
                for m,x in diff.items():
                    np.testing.assert_allclose(x.mean(1),[summaries[b][name]['contrasts'][tag][m]['mean'] for b in 'abc'],atol=1e-12,rtol=0)
                out['contrasts'][tag]=summarize(diff,units)
            results['panels'][name]=out
    for a,b in COMPARE:
        tag=a+'-'+b
        mr=results['panels']['official']['contrasts'][tag]['mR']['batch_differences']
        de=results['panels']['first106']['contrasts'][tag]['DE']['batch_differences']
        results['within_batch_formal'][tag]={batch:dict(mR=mr[i],DE=de[i],met_joint_direction=bool(mr[i]>0 and de[i]>=0))
                                            for i,batch in enumerate('abc')}
    results['scorer']=sha(Path(__file__))
    (HERE/'pooled.json').write_text(json.dumps(results,allow_nan=False,indent=2)+'\n')


if __name__=='__main__':main()
