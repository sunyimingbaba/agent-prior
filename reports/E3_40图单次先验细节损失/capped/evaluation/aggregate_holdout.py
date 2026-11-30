"""Check both individual galleries against strict R3 and their union against unaided new R3."""
import gzip
import json
from collections import defaultdict
import numpy as np
from score_capped import HERE, ROOT, scoring


def main():
    arms=('margin','new40','strict40')
    metrics=('mR','DE','FG',*scoring.score_formal.RECALL)
    batches={}
    proof={}
    hashes={}
    for b in 'abc':
        q=HERE/b/'holdout'
        rows=defaultdict(list)
        meta=scoring.read(q/'summary.json')
        assert meta['batch']==b and meta['per_image_hash']==scoring.sha(q/'per_image.jsonl.gz')
        hashes[b]=scoring.sha(q/'summary.json')
        with gzip.open(q/'per_image.jsonl.gz','rt') as f:
            for r in map(json.loads,f):rows[r['panel']].append(r)
        batches[b]=rows;proof[b]=meta['panels']
    results={}
    for p in ('176','24','200'):
        keys=[(x['rgb'],x['pair'],x['image']) for x in batches['a'][p]]
        for b in 'bc':
            assert keys==[(x['rgb'],x['pair'],x['image']) for x in batches[b][p]]
        assert len(keys)==len(set(k[0] for k in keys))==int(p)
        labels=[k[1] for k in keys]
        entry={'levels':{a:{m:float(np.mean([proof[b][p]['levels'][a][m] for b in 'abc'])) for m in metrics}
                          for a in arms},'contrasts':{}}
        for new,old in scoring.COMPARE:
            name=new+'-'+old
            arr={m:np.asarray([[r['arms'][new][m]-r['arms'][old][m] for r in batches[b][p]] for b in 'abc'])
                 for m in metrics}
            for m,x in arr.items():
                np.testing.assert_allclose(x.mean(axis=1),[proof[b][p]['contrasts'][name][m]['mean'] for b in 'abc'],
                                           rtol=0,atol=1e-12)
            entry['contrasts'][name]=scoring.summarize(arr,labels)
        results[p]=entry
    checks={}
    for panel,ref in [('176','strict40'),('24','strict40'),('200','new40')]:
        diff=results[panel]['contrasts']['margin-'+ref]
        checks[panel]=dict(against=ref,mR=diff['mR']['mean']>1e-12,DE=diff['DE']['mean']>=-1e-12)
    ok=all(g['mR'] and g['DE'] for g in checks.values())
    report=dict(inputs=hashes,scorer=scoring.sha(HERE/'aggregate_holdout.py'),
                panels=results,gates=checks,eligible_for_formal=ok)
    (HERE/'decision.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':main()
