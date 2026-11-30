"""Equal weight per batch within each image before paired resampling on the fixed gallery."""
from collections import defaultdict
import gzip
import json
from pathlib import Path

import numpy as np
from score_batch import EXPERIMENT, REPLICATION, score_formal, score_holdout

read,sha=score_holdout.read,score_holdout.sha
CONTRASTS=(('new40','strict40'),('new40','strict24'),('new40','new24'))
KEYS={'official':('mR','I2T','T2I',*score_formal.RECALL),'first106':('DE','D','E','mrr'),
      '200':('mR','DE','FG'), '176':('mR','DE','FG'), '24':('mR','DE','FG')}


def load(root, mode):
    folder=root/'evaluation'/mode
    data=folder/'per_image.jsonl.gz'
    proof=read(folder/'summary.json')
    assert proof['per_image']==sha(data)
    by_panel=defaultdict(list)
    with gzip.open(data,'rt') as f:
        for row in map(json.loads,f):by_panel[row['panel']].append(row)
    return by_panel,proof,sha(folder/'summary.json')


def summarize(samples,labels):
    # Use the same group order and bootstrap draws, then independently aggregate with counts.
    group_ids=list(dict.fromkeys(labels))
    idx=np.array([[i for i,g in enumerate(labels) if g==label] for label in group_ids])
    n=len(idx)
    draw=np.random.default_rng(20261125).integers(n,size=(20000,n))
    counts=np.zeros((len(draw),n),dtype=np.int16)
    np.add.at(counts,(np.arange(len(draw))[:,None],draw),1)
    collapsed={k:np.mean(v,axis=0) for k,v in samples.items()}
    result=score_formal.official.estimates(collapsed,labels)
    for k,x in samples.items():
        # Evaluate the paired group-by-seed estimator in the opposite order.
        unit=np.stack([v[idx].mean(axis=1) for v in x])
        dist=(counts@unit.T/n).mean(axis=1)
        ci=np.quantile(dist,[.025,.975])
        np.testing.assert_allclose(ci,result[k]['interval'],rtol=0,atol=1e-12)
        per=x.mean(axis=1)
        np.testing.assert_allclose(per.mean(),result[k]['mean'],rtol=0,atol=1e-12)
        result[k].update(batch_differences=per.tolist(),batch_sd=float(per.std(ddof=1)),
                         min_batch=float(per.min()),max_batch=float(per.max()))
    return result


def main():
    roots={'a':EXPERIMENT,**{b:REPLICATION/b for b in 'bc'}}
    out={'input_summaries':{},'prespecified':sha(REPLICATION/'复现口径.md'),'batches':{},'panels':{}}
    for batch,root in roots.items():
        lock=read(root/'training_lock.json')
        assert lock['seed_base']=={'a':231000000,'b':231100000,'c':231200000}[batch]
        out['batches'][batch]={'base_seed':lock['seed_base'],'initial':lock['adapter'],'arms':{}}
        for a in ('strict','new'):
            meta=read(root/'models'/a/'complete.json')
            assert meta['initial']==lock['adapter'] and meta['lock']==sha(root/'training_lock.json')
            assert meta['steps']==40
            out['batches'][batch]['arms'][a]=meta['final']
    assert len({r['initial'] for r in out['batches'].values()})==1
    assert len({w for b in out['batches'].values() for w in b['arms'].values()})==6
    hist_panels,_=score_formal.checked_rows()
    detail_pairs={r['rgb_sha256']:r['pair'] for r in hist_panels['first106']}
    for mode in ('formal','holdout'):
        obs={};proof={}
        for b,r in roots.items():
            obs[b],proof[b],h=load(r,mode)
            out['input_summaries'][b+'_'+mode]=h
        for panel in obs['a']:
            rows=obs['a'][panel];ids=[r['rgb'] for r in rows]
            assert len(ids)==len(set(ids))
            for b in roots:assert [r['rgb'] for r in obs[b][panel]]==ids
            if panel=='official':labels=ids
            elif panel=='first106':labels=[detail_pairs[rgb] for rgb in ids]
            else:labels=[r['pair'] for r in rows]
            out['panels'][panel]={}
            for subset in ('bc','abc'):
                result={}
                contrasts=CONTRASTS+(('new40','R0A'),) if mode=='formal' else CONTRASTS
                for a,base in contrasts:
                    name=a+'-'+base
                    metrics={}
                    for k in KEYS[panel]:
                        x=np.array([[r['arms'][a][k]-r['arms'][base][k] for r in obs[b][panel]] for b in subset])
                        expected=[proof[b]['panels'][panel]['contrasts'][name][k]['mean'] for b in subset]
                        np.testing.assert_allclose(x.mean(1),expected,rtol=0,atol=1e-12)
                        metrics[k]=x
                    result[name]=summarize(metrics,labels)
                context_arms=('new40','strict40','strict24','new24')+(('R0A',) if mode=='formal' else ())
                result['levels']={arm:{k:float(np.mean([proof[b]['panels'][panel]['levels'][arm][k] for b in subset]))
                    for k in KEYS[panel]} for arm in context_arms}
                out['panels'][panel][subset]=result
    out['batch_passes']={}
    for i,b in enumerate('abc'):
        mr=out['panels']['official']['abc']['new40-strict40']['mR']['batch_differences'][i]
        de=out['panels']['first106']['abc']['new40-strict40']['DE']['batch_differences'][i]
        out['batch_passes'][b]=bool(mr>0 and de>=0)
    out['script']=sha(Path(__file__))
    dest=REPLICATION/'evaluation/pooled.json'
    dest.write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':main()
