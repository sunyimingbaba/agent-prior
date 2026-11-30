"""Independent fold selection, explicit slot enumeration, and paired bootstrap from compact score records."""
import argparse
from collections import defaultdict
from fractions import Fraction
from pathlib import Path
import hashlib
import json
import numpy as np

HERE=Path(__file__).resolve().parent
ARMS=('r2','strict','total_r2','total_strict')
KEYS=('DE_I2T','DE_T2I','MRR','FG_I2T','FG_T2I')
read=lambda p:json.loads(p.read_bytes())
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()


def compute(z):
    scores=np.array(z['text_scores'])
    base=np.array(z['r2'])
    fmt=np.array(z['format'])
    ranks=np.array(z['rr'])
    diffs=scores[:,0:4:2]-scores[:,1:4:2]
    counts=np.sum(diffs>0,axis=1)
    mins=diffs.min(1)
    top=np.flatnonzero(base==base.max())
    n=len(top)
    weights=defaultdict(list)
    held=defaultdict(list)
    for i in range(ranks.shape[1]):
        visible=[j for j in range(ranks.shape[1]) if j!=i]
        selected=[]
        for slot in range(8):
            if base[slot]==base.max() or counts[slot]*n<=sum(counts[top]) or mins[slot]<=max(mins[top]):
                continue
            if all(n*Fraction(ranks[slot,j])>=sum(Fraction(ranks[t,j]) for t in top) for j in visible):
                selected.append(slot)
        strict=base.copy()
        if selected:
            ids=list(top)+selected
            flat=sorted(base[ids])
            start=0
            for value in sorted(set(mins[ids])):
                bucket=[t for t in ids if mins[t]==value]
                strict[bucket]=np.mean(flat[start:start+len(bucket)])
                start+=len(bucket)
            assert start==len(ids)
        for arm,values in zip(ARMS,(base,strict,base+fmt,strict+fmt)):
            wins=np.flatnonzero(values==max(values))
            v=np.array([1/len(wins) if s in wins else 0 for s in range(8)])
            weights[arm].append(v)
            held[arm].append(np.mean(ranks[wins,i]))
    changes=[any(not np.array_equal(a,b) for a,b in zip(weights[x],weights[y])) for x,y in (('r2','strict'),('total_r2','total_strict'))]
    return scores,{k:np.mean(v,0) for k,v in weights.items()},{k:np.mean(v) for k,v in held.items()},np.int64(changes)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('root',type=Path,help='Temporary downloaded scores and all four proof files')
    args=parser.parse_args()
    root=args.root
    expected=read(root/'results/summary.json')
    assert expected['lock']==sha(HERE/'lock.json')
    per_image=read(root/'results/per_image.json')
    proved={}
    for tag, summary in expected['panels'].items():
        scores=root/'scores'/tag
        score_proof=read(scores/'complete.json')
        sample_proof=root/'records'/tag/'complete.json'
        records=read(sample_proof)
        assert summary['scoring']==sha(scores/'complete.json') and score_proof['records']==sha(sample_proof)
        assert expected['lock']==score_proof['lock']==records['lock']
        assert records['query']==read(HERE/'lock.json')['query']
        refs={r['image']:r for r in per_image[tag]}
        assert set(refs)==set(records['files'])==set(score_proof['files'])
        groups=defaultdict(list)
        changed=np.zeros(2,int)
        for name,h in score_proof['files'].items():
            p=scores/(name+'.json')
            assert sha(p)==h
            z=read(p)
            assert z['source']==records['files'][name] and z['image']==name
            a,w,r,c=compute(z)
            changed+=c
            groups[z['pair']].append((name,a,w,r))
        assert changed.tolist()==[summary['changed_images'][m] for m in ('retrieval','total')]
        deltas=defaultdict(list)
        for pair,people in sorted(groups.items()):
            assert len(people)==2
            values=defaultdict(list)
            for j,(name,x,wi,mrr) in enumerate(people):
                _,y,wj,_=people[1-j]
                for arm in ARMS:
                    sub={'MRR':float(mrr[arm])}
                    for start,label in ((4,'DE'),(8,'FG')):
                        within=across=0.
                        for col in (start,start+2):
                            for i in range(8):
                                within+=float(x[i,col]>x[i,col+1]) * wi[arm][i]/2
                                for k in range(8):
                                    d=x[i,col]-y[k,col+1]
                                    across+=(float(d>0)+.5*float(d==0))*wi[arm][i]*wj[arm][k]/2
                        sub.update({label+'_I2T':within,label+'_T2I':across})
                    for key,val in sub.items():
                        np.testing.assert_allclose(val,refs[name]['scores'][arm][key],rtol=0,atol=1e-13)
                        values[arm,key].append(val)
            for key,items in values.items():
                deltas[key].append(np.mean(items))
        n=len(groups)
        draws=np.random.default_rng(281128).multinomial(n,[1/n]*n,size=20000)
        for arm in ARMS:
            for metric in KEYS:
                a=np.array(deltas[arm,metric])
                for view,v in [('level',a)]+([('delta',a-deltas['total_r2' if arm.startswith('total') else 'r2',metric])] if 'strict' in arm else []):
                    truth=(summary['levels'][arm][metric] if view=='level'
                           else summary['differences']['total' if arm.startswith('total') else 'retrieval'][metric])
                    est=np.mean(v)
                    ci=np.quantile(np.mean(draws*v,axis=1),[.025,.975])
                    np.testing.assert_allclose([est,*ci],[truth['mean'],*truth['ci']],rtol=0,atol=1e-13)
        proved[tag]=dict(images=len(refs),pairs=n,verified_estimates=(4+2)*len(KEYS),
                         candidate_score_index_sha=sha(scores/'complete.json'),trajectory_index_sha=sha(sample_proof))
    p=HERE/'结果独立核验.json'
    p.write_text(json.dumps(dict(summary_sha=sha(root/'results/summary.json'),panels=proved),indent=2)+'\n')

if __name__=='__main__':
    main()
