"""Evaluate the single frozen majority rule on the verified candidate-score ledger."""
from collections import defaultdict
from fractions import Fraction
from pathlib import Path
import argparse
import hashlib
import json
import numpy as np

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
SELECTORS=('r2','strict','majority')
MODES=('retrieval','total')
MEASURES=('DE_I2T','DE_T2I','MRR','FG_I2T','FG_T2I')
def read(p):return json.loads(p.read_bytes())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()


def score_fold(base,mins,top,challengers):
    if not challengers:
        return base
    chosen=np.array([*top,*challengers])
    ordered=np.sort(base[chosen])
    adjusted=base.copy()
    offset=0
    for value in np.unique(mins[chosen]):
        group=chosen[mins[chosen]==value]
        adjusted[group]=ordered[offset:offset+len(group)].mean()
        offset+=len(group)
    assert offset==len(chosen)
    return adjusted


def select(z):
    s=np.array(z['text_scores'])
    rr=np.array(z['rr'])
    ranks=[[Fraction.from_float(float(v)) for v in row] for row in rr]
    base=np.array(z['r2'])
    fmt=np.array(z['format'])
    top=np.flatnonzero(base==base.max())
    n=len(top)
    ab=s[:,:4:2]-s[:,1:4:2]
    counts=(ab>0).sum(1)
    mins=ab.min(1)
    candidates=[i for i in range(8) if base[i]<base.max() and counts[i]*n>counts[top].sum() and mins[i]>mins[top].max()]
    baseline=[sum(ranks[i][j] for i in top) for j in range(rr.shape[1])]
    choices=defaultdict(list)
    mrr=defaultdict(list)
    for hidden in range(rr.shape[1]):
        visible=[j for j in range(rr.shape[1]) if j!=hidden]
        strict=[i for i in candidates if all(ranks[i][j]*n>=baseline[j] for j in visible)]
        majority=[i for i in strict if 2*sum(ranks[i][j]*n>baseline[j] for j in visible)>len(visible)]
        for arm,score in [('r2',base),('strict',score_fold(base,mins,top,strict)),('majority',score_fold(base,mins,top,majority))]:
            for mode,v in [('retrieval',score),('total',fmt+score)]:
                winners=v==v.max()
                w=winners/winners.sum()
                choices[mode,arm].append(w)
                mrr[mode,arm].append(w @ rr[:,hidden])
    coverage={}
    for mode in MODES:
        for x,y in [('majority','r2'),('strict','r2'),('majority','strict')]:
            pairs=zip(choices[mode,x],choices[mode,y],strict=True)
            c=sum(not np.array_equal(a,b) for a,b in pairs)
            coverage[mode,x,y]=[int(c>0),c,rr.shape[1]]
    return dict(scores=s,weights={k:np.mean(v,0) for k,v in choices.items()},
                mrr={k:np.mean(v) for k,v in mrr.items()},coverage=coverage)


def summarize(records,draws):
    return dict(mean=float(records.mean()),ci=np.quantile((draws @ records)/len(records),[.025,.975]).tolist())


def panel(root,tag):
    prior=read(ROOT/'results/per_image.json')[tag]
    prior={r['image']:r['scores'] for r in prior}
    directory=root/'scores'/tag
    index=read(ROOT/'indices'/f'scores_{tag}.json')
    assert sha(directory/'complete.json')==sha(ROOT/'indices'/f'scores_{tag}.json')
    pairs=defaultdict(list)
    total=defaultdict(lambda:np.zeros(3,dtype=int))
    for name,digest in index['files'].items():
        p=directory/(name+'.json')
        assert sha(p)==digest
        z=read(p)
        row=select(z)
        pairs[z['pair']].append((name,row))
        for k,v in row['coverage'].items():total[k]+=v
    obs=defaultdict(list)
    per_image=[]
    for pair,people in sorted(pairs.items()):
        assert len(people)==2
        local=defaultdict(list)
        for i,(name,a) in enumerate(people):
            _,b=people[1-i]
            aa,bb=a['scores'],b['scores']
            row={}
            for mode in MODES:
                for arm in SELECTORS:
                    key=(mode,arm)
                    w,v=a['weights'][key],b['weights'][key]
                    metrics={'MRR':a['mrr'][key]}
                    for label,start in [('DE',4),('FG',8)]:
                        within=[];between=[]
                        for j in [start,start+2]:
                            within.append(w @ (aa[:,j]>aa[:,j+1]))
                            d=aa[:,j,None]-bb[None,:,j+1]
                            between.append(w @ ((d>0)+.5*(d==0)) @ v)
                        metrics[label+'_I2T']=np.mean(within)
                        metrics[label+'_T2I']=np.mean(between)
                    for m,y in metrics.items():
                        if arm!='majority':
                            ref=arm if mode=='retrieval' else 'total_'+arm
                            np.testing.assert_allclose(y,prior[name][ref][m],atol=1e-14,rtol=0)
                        local[mode,arm,m].append(y)
                    row[mode+'_'+arm]=metrics
            per_image.append(dict(image=name,pair=pair,scores=row))
        for k,v in local.items():obs[k].append(np.mean(v))
    n=len(pairs)
    draws=np.random.default_rng(281128).multinomial(n,np.full(n,1/n),size=20000)
    levels={};differences={}
    for mode in MODES:
        levels[mode]={a:{m:summarize(np.array(obs[mode,a,m]),draws) for m in MEASURES} for a in SELECTORS}
        differences[mode]={}
        for other in ('strict','r2'):
            differences[mode][other]={m:summarize(np.array(obs[mode,'majority',m])-obs[mode,other,m],draws) for m in MEASURES}
    coverage={f'{m}_{x}_vs_{y}':dict(changed_images=int(v[0]),images=2*n,changed_folds=int(v[1]),folds=int(v[2])) for (m,x,y),v in total.items()}
    return dict(levels=levels,differences=differences,coverage=coverage),per_image


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('root',type=Path)
    path=ap.parse_args().root
    lock=read(HERE/'lock.json')
    for f,v in lock['files'].items():assert sha(HERE/f)==v
    assert sha(ROOT/'results/summary.json')==lock['main']
    panels={};observations={}
    for tag in ('98','118'):
        panels[tag],observations[tag]=panel(path,tag)
    d={t:p['differences']['retrieval']['r2'] for t,p in panels.items()}
    checks=dict(DE118_lower=d['118']['DE_I2T']['ci'][0]>0,DE98_positive=d['98']['DE_I2T']['mean']>0)
    for tag,p in panels.items():
        checks[tag+'_MRR']=d[tag]['MRR']['mean']>=0
        checks[tag+'_T2I']=d[tag]['DE_T2I']['mean']>=0
        checks[tag+'_total_DE']=p['differences']['total']['r2']['DE_I2T']['mean']>=0
    (HERE/'结果.json').write_text(json.dumps(dict(panels=panels,checks=checks,advance=all(checks.values()),lock=sha(HERE/'lock.json')),indent=2)+'\n')
    (HERE/'逐图.json').write_text(json.dumps(observations,indent=2)+'\n')

if __name__=='__main__':main()
