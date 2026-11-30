"""Compare matched R2 and strict R3 selectors and exactly average ties and caption folds."""
from collections import defaultdict
from pathlib import Path
import sys
import numpy as np
from layout import BASE, ROOT, SOURCES, locked, read, save, sha

sys.path.insert(0,str(BASE/'hard_reward_calibration_20261127/code'))
from reward import redistribute

ARMS = ('r2','strict','total_r2','total_strict')
KEYS = ('DE_I2T','DE_T2I','MRR','FG_I2T','FG_T2I')


def selection(z):
    base = np.array(z['r2'])
    fmt = np.array(z['format'])
    rr = np.array(z['rr'])
    scores = np.array(z['text_scores'])
    ab = scores[:,:4:2] - scores[:,1:4:2]
    top = base == base.max()
    count = (ab>0).sum(1)
    weak = ab.min(1)
    eligible = count * top.sum() > count[top].sum()
    signal = np.where(eligible | top,weak,weak.min())
    probs = defaultdict(list)
    hidden = defaultdict(list)
    for h in range(rr.shape[1]):
        visible = [j for j in range(rr.shape[1]) if j!=h]
        strict = redistribute(base,signal,rr,visible)
        for arm, values in zip(ARMS,(base,strict,base+fmt,strict+fmt)):
            w = (values==values.max()).astype(float)
            w /= w.sum()
            probs[arm].append(w)
            hidden[arm].append(w @ rr[:,h])
    changed = {mode: any(not np.array_equal(a,b) for a,b in zip(probs[p],probs[q]))
               for mode,p,q in (('retrieval','r2','strict'),('total','total_r2','total_strict'))}
    return ({a:np.mean(probs[a],axis=0) for a in ARMS}, {a:np.mean(hidden[a]) for a in ARMS}, changed)


def estimate(values, draws):
    return dict(mean=float(values.mean()),ci=np.quantile(draws @ values / len(values),[.025,.975]).tolist())


def main():
    lock=locked()
    assert sha(BASE/'hard_reward_calibration_20261127/code/reward.py') == lock['redistribution']
    out = {}
    cases = {}
    for tag, source in SOURCES.items():
        directory = ROOT/'scores'/tag
        complete = read(directory/'complete.json')
        groups = defaultdict(list)
        changed = {'retrieval':0,'total':0}
        tool = 0
        empty = 0
        for row in read(source/'inputs/rows.json'):
            f = directory/(row['image']+'.json')
            assert sha(f) == complete['files'][row['image']]
            data=read(f)
            assert data['rgb']==row['rgb_sha256'] and data['pair']==row['pair'] and data['side']==row['side']
            probs,rr,changed_image=selection(data)
            for mode in changed:
                changed[mode] += int(changed_image[mode])
            tool += data['tool_paths']
            empty += data['empty_first']
            groups[row['pair']].append((data,probs,rr))
        observations=[]
        for pair, participants in sorted(groups.items()):
            assert sorted(p[0]['side'] for p in participants) == [0,1]
            for i,(data,p,rr) in enumerate(participants):
                other,q,_=participants[1-i]
                a,b=(np.array(x['text_scores']) for x in (data,other))
                result={}
                for arm in ARMS:
                    r={'MRR':float(rr[arm])}
                    for label,k in (('DE',4),('FG',8)):
                        r[label+'_I2T']=float(np.mean([p[arm] @ (a[:,j]>a[:,j+1]) for j in (k,k+2)]))
                        hits=[]
                        for j in (k,k+2):
                            diff=a[:,j,None]-b[None,:,j+1]
                            hits.append(p[arm] @ ((diff>0)+.5*(diff==0)) @ q[arm])
                        r[label+'_T2I']=float(np.mean(hits))
                    result[arm]=r
                observations.append(dict(image=data['image'],pair=pair,scores=result))
        n=len(groups)
        assert len(observations)==int(tag)==2*n
        draws=np.random.default_rng(281128).multinomial(n,np.full(n,1/n),size=20000)
        values={arm:{k:np.array([r['scores'][arm][k] for r in observations]).reshape(n,2).mean(1)
                     for k in KEYS} for arm in ARMS}
        levels={a:{k:estimate(v,draws) for k,v in d.items()} for a,d in values.items()}
        contrasts={mode:{k:estimate(values[y][k]-values[x][k],draws) for k in KEYS}
                   for mode,x,y in (('retrieval','r2','strict'),('total','total_r2','total_strict'))}
        out[tag]=dict(images=int(tag),pairs=n,slots=8*int(tag),levels=levels,differences=contrasts,changed_images=changed,
                      tool_paths=tool,empty_first=empty,scoring=sha(directory/'complete.json'))
        cases[tag]=observations
    d={t:out[t]['differences']['retrieval'] for t in SOURCES}
    checks=dict(de118_lower=d['118']['DE_I2T']['ci'][0]>0,de98=d['98']['DE_I2T']['mean']>0)
    for tag in SOURCES:
        checks[tag+'_mrr']=d[tag]['MRR']['mean']>=0
        checks[tag+'_t2i']=d[tag]['DE_T2I']['mean']>=0
        checks[tag+'_total_de']=out[tag]['differences']['total']['DE_I2T']['mean']>=0
    save(ROOT/'results'/'per_image.json',cases)
    save(ROOT/'results'/'summary.json',dict(panels=out,checks=checks,advance=all(checks.values()),lock=sha(ROOT/'lock.json')))

if __name__=='__main__':
    main()
