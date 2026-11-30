"""Estimate detail headroom conditional on the actual image-only samples, with a caption guard."""
from fractions import Fraction
from pathlib import Path
from collections import defaultdict,Counter
import argparse
import hashlib
import json
import numpy as np

HERE=Path(__file__).resolve().parent
KEYS=("DE_I2T","FG_I2T","MRR")
METHODS=("r2","strict","oracle","guarded_oracle")
def load(p):
    return json.loads(p.read_bytes())
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
def distribute(mask):
    return mask.astype(float)/np.count_nonzero(mask)
def oracle(allowed, correct, weights):
    best=correct[allowed].max() if allowed.any() else -np.inf
    if best <= weights @ correct + 1e-14:
        return weights
    return distribute(allowed & (correct==best))

def evaluate(row):
    rr=np.asarray(row["rr"])
    raw=np.asarray(row["text_scores"])
    base=np.asarray(row["r2"])
    a,b=(raw[:,::2]>raw[:,1::2]),raw[:,::2]-raw[:,1::2]
    assert a.shape==(8,6) and rr.shape[0]==8 and rr.shape[1]>=2
    top=base==base.max()
    w=distribute(top)
    de, fg=(a[:,j:j+2].mean(1) for j in (2,4))
    ab_n=a[:,:2].sum(1)
    weak=b[:,:2].min(1)
    frac=[[Fraction.from_float(float(x)) for x in line] for line in rr]
    cutoff=[sum(frac[t][j] for t in np.flatnonzero(top))/int(top.sum()) for j in range(rr.shape[1])]
    levels=defaultdict(list)
    for held in range(rr.shape[1]):
        allowed=np.array([all(r[j]>=v for j,v in enumerate(cutoff) if j!=held) for r in frac])
        challenger=allowed & (~top) & (ab_n*int(top.sum())>ab_n[top].sum()) & (weak>weak[top].max())
        strict=base.copy()
        if challenger.any():
            inplay=top|challenger
            shuffled=np.sort(base[inplay])
            offset=0
            for val in sorted(set(weak[inplay])):
                same=inplay & (weak==val)
                count=np.count_nonzero(same)
                strict[same]=shuffled[offset:offset+count].mean()
                offset+=count
        candidate_weights=(w, distribute(strict==strict.max()),oracle(np.ones(8,bool),de,w),oracle(allowed,de,w))
        matrix=np.array([de,fg,rr[:,held]]).T
        for name,weights in zip(METHODS,candidate_weights,strict=True):
            levels[name].append(weights @ matrix)
    q=a[:,2:4].sum(0)
    return {k:np.mean(v,axis=0) for k,v in levels.items()},q

def main(src, official):
    p=HERE/"口径.md"
    assert sha(p)=="0f53261f06b65e52e3d84988d514cac4a803cefd2ed9d1c779270283204eee59"
    ref=load(official)
    result={}
    for panel in ("98","118"):
        root=src/panel
        manifest=load(root/"complete.json")
        expected={r["image"]:r["scores"] for r in ref[panel]}
        assert set(expected)==set(manifest["files"])
        observations=[]
        tally=Counter()
        for name,sig in sorted(manifest["files"].items()):
            path=root/(name+".json")
            assert sha(path)==sig
            row=load(path)
            vals,count=evaluate(row)
            for arm in ("r2","strict"):
                expect=expected[name][arm]
                np.testing.assert_allclose(vals[arm],[expect[k] for k in KEYS],rtol=0,atol=1e-13)
            for c in count:
                tally["all_correct" if c==8 else "all_wrong" if c==0 else "mixed"]+=1
            observations.append((row["pair"],vals))
        groups=sorted({unit for unit,_ in observations})
        assert len(groups)*2==len(observations)==int(panel)
        draw=np.random.default_rng(281128).multinomial(len(groups),np.full(len(groups),1/len(groups)),size=20000)
        grouped={}
        for arm in METHODS:
            tmp=defaultdict(list)
            for unit,meas in observations:
                tmp[unit].append(meas[arm])
            assert all(len(z)==2 for z in tmp.values())
            grouped[arm]=np.stack([np.mean(tmp[k],axis=0) for k in groups])
        def summary(values):
            means=values.mean(0)
            intervals=np.quantile(draw @ values/len(groups),[.025,.975],axis=0)
            return {k:dict(mean=float(means[i]),interval=intervals[:,i].tolist()) for i,k in enumerate(KEYS)}
        result[panel]=dict(detail_questions=dict(tally),levels={a:summary(v) for a,v in grouped.items()},
                minus_r2={a:summary(v-grouped['r2']) for a,v in grouped.items() if a!='r2'},
                raw_score_manifest=sha(root/'complete.json'))
    records=dict(protocol=sha(p),program=sha(Path(__file__)),source_per_image=sha(official),panels=result)
    (HERE/'结果.json').write_text(json.dumps(records,indent=2,ensure_ascii=False,allow_nan=False)+'\n')

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('scores',type=Path)
    parser.add_argument('per_image',type=Path)
    a=parser.parse_args()
    main(a.scores,a.per_image)
