"""One greedy pass per image, official-style recalls and paired detail accuracy on UCM train holdouts."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
REPORTS = ROOT.parent
CAND = REPORTS / "E3_先验选答的双向召回对照_20261130"
POOL = REPORTS / "E3_回填后双收益训练图筛选_20261127/scoring/inputs"
sys.path.insert(0,str(REPORTS / "E3-2_UCM与RSITMD独立复验_20261124/code"))
from metrics import fixed, recalls
PROOFS = {"110":("independent","4e48cc7708a7e7733f9a13d3be6e6f952ec2301505a53946fa1279dc0898421a"),
          "66":("independent_remaining","fdefd9266fe6d8f8347ba2970870c29d01fbc7891dc7c14c3a5f5b2259d576a8")}


def read(p):
    return json.loads(p.read_bytes())


def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def evaluate(rows, v, bank, hard):
    n=len(rows)
    ids=np.array([r["native_ids"] for r in rows])
    labels=np.arange(n)
    gold=labels[:,None]==np.repeat(labels,5)[None,:]
    scores=fixed(v,bank)[:,ids.flatten()]
    i2t=recalls(scores,gold)
    t2i=recalls(scores.T,gold.T)
    out={}
    for k in (1,5,10):
        out[f"I2T_R{k}"]=i2t[k]
        out[f"T2I_R{k}"]=t2i[k].reshape(n,5).mean(1)
    out["mR"]=np.mean(list(out.values()),axis=0)
    hits=[]
    for i,r in enumerate(rows):
        s=fixed(v[i:i+1],hard[r["image"]])[0]
        assert s.shape==(12,)
        hits.append((s[::2]>s[1::2]).astype(float))
    hits=np.array(hits)
    out["DE"]=hits[:,2:4].mean(1)
    out["FG"]=hits[:,4:6].mean(1)
    return out


def effects(arr, rows):
    groups=list(dict.fromkeys(r["pair"] for r in rows))
    index=np.array([groups.index(r["pair"]) for r in rows])
    sizes=np.bincount(index)
    assert (sizes==2).all()
    samples=np.random.default_rng(20261125).integers(len(groups),size=(20_000,len(groups)))
    out={}
    for k,v in arr.items():
        means=np.bincount(index,weights=v)/sizes
        out[k]=dict(mean=float(v.mean()),ci=np.quantile(means[samples].mean(1),[.025,.975]).tolist())
    return out


def main(bank_path, names, outfile):
    assert sha(bank_path)==read(REPORTS/"E3_双收益24图同起点单次生成_20261130/inputs/manifest.json")["bank_npz_sha256"]
    with np.load(bank_path) as b:
        bank=torch.from_numpy(b["features"])
    hard_path=POOL/"vectors.pt"
    assert sha(hard_path)==read(POOL/"manifest.json")["compiled"]["vectors.pt"]
    hard=torch.load(hard_path,map_location="cpu",weights_only=True)
    cohorts={}
    for label,(source,check) in PROOFS.items():
        p=CAND/source/"cohort.json"
        assert sha(p)==check
        cohorts[label]=read(p)["rows"]
    joint=cohorts["110"]+cohorts["66"]
    assert len(joint)==len({r["rgb_sha256"] for r in joint})==len({r["image"] for r in joint})==176
    vals={}; inputs={}
    for arm in names:
        vecs=[]; inputs[arm]={}
        for panel,rr in cohorts.items():
            p=ROOT/"decode/outputs"/arm/panel/"features.pt"
            x=torch.load(p,map_location="cpu",weights_only=True)
            assert x["images"]==[r["image"] for r in rr]
            assert x["features"].shape==(len(rr),768) and torch.isfinite(x["features"]).all()
            vecs.append(x["features"])
            inputs[arm][panel]=dict(file_sha256=sha(p),adapter=x["adapter"])
        assert inputs[arm]["110"]["adapter"]==inputs[arm]["66"]["adapter"]
        vals[arm]={l:evaluate(cohorts[l],v,bank,hard) for l,v in zip(cohorts,vecs)}
        vals[arm]["176"]=evaluate(joint,torch.cat(vecs),bank,hard)
    comparisons=[("mid","strict"),("new","strict"),("mid","new"),("balanced_new","balanced_strict"),
                 ("balanced_new","strict"),("balanced_new","new"),("balanced_strict","strict")]
    out={}
    for label,rows in {**cohorts,"176":joint}.items():
        out[label]=dict(levels={},contrasts={})
        for arm in names:
            out[label]["levels"][arm]={k:float(v.mean()) for k,v in vals[arm][label].items()}
        for y,x in comparisons:
            if y not in vals or x not in vals:
                continue
            diff={k: v-vals[x][label][k] for k,v in vals[y][label].items()}
            out[label]["contrasts"][f"{y}-{x}"]=effects(diff,rows)
    outfile.write_text(json.dumps(dict(inputs=inputs,panels=out),ensure_ascii=False,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("bank",type=Path);p.add_argument("output",type=Path);p.add_argument("arms",nargs="+")
    args=p.parse_args();torch.set_num_threads(1)
    main(args.bank,args.arms,args.output)
