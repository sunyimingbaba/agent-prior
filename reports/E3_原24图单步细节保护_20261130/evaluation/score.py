"""Frozen 176-image, 24-image and joint training-side retrieval protocol."""
import argparse
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
REPORTS = ROOT.parent
PREVIOUS = REPORTS / "E3_训练侧细节覆盖与双收益核查_20261130"
sys.path.insert(0, str(PREVIOUS/"verify"))
from recalculate import CANONICAL, COHORT, FRESH, SOURCES, hits, read, sha
sys.path.insert(0, str(REPORTS/"E3-2_UCM与RSITMD独立复验_20261124/code"))
from metrics import fixed, recalls

OLD = REPORTS/"E3_双收益24图同起点单次生成_20261130"
SOURCE_TEXT = REPORTS/"E3_回填后双收益训练图筛选_20261127/scoring/inputs/vectors.pt"
PANELS = {"110":(COHORT/"independent/cohort.json","4e48cc7708a7e7733f9a13d3be6e6f952ec2301505a53946fa1279dc0898421a"),
          "66":(COHORT/"independent_remaining/cohort.json","fdefd9266fe6d8f8347ba2970870c29d01fbc7891dc7c14c3a5f5b2259d576a8"),
          "24":(ROOT/"heldout/cohort.json","1a302152718c3c9fd9d0ff1a161b12f36d6d1461edad3264efde3884ca895562")}
ARMS=("strict","new","guard")
CONTRASTS=(("guard","strict"),("guard","new"),("new","strict"))
CUTOFFS=(1,5,10)


def load_rows():
    rows=[]
    for panel,(p,h) in PANELS.items():
        assert sha(p)==h
        block=read(p)["rows"]
        assert len(block)==int(panel)
        rows.extend(block)
    assert len(rows)==len({r["rgb_sha256"] for r in rows})==len({r["image"] for r in rows})==200
    assert len({r["pair"] for r in rows})==100
    return rows


def text_bank(rows):
    p=CANONICAL/"features.pt"
    canonical=read(CANONICAL/"index.json")
    assert sha(p)==canonical["sha256"]
    compiled=read(SOURCE_TEXT.parent/"manifest.json")
    assert sha(p)==compiled["native"] and sha(SOURCE_TEXT)==compiled["compiled"]["vectors.pt"]
    model=torch.load(p,weights_only=True,map_location="cpu")
    detail=torch.load(SOURCE_TEXT,weights_only=True,map_location="cpu")
    sources={k:torch.load(f,weights_only=True,map_location="cpu") for k,f in SOURCES.items()}
    fresh=torch.load(FRESH,weights_only=True,map_location="cpu")
    lookup=dict(zip(fresh["words"],fresh["features"]))
    ids, words = [],[]
    for r in rows:
        idx=[canonical["columns"][c] for c in r["captions"]]
        assert idx==r["native_ids"] and len(idx)==5
        ids.extend(idx)
        b=sources[r["cohort"]]
        marks=b["maps"][r["image"]]
        assert torch.equal(model["tokens"][idx],b["native_tokens"][marks["native"]])
        vec=[]
        for letter in "DE":
            assert [b["texts"][i] for i in marks[letter]]==r[letter]
            vec.extend(b["hard"][marks[letter]])
        for letter in "FG":
            vec.extend(lookup[w] for w in r[letter])
        expected=torch.stack(vec)
        assert torch.equal(expected,detail[r["image"]][4:])
        words.append(expected)
    return model["features"], np.array(ids).reshape(-1,5), torch.stack(words)


def features(arm, rows):
    blocks=[]
    sig=None
    proofs={}
    start=0
    for panel in PANELS:
        folder=ROOT/"decode/outputs"/arm/panel
        f=folder/"features.pt"
        c=read(folder/"complete.json")
        assert sha(f)==c["features"]
        v=torch.load(f,map_location="cpu",weights_only=True)
        assert v["features"].shape==(int(panel),768) and torch.isfinite(v["features"]).all()
        assert v["adapter"]==c["adapter"] and sig in (None,v["adapter"])
        sig=v["adapter"]
        expected=[r["image"] for r in rows[start:start+int(panel)]]
        assert v["images"]==expected and set(c["images"])==set(expected)
        blocks.append(v["features"])
        proofs[panel]=dict(features=sha(f),complete=sha(folder/"complete.json"))
        start+=int(panel)
    return torch.cat(blocks), {"adapter":sig,"panels":proofs}


def measure(ids, bank, words, vec):
    n=len(vec)
    mask=np.arange(n)[:,None]==np.repeat(np.arange(n),5)
    select=ids.flatten()
    matrix=fixed(vec,bank)[:,select]
    a,b=recalls(matrix,mask),recalls(matrix.T,mask.T)
    output={f"I2T_R{k}":a[k] for k in CUTOFFS}
    output.update({f"T2I_R{k}":b[k].reshape(n,5).mean(1) for k in CUTOFFS})
    output["mR"]=np.mean(list(output.values()),axis=0)
    answers=[]
    for i in range(n):
        values=fixed(vec[i:i+1],words[i])[0]
        answers.append(values[::2]>values[1::2])
    answers=np.array(answers)
    # Independent matrix arithmetic and a best-positive, product-based tie calculation.
    mat=vec.double().numpy()@bank[select].double().numpy().T
    by_img=hits(mat,mask)
    by_txt=hits(mat.T,mask.T).reshape(3,n,5).mean(2)
    for j,k in enumerate(CUTOFFS):
        np.testing.assert_allclose(a[k],by_img[j],rtol=0,atol=1e-12)
        np.testing.assert_allclose(output[f"T2I_R{k}"],by_txt[j],rtol=0,atol=1e-12)
    delta=words[:,::2].double().numpy()-words[:,1::2].double().numpy()
    np.testing.assert_array_equal(answers,np.einsum("id,ikd->ik",vec.double().numpy(),delta)>0)
    output.update({s:answers[:,j].astype(float) for j,s in enumerate("DEFG")})
    output["DE"]=answers[:,:2].mean(1)
    output["FG"]=answers[:,2:].mean(1)
    return output


def compare(rows, arms):
    groups=list(dict.fromkeys(r["pair"] for r in rows))
    idx=np.array([[i for i,r in enumerate(rows) if r["pair"]==g] for g in groups])
    assert idx.shape==(len(rows)//2,2)
    rng=np.random.default_rng(20261125)
    draw=rng.integers(len(groups),size=(20000,len(groups)))
    counts=np.zeros((len(draw),len(groups)),dtype=np.int16)
    np.add.at(counts,(np.arange(len(draw))[:,None],draw),1)
    out={"images":len(rows),"pairs":len(groups),"levels":{},"contrasts":{},"question_flips":{}}
    for a,res in arms.items():
        out["levels"][a]={k:float(v.mean()) for k,v in res.items()}
    for newer,older in CONTRASTS:
        c={}
        for k,nv in arms[newer].items():
            paired_diff=nv-arms[older][k]
            pair_avg=paired_diff[idx].mean(1)
            first=np.percentile(pair_avg[draw].mean(1),[2.5,97.5])
            independent=np.quantile((counts@pair_avg)/len(groups),[.025,.975])
            np.testing.assert_allclose(first,independent,rtol=0,atol=1e-12)
            c[k]=dict(mean=float(paired_diff.mean()),ci=first.tolist())
        key=newer+"-"+older
        out["contrasts"][key]=c
        out["question_flips"][key]={}
        for letters in ("DE","FG"):
            before=np.stack([arms[older][k] for k in letters],axis=1)
            after=np.stack([arms[newer][k] for k in letters],axis=1)
            tallies={f"{a}_to_{b}":int(np.sum((before==a)&(after==b))) for a in (0,1) for b in (0,1)}
            assert sum(tallies.values())==2*len(rows)
            assert abs((tallies["0_to_1"]-tallies["1_to_0"])/(2*len(rows))-c[letters]["mean"])<1e-12
            out["question_flips"][key][letters]=tallies
    return out


def main(output):
    torch.set_num_threads(1)
    rows=load_rows()
    bank,ids,hard=text_bank(rows)
    train={r["attribute"] for r in read(OLD/"inputs/roster.json")["rows"]}
    attributes=Counter(r["attribute"] for r in rows[176:])
    bounds={"176":slice(0,176),"24":slice(176,200),"200":slice(0,200)}
    vals={panel:{} for panel in bounds};assets={}
    for arm in ARMS:
        v,assets[arm]=features(arm,rows)
        for label,part in bounds.items():
            vals[label][arm]=measure(ids[part],bank,hard[part],v[part])
    result={panel:compare(rows[section],vals[panel]) for panel,section in bounds.items()}
    old=read(PREVIOUS/"all_development.json")["panels"]["176"]
    for a in ("new","strict"):
        for k,ref in old["levels"][a].items():
            assert abs(result["176"]["levels"][a][k]-ref)<1e-12
    guard=assets["guard"]["adapter"]
    matches=[a for a in ("strict","new") if assets[a]["adapter"]==guard]
    for a in matches:
        for panel in bounds:
            for k,v in vals[panel]["guard"].items():
                np.testing.assert_array_equal(v,vals[panel][a][k])
    gates={}
    for pool in ("176","24"):
        change=result[pool]["contrasts"]["guard-strict"]
        gates[pool]=bool(change["mR"]["mean"]>1e-12 and change["DE"]["mean"]>=0.)
    output.mkdir(parents=True,exist_ok=True)
    data=output/"per_image.jsonl.gz"
    with gzip.open(data,"wt",encoding="utf-8") as f:
        for panel,section in bounds.items():
            for i,r in enumerate(rows[section]):
                item=dict(panel=panel,image=r["image"],rgb=r["rgb_sha256"],pair=r["pair"],attribute=r["attribute"])
                item["arms"]={a:{k:float(v[i]) for k,v in d.items()} for a,d in vals[panel].items()}
                f.write(json.dumps(item,ensure_ascii=False,allow_nan=False)+"\n")
    report=dict(arms=assets,cohorts={k:h for k,(f,h) in PANELS.items()},
                training_attributes=sorted(train),additional_attribute_counts=dict(sorted(attributes.items())),
                additional_shared_training_attributes=sorted(set(attributes)&train),panels=result,
                endpoint_identical=matches,gate=gates,eligible_for_formal=bool(all(gates.values()) and not matches),
                per_image_sha256=sha(data),score_script_sha256=sha(Path(__file__)))
    (output/"summary.json").write_text(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--output",type=Path,default=HERE/"results")
    main(p.parse_args().output)
