"""Rebuild the frozen 176-image training holdout metrics from caption strings and branch features."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import numpy as np
import torch


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
REPORTS = ROOT.parent
COHORT = REPORTS / "E3_先验选答的双向召回对照_20261130"
CANONICAL = REPORTS / "E3-1_奖励一致性分析_20261112/空间关系候选奖励核验_20261120/native"
FRESH = REPORTS / "E3_R3改选收益校准与双批首句验证_20261126/inputs/fresh_text.pt"
SOURCES = {
    "v122": REPORTS / "E3_UCM同图偏好对与独立验收_20261124/guard/records/text.pt",
    "v148": REPORTS / "E3_UCM多数配文新图复核_20261125/records/text.pt",
}
PANELS = {"110":"independent", "66":"independent_remaining"}
RECALL = [f"{d}_R{k}" for d in ("I2T", "T2I") for k in (1,5,10)]


def read(p):
    return json.loads(p.read_bytes())


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def data():
    rows = []
    for panel, dirname in PANELS.items():
        cohort = read(COHORT / dirname / "cohort.json")["rows"]
        assert len(cohort) == int(panel)
        rows.extend(cohort)
    assert len(rows) == len({r["rgb_sha256"] for r in rows}) == 176
    roster = read(ROOT / "decode/outputs/roster.json")
    assert [(r["image"],r["rgb_sha256"]) for r in rows] == [(r["image"],r["rgb"]) for r in roster]
    index = read(CANONICAL / "index.json")
    assert sha(CANONICAL / "features.pt") == index["sha256"]
    bank = torch.load(CANONICAL / "features.pt", map_location="cpu", weights_only=True)
    source = {k:torch.load(p,map_location="cpu",weights_only=True) for k,p in SOURCES.items()}
    fresh = torch.load(FRESH, map_location="cpu",weights_only=True)
    dictionary = dict(zip(fresh["words"], fresh["features"].numpy()))
    assert len(dictionary) == len(fresh["words"])
    caption_ids, hard = [], []
    for row in rows:
        bank_for_panel = source[row["cohort"]]
        mapping = bank_for_panel["maps"][row["image"]]
        ids = [index["columns"][s] for s in row["captions"]]
        assert ids == row["native_ids"] and len(ids) == 5
        np.testing.assert_array_equal(bank["tokens"][ids],bank_for_panel["native_tokens"][mapping["native"]])
        caption_ids.extend(ids)
        vectors = []
        for wording in ("D","E"):
            keys = mapping[wording]
            assert [bank_for_panel["texts"][j] for j in keys] == row[wording]
            vectors.extend(bank_for_panel["hard"][keys].numpy())
        for wording in ("F","G"):
            vectors.extend(dictionary[v] for v in row[wording])
        hard.append(vectors)
    return rows, bank["features"].numpy()[caption_ids].astype(float), np.array(hard,dtype=float), caption_ids


def hits(scores, positives):
    # Rank relative to the best positive. Conditional on random tie order, the
    # first t tied entries all miss with the product computed below.
    threshold = np.max(np.where(positives,scores,-np.inf),axis=1)
    above = np.sum(scores>threshold[:,None],axis=1)
    tied = scores==threshold[:,None]
    size = tied.sum(axis=1)
    bad = size-(tied & positives).sum(axis=1)
    vals=[]
    for k in (1,5,10):
        out=[]
        for more, block, wrong in zip(above,size,bad):
            slots = min(k-int(more),int(block))
            miss = 1.
            if slots>wrong:
                miss=0.
            else:
                for j in range(slots):
                    miss *= float(wrong-j)/float(block-j)
            out.append(1-miss)
        vals.append(out)
    return np.array(vals)


def evaluate(rows,text,hard,arm):
    features = []
    model = None
    for panel in PANELS:
        path = ROOT / "decode/outputs" / arm / panel
        complete = read(path / "complete.json")
        fp = path / "features.pt"
        assert sha(fp)==complete["features"]
        data = torch.load(fp,map_location="cpu",weights_only=True)
        assert data["adapter"]==complete["adapter"] and data["images"]==list(complete["images"])
        expected_names=[r["image"] for r in rows[len(features):len(features)+int(panel)]]
        assert data["images"]==expected_names
        assert model in (None,data["adapter"])
        model=data["adapter"]
        features.extend(data["features"].numpy())
    visual = np.asarray(features,dtype=float)
    assert visual.shape==(176,768) and np.isfinite(visual).all()
    sims=visual @ text.T
    owners = np.repeat(np.arange(len(rows)),5)
    gold = np.arange(len(rows))[:,None]==owners
    forward=hits(sims,gold)
    backward=hits(sims.T,gold.T).reshape(3,len(rows),5).mean(axis=2)
    detail=(np.einsum("nd,nkd->nk",visual,hard[:,::2,:]-hard[:,1::2,:])>0).astype(float)
    combined=np.concatenate([forward,backward])
    return dict(mR=combined.mean(axis=0), DE=detail[:,:2].mean(axis=1), FG=detail[:,2:].mean(axis=1),
                **dict(zip(RECALL,combined)))


def verify(expected):
    proof=read(expected)["panels"]["176"]
    rows,text,hard,ids=data()
    vals={a:evaluate(rows,text,hard,a) for a in proof["levels"]}
    pairs=list(dict.fromkeys(r["pair"] for r in rows))
    assert Counter(Counter(r["pair"] for r in rows).values())=={2:88}
    indices=np.array([[i for i,r in enumerate(rows) if r["pair"]==p] for p in pairs])
    draw=np.random.default_rng(20261125).integers(0,len(pairs),size=(20_000,len(pairs)))
    weight=np.zeros((len(draw),len(pairs)),dtype=np.int16)
    np.add.at(weight,(np.arange(len(draw))[:,None],draw),1)
    checks={}
    err=0.
    for arm,m in vals.items():
        for k,val in m.items():
            err=max(err,abs(proof["levels"][arm][k]-val.mean()))
    for key,ref in proof["contrasts"].items():
        newer,older=key.split("-")
        checks[key]={}
        for k in vals[newer]:
            delta=vals[newer][k]-vals[older][k]
            means=delta[indices].mean(axis=1)
            ci=np.percentile((weight @ means)/len(pairs),[2.5,97.5])
            err=max(err,abs(delta.mean()-ref[k]["mean"]),max(abs(ci-ref[k]["ci"])))
            if k in {"mR","DE"}:
                checks[key][k]={"mean":float(delta.mean()),"ci":ci.tolist()}
    assert err<1e-12,err
    return dict(report_sha256=sha(expected),canonical_train_vectors=sha(CANONICAL/"features.pt"),
                implementation=sha(Path(__file__)),images=len(rows),unique_pairs=len(pairs),caption_slots=len(ids),
                unique_native_strings=len(set(ids)),all_880_native_rows_token_checked=True,
                metric_tolerance=1e-12,largest_disagreement=float(err),matched=checks)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("expected",type=Path)
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    res=verify(args.expected)
    args.output.write_text(json.dumps(res,ensure_ascii=False,indent=2)+"\n")
