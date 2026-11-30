"""Verify the three real endpoint/midpoint archives before independently scoring single generation."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import tarfile

import numpy as np
import torch

from recalculate import ROOT, REPORTS, RECALL, hits, read, sha


def archive_vec(path, expected, rows):
    assert sha(path)==expected
    with tarfile.open(path,"r:gz") as tf:
        names=tf.getnames()
        assert len(names)==len(set(names))==212
        meta=json.loads(tf.extractfile("complete.json").read())
        features=tf.extractfile("features.pt").read()
        assert hashlib.sha256(features).hexdigest()==meta["features"]
        record=torch.load(io.BytesIO(features),map_location="cpu",weights_only=True)
        assert list(meta["images"])==record["images"]==[r["image"] for r in rows]
        assert record["adapter"]==meta["adapter"]
        for i,row in enumerate(rows):
            name=row["image"]
            member=tf.extractfile(name+".pt").read()
            assert hashlib.sha256(member).hexdigest()==meta["images"][name]
            stored=torch.load(io.BytesIO(member),map_location="cpu",weights_only=True)
            assert stored["image"]==name and stored["rgb"]==row["rgb_sha256"]
            assert stored["adapter"]==meta["adapter"]
            assert torch.equal(stored["v"], record["features"][i])
    return record["features"].numpy().astype(float), meta["features"]


def interval(x, labels):
    groups=list(dict.fromkeys(labels))
    per=np.array([x[[i for i,label in enumerate(labels) if label==g]].mean() for g in groups])
    ids=np.random.default_rng(20261125).integers(len(groups),size=(20_000,len(groups)))
    return np.percentile(per[ids].mean(axis=1),[2.5,97.5]).tolist()


def main(archive_dir):
    previous=REPORTS/"E3_双收益24图同起点单次生成_20261130/evaluation/results"
    old=read(previous/"archives_index.json")
    expected={k:old[k]["sha256"] for k in ("strict","new")}
    expected["mid"]=read(ROOT/"formal/outputs/archive_index.json")["archive_sha256"]
    gallery=REPORTS/"E3-2_UCM与RSITMD独立复验_20261124"
    fine=REPORTS/"E3_UCM多描述奖励同预算RFPO_20261124"
    rows=read(gallery/"inputs/ucm.json")
    row_numbers={r["rgb_sha256"]:i for i,r in enumerate(rows)}
    panel=[r for r in read(fine/"inputs/panel.json") if r["rgb_sha256"] in row_numbers]
    assert len(rows)==210 and len(panel)==106
    native=torch.load(gallery/"results/ucm_text.pt",weights_only=True)
    text=native["native"][native["caption_order"]].numpy().astype(float)
    masks=np.arange(210)[:,None]==np.repeat(np.arange(210),5)
    word=torch.load(fine/"records/text.pt",weights_only=True)
    hard=word["hard"].numpy().astype(float)
    fine_vectors=np.array([[hard[word["maps"]["primary"][r["image"]][a][0]] -
                           hard[word["maps"]["primary"][r["image"]][a][1]] for a in ("D","E")] for r in panel])
    fi=[row_numbers[r["rgb_sha256"]] for r in panel]
    vals, signatures, judgments={},{},{}
    for arm in expected:
        vec, signatures[arm]=archive_vec(archive_dir/(arm+".tar.gz"),expected[arm],rows)
        sim=vec@text.T
        by_direction=np.concatenate([hits(sim,masks),hits(sim.T,masks.T).reshape(3,210,5).mean(axis=2)])
        judgments[arm]=np.einsum("nd,nkd->nk",vec[fi],fine_vectors)>0
        vals[arm]={**dict(zip(RECALL,by_direction)),"mR":by_direction.mean(0),"DE":judgments[arm].mean(1)}
    reference=read(ROOT/"formal/results/summary.json")
    assert signatures["mid"]==sha(ROOT/"formal/outputs/mid/features.pt")
    results={}
    err=0.
    for older in ("strict","new"):
        delta={}
        for name,new in vals["mid"].items():
            panel_id="first106" if name=="DE" else "official"
            sub=reference["panels"][panel_id]
            lbl=[r["pair"] for r in panel] if name=="DE" else [r["image"] for r in rows]
            ref=sub["contrasts"]["mid-"+older][name]
            diff=new-vals[older][name]
            ci=interval(diff,lbl)
            err=max(err,abs(diff.mean()-ref["mean"]),float(np.max(np.abs(np.asarray(ci)-ref["interval"]))))
            err=max(err,abs(new.mean()-sub["mid"][name]["mean"]),abs(vals[older][name].mean()-sub[older][name]))
            delta[name]=dict(mean=float(diff.mean()),ci=ci)
        flips={f"{a}_to_{b}":int(np.sum((judgments[older]==a)&(judgments["mid"]==b)))
               for a in (0,1) for b in (0,1)}
        assert reference["detail_changes"][older]==flips
        results["mid-"+older]={"metrics":delta,"flips":flips}
    assert err<1e-12,err
    res=dict(archives_sha256=expected,member_hashes_confirmed_per_arm=212,features_sha256=signatures,
             images=210,detail_images=106,summary_sha256=sha(ROOT/"formal/results/summary.json"),
             implementation=sha(Path(__file__)),rank_implementation=sha(Path(__file__).with_name("recalculate.py")),
             max_roundoff=float(err),comparisons=results)
    (Path(__file__).with_name("official.json")).write_text(json.dumps(res,ensure_ascii=False,indent=2)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("archive_dir",type=Path)
    main(p.parse_args().archive_dir)
