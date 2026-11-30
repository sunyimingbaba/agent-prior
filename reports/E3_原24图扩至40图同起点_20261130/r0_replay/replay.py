"""Decode the unchanged R0 A at the A run's 40 training-group seeds and replay both reward decisions."""
import hashlib
import os
import subprocess
import sys
from pathlib import Path
import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"training"))
import run as train
from bind import ARCHIVE, PANELS, HOME, read, sha, save, seal

def candidates(initial):
    out={}
    for p in [*ROOT.glob("models/*/steps.json"),*ROOT.parent.glob("joint_selected24_20261130/models/*/steps.json"),
              *ROOT.parent.glob("detail_balanced24_20261130/models/*/steps.json"),*ROOT.parent.glob("greedy_guard24_20261130/models/*/steps.json")]:
        for z in read(p):
            if z["before_weights"]==initial and z["query"]==train.QUERY:
                name=z["image"];raw=p.parent/"trajectories"/(name+".pt")
                out.setdefault((name,z["rng"]),(raw,z["trajectory"]))
    return out

def main():
    train.setup()
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark=False
    assert train.G==8 and HOME==ROOT
    lock=seal()
    rows=read(ROOT/"inputs/roster.json")["rows"]
    assert len(rows)==40 and [r["rgb_sha256"] for r in rows]==sorted(r["rgb_sha256"] for r in rows)
    with np.load(ROOT/"inputs/gallery.npz") as g:
        strict_gallery=g["sim"].copy()
        joint_gallery=g["sim"].copy()
        gold=g["gold"]
    out=ROOT/"r0_replay"
    (out/"records").mkdir(exist_ok=True)
    archives={t:read(ARCHIVE/"records"/t/"complete.json") for t in PANELS}
    model,proc=train.policy("R0")
    named={n:p.requires_grad_() for n,p in model.named_parameters() if ".lora_" in n}
    initial=train.param_digest(named)
    assert initial==read(ROOT/"models/strict/steps.json")[0]["before_weights"]
    reuse=candidates(initial)
    reader=train.Reader.__new__(train.Reader)
    reader.proc=subprocess.Popen(["/private/AGSE_E1_20261110/legacy/env/bin/python","-Bu",str(ROOT/"training/reader.py")],
                env=dict(os.environ,CUDA_VISIBLE_DEVICES=""),stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True)
    assert reader.proc.stdout.readline().strip()=="READY"
    imgs=train.table("train")
    results=[]
    try:
        for i,r in enumerate(rows):
            seed=lock["seed_base"]+1000*i
            name=r["image"]; tag=str(r["panel"])
            original=ARCHIVE/"records"/tag/(name+".pt")
            assert archives[tag]["files"][name]==sha(original)==r["source_record_sha256"]
            source=torch.load(original,map_location="cpu",weights_only=True)
            assert (source["adapter"],source["query"],source["rgb"],source["feedback"])==(lock["adapter"],train.QUERY,r["rgb_sha256"],r["feedback"])
            assert hashlib.sha256(source["template"].encode()).hexdigest()==lock["template"]
            im=train.pixels(imgs,{k:r[k] for k in ("image","row","rgb_sha256","split")})
            sample=proc(text=[source["template"]],images=[im],return_tensors="pt")
            ref=dict(template=source["template"],first_input_ids=source["context_ids"][0],grid=sample.image_grid_thw,pixel_values_sha=source["pixel_values"])
            assert torch.equal(sample.input_ids,ref["first_input_ids"]) and train.tensor_sha(sample.pixel_values)==source["pixel_values"]
            record=out/"records"/(name+".pt")
            if record.exists():
                raw=torch.load(record,weights_only=True,map_location="cpu")
                origin=raw["origin"]
            else:
                if source["rng"]==seed:
                    raw=source;origin=str(original)
                elif (name,seed) in reuse:
                    cached,sig=reuse[name,seed];assert sha(cached)==sig
                    raw=torch.load(cached,weights_only=True,map_location="cpu");origin=str(cached)
                else:
                    _,_,_,raw=train.generate(train.trace_batch,model,proc,im,r["feedback"],seed,ref)
                    origin="fresh"
                raw.update(image=name,rng=seed,adapter=lock["adapter"],origin=origin)
                train.save_tensor(record,raw)
            assert (raw["image"],raw["rng"],raw["feedback"],raw["adapter"],raw["query"])==(name,seed,r["feedback"],lock["adapter"],train.QUERY)
            assert len(raw["actions"])==8 and torch.equal(raw["context_ids"][0],ref["first_input_ids"]) and raw["pixel_values"]==ref["pixel_values_sha"]
            scores=reader.score(name,list(raw["terminal_hidden"].unbind()))
            sims=np.array(scores["sim"])
            np.save(out/"records"/(name+".npy"),sims)
            decisions={}
            for arm,gallery in (("strict",strict_gallery),("new",joint_gallery)):
                reward,selection=train.decision(scores["items"],sims,gallery,gold,r["gallery_index"],arm)
                decisions[arm]=dict(reward=reward.tolist(),**selection)
            assert decisions["strict"]["strict"]==decisions["new"]["strict"]
            results.append(dict(step=i+1,image=name,split=r["split"],rng=seed,original_rng=source["rng"],origin=origin,
                               trace=sha(record),sims=sha(out/"records"/(name+".npy")),scores=scores["items"],arms=decisions))
            print("r0",i+1,name,origin,flush=True)
        assert train.param_digest(named)==initial
        save(out/"steps.json",results)
        save(out/"complete.json",dict(rows=len(results),adapter=lock["adapter"],weights_before_and_after=initial,
              training_lock=sha(ROOT/"training_lock.json"),roster=sha(ROOT/"inputs/roster.json"),
              steps=sha(out/"steps.json"),script=sha(Path(__file__)),fresh=sum(z["origin"]=="fresh" for z in results)))
    finally:
        reader.close()

if __name__=="__main__":
    main()
