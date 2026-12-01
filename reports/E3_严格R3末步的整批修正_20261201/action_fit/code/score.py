"""Evaluate one fixed action for all images and change one image at a time against the archived direct condition."""
from pathlib import Path
import sys
import json
import gzip
import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT.parent
OWNER=BASE/"strict_full40_owner_20261201"
sys.path.insert(0,str(OWNER/"training_audit"))
import verify as audit
import full

def summary(z):
    return {key:float(val) if "loss" in key or key=="mR" else int(val) for key,val in z.items()}


def main():
    completion=full.prior.read(ROOT/"records/complete.json")
    for key,file in [("tool","tool.pt"),("visuals","visuals.pt"),("routes","routes.json")]:
        assert completion[key]==full.sha(ROOT/"records"/file)
    roster=full.prior.read(full.SOURCE/"inputs/roster.json")["rows"]
    all_rows=full.prior.read(full.SOURCE/"inputs/rows.json")
    pairs=full.prior.read(full.SOURCE/"inputs/pairs.json")
    eo=torch.load(BASE/"strict_full40_20261201/evidence/start/greedy.pt",map_location="cpu",weights_only=True)
    to=torch.load(ROOT/"records/tool.pt",map_location="cpu",weights_only=True)
    v=torch.load(ROOT/"records/visuals.pt",map_location="cpu",weights_only=True)
    for arm,obs in [("direct",eo),("tool",to)]:
        assert v["images"]==[o["image"] for o in obs]
        assert torch.equal(v[arm],torch.stack([o["visual"] for o in obs]))
    targets={key:torch.load(folder/"inputs/vectors.pt",weights_only=True,map_location="cpu") for key,folder in full.prior.PANELS.items()}
    features=torch.stack([targets[r["panel"]][r["image"]][:4] for r in roster]).double().reshape(40,2,2,-1).numpy()
    features=features[:,:,0]-features[:,:,1]
    native=torch.load(audit.BANK,map_location="cpu",weights_only=True)["features"]
    with np.load(full.SOURCE/"inputs/gallery.npz") as g:
        frozen,positive=g["sim"].copy(),g["gold"].copy()
        token_ids=g["visible_ids"].copy()
        visible=native[token_ids].double().numpy()
    occ=full.prior.read(OWNER/"inputs/visible_occurrences.json")
    owners,columns=np.array(occ["owners"]),np.array(occ["columns"])
    assert len(columns)==len(owners)==656
    dirs=ROOT/"evaluation";dirs.mkdir(exist_ok=True)
    args=(roster,pairs,visible,frozen,positive,features,owners,columns,all_rows,token_ids)
    results={};records={}
    for tag,obs in [("direct",eo),("tool",to)]:
        z,records[tag]=audit.metrics(obs,*args)
        results[tag]=summary(z)
        data="\n".join(json.dumps(row) for row in records[tag])+"\n"
        (dirs/(tag+".jsonl.gz")).write_bytes(gzip.compress(data.encode(),mtime=0))
    base=results["direct"]
    prev=full.prior.read(OWNER/"evidence/start/metrics.json")
    assert all(abs(prev[k]-value)<1e-11 for k,value in base.items())
    idx=v["gallery_indices"]
    scenes=full.prior.read(ROOT/"records/routes.json")
    training=[]
    for j,im in enumerate(idx):
        mix=eo.copy()
        mix[j]=to[j]
        z,_=audit.metrics(mix,*args)
        a,b=records["direct"][im],records["tool"][im]
        assert a["image"]==b["image"]==scenes[j]["image"]==roster[j]["image"]
        training.append(dict(image=a["image"],pair=roster[j]["pair"],attribute=roster[j]["attribute"],
             ab_before=a["AB_correct"],ab_after=b["AB_correct"],margin_before=a["AB_margins"],margin_after=b["AB_margins"],
             delta_ab=b["AB_count"]-a["AB_count"],single_replacement=summary(z),
             single_mR_change_pp=100*(z["mR"]-base["mR"]),raw_tool_minus_eos=-scenes[j]["logits"]["raw_eos_minus_tool"],
             processed_tool_minus_eos=-scenes[j]["logits"]["processed_eos_minus_tool"]))
    gains=sum(sum(not l and r for l,r in zip(z["ab_before"],z["ab_after"])) for z in training)
    losses=sum(sum(l and not r for l,r in zip(z["ab_before"],z["ab_after"])) for z in training)
    assert gains-losses==results["tool"]["ab_correct"]-base["ab_correct"]
    margins=[r["logits"]["raw_eos_minus_tool"] for r in scenes]
    processed=[r["logits"]["processed_eos_minus_tool"] for r in scenes]
    count=lambda fn:int(sum(fn(z) for z in training))
    report=dict(fixed_actions=results,ab_flips=dict(gains=gains,losses=losses),mR_pp=100*(results["tool"]["mR"]-base["mR"]),
                raw_eos_minus_tool=dict(min=min(margins),median=float(np.median(margins)),max=max(margins)),
                processed_eos_minus_tool=dict(min=min(processed),median=float(np.median(processed)),max=max(processed)),
                single_interventions=dict(mR_up=count(lambda z:z["single_mR_change_pp"]>1e-10),
                    ab_up=count(lambda z:z["delta_ab"]>0),both_strict=count(lambda z:z["single_mR_change_pp"]>1e-10 and z["delta_ab"]>0),
                    mR_up_ab_preserved=count(lambda z:z["single_mR_change_pp"]>1e-10 and z["delta_ab"]>=0)),
                tool_counts=[len(o["calls"]) for o in to],rounds=[len(o["actions"]) for o in to],
                continuation_tokens=[o["actions"][1:] for o in to],first_raw_argmax_eos=sum(r["logits"]["raw_argmax"]==151645 for r in scenes),
                natural_first_argmax_eos=sum(r["logits"]["processed_argmax"]==151645 for r in scenes))
    full.save(dirs/"summary.json",report);full.save(dirs/"per_image.json",training)
    print(json.dumps({k:v for k,v in report.items() if k not in ("tool_counts","rounds","continuation_tokens")},indent=2),flush=True)

if __name__=="__main__":
    main()
