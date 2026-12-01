"""Bind each saved choice to the unmodified prefill and sealed CPU prototypes."""
from pathlib import Path
import json,hashlib
from collections import Counter
import torch
ROOT=Path(__file__).resolve().parent
SEAL=ROOT.parents[1]/"strict_full40_20261201/feasibility/strict_centroids/holdout"
def load(p):return torch.load(p,weights_only=True,map_location="cpu")
def read(p):return json.loads(p.read_text())
def sha(p):
    with p.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()
def save(p,v):
    tmp=p.with_suffix(".part")
    tmp.write_text(json.dumps(v,indent=2,ensure_ascii=False,allow_nan=False)+"\n");tmp.replace(p)
def main():
    torch.set_num_threads(2)
    assert sha(SEAL/"frozen.pt")=="452f9975e37100d46b504c8578b13325ef12c65aad32bab3f03126bb37d3311a"
    assert sha(SEAL/"frozen.json")=="f553dd68fa5f8c91c6ebe8d0743b45f907433f7b7be107a3dcf14c56b1864df7"
    fit=load(SEAL/"frozen.pt")
    per_image={}; totals={}
    for arm in ("rank","joint"):
        folder=ROOT/"runs"/arm
        complete=read(folder/"complete.json")
        rows=read(folder/"roster.json")
        lock=read(folder/"inputs/server_lock.json")
        assert lock["center_pt"]==sha(SEAL/"frozen.pt") and lock["arm"]==arm
        verified=read(folder/"training_check.json")["matched_real_episodes"]
        assert {v["route"]["route_tool"] for v in verified}=={True,False}
        assert all(v["exact_prompt_hidden"] and v["exact_prior"] for v in verified)
        episodes=[];last={}
        for p in ["110","66","24"]:
            feats=folder/"records"/arm/p
            cp=read(feats/"complete.json")
            assert sha(feats/"features.pt")==cp["features"]==complete[p]["features"]
            assert sha(Path(complete[p]["archive_path"]))==complete[p]["archive_sha256"]
            for r in [x for x in rows if x["panel"]==p]:
                name=r["image"]
                f=feats/(name+".pt")
                assert sha(f)==cp["images"][name]
                z=load(f)
                val=float(torch.dot(z["first_hidden"].double()-fit["mean"],fit[arm]["direction"]))
                assert val==z["route"]["margin"] and (val>0)==z["route"]["route_tool"]
                assert z["actions"][0][0]==z["route"]["actual_first"]==(151657 if val>0 else z["route"]["natural_first"])
                assert z["rgb"]==r["rgb"] and z["query"]==z["actual_query"] and z["greedy_episodes"]==1
                assert len(z["prefix_ids"])==len(z["actions"])
                assert all(c==r["feedback"] for c in z["calls"])
                episodes.append(dict(image=name,rgb=r["rgb"],panel=p,score=val,input_pixel_sha256=z["pixel_values_sha256"],
                            actual_tool_calls=len(z["calls"]),actions=z["actions"],route=z["route"],archive_record_sha256=cp["images"][name]))
                last[name]=z
                if arm=="joint":
                    a=per_image[name]
                    assert z["pixel_values_sha256"]==a["pixel_values_sha256"] and torch.equal(z["first_hidden"],a["first_hidden"])
                    assert z["route"]["natural_first"]==a["route"]["natural_first"]
                    if z["route"]["route_tool"]==a["route"]["route_tool"]:
                        assert z["actions"]==a["actions"] and torch.equal(z["prior"],a["prior"]) and torch.equal(z["v"],a["v"])
        assert len(episodes)==len(last)==200
        if arm=="rank":per_image=last
        totals[arm]=dict(images=len(episodes),routed=sum(e["route"]["route_tool"] for e in episodes),actually_called=sum(e["actual_tool_calls"]>0 for e in episodes),
                          altered_first=sum(e["route"]["altered_first"] for e in episodes),validated_training=verified,
                          strict_reuse=read(folder/"strict_reuse_check.json"),archive_index=sha(folder/"complete.json"))
        save(folder/"routes.json",episodes)
    same=sum(z["route"]["route_tool"]==per_image[n]["route"]["route_tool"] for n,z in last.items())
    save(ROOT/"verified.json",dict(arms=totals,identical_prefill_by_image=200,matched_decisions_and_exact_prior=same,disagreements=200-same,
                strict_adapter=read(SEAL/"frozen.json")["adapter"],frozen=sha(SEAL/"frozen.pt"),frozen_json=sha(SEAL/"frozen.json")))
if __name__=="__main__":main()
