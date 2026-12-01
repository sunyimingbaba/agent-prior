"""Cross-check the candidate selector's independent prefixes, raw token ledger and saved AdamW endpoints."""
from pathlib import Path
import hashlib,json,math
import torch
from safetensors import safe_open
ROOT=Path(__file__).resolve().parents[1]
def read(p):return json.loads(p.read_text())
def sha(p):
    with p.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()
def log_values(paths,ad):
    assert len(paths)==len(ad)==2
    for x,y in zip(paths,ad):
        assert len(x["rounds"])==len(y["rounds"])
        sums=[]
        for rr,actual in zip(x["rounds"],y["rounds"]):
            start,end=actual["action_token_interval"]
            assert end-start==len(actual["ids"])==len(rr["per_token"])
            assert all(math.isfinite(z) and z<=1e-6 for z in rr["per_token"])
            assert abs(sum(rr["per_token"])-rr["logp"])<=max(.0005,math.fabs(rr["logp"])*2e-6)
            sums.append(rr["logp"])
        assert abs(sum(sums)-x["logp"])<1e-9

def main():
    pairs=read(ROOT/"pairs.json")["pairs"]; dig=read(ROOT/"training_seal.json")
    assert dig["pairs"]==sha(ROOT/"pairs.json")
    replay=read(ROOT/"replay.json");refs=read(ROOT/"ref.json")
    assert refs["lock"]==sha(ROOT/"replay.json")
    totals={}; all_rounds=0; token_count=0
    for p,ev,score in zip(pairs,replay["records"],refs["responses"],strict=True):
        assert p["pixel_sha256"]==ev["initial_pixel_sha"] and p["raw_sha256"]==ev["raw_sha256"] and p["sample_sha256"]==ev["sample_sha"]
        for j,rec in enumerate(ev["paths"]):
            assert p["paths"][j]==[v["ids"] for v in rec["rounds"]]
            assert p["prefix_sha256"][j]==[v["prefix_sha256"] for v in rec["rounds"][1:]]
            assert p["input_sha256"]==rec["rounds"][0]["prefix_sha256"]
            all_rounds+=len(rec["rounds"]);token_count+=sum(len(v["ids"]) for v in rec["rounds"])
        log_values(score,ev["paths"])
    for arm in ("rank","protected"):
        d=ROOT/"models"/arm;done=read(d/"complete.json")
        trace=read(d/"steps.json")
        assert len(trace)==len(pairs) and done["optimizer_updates"]==len(trace)
        assert done["step_sha"]==sha(d/"steps.json")
        state=torch.load(d/"resume.pt",mmap=True,map_location="cpu",weights_only=True)
        assert state["history"]==trace and state["ref"]==sha(ROOT/"ref.json")
        group,=state["optimizer"]["param_groups"]
        assert group["lr"]==5e-6 and not group["amsgrad"] and len(group["params"])==584
        steps={}
        for entry in state["optimizer"]["state"].values():
            t=int(entry["step"]);steps[str(t)]=steps.get(str(t),0)+1
        assert steps=={str(len(trace)):584}
        with safe_open(str(d/"adapter/adapter_model.safetensors"),framework="pt") as checkpoint:
            assert len(checkpoint.keys())==len(state["weights"])==584
            for n,w in state["weights"].items():assert torch.equal(w,checkpoint.get_tensor(n.replace(".default.",".")))
        expected=read(d/"final_gaps.json")
        for i, (step,p,rr,final) in enumerate(zip(trace,pairs,replay["records"],expected,strict=True)):
            assert step["step"]==i+1 and step["chosen"]==p[arm+"_chosen"] and step["slots"]==p["slots"]
            assert step["before_digest"]==(replay["initial_digest"] if i==0 else trace[i-1]["after_digest"])
            for z in [step["before"],step["after"],final["final"]]:log_values(z,rr["paths"])
            u=.1*(step["before_gap"]-step["reference_gap"])
            assert abs(step["loss"]-math.log1p(math.exp(-u)))<1e-10
            assert abs(step["coefficient"]-.1/(1+math.exp(u)))<1e-10
        totals[arm]=dict(optimizer_steps_per_tensor=steps,weight_tensors_equal=584,checkpoint_sha256=sha(d/"resume.pt"),
                         all_step_dpo_scalars=True,forms=digest_forms(arm,pairs,expected))
    audit=dict(images=len(pairs),paths=len(pairs)*2,rounds=all_rounds,generated_tokens=token_count,
               independent_selector_paths_prefixes_pixels_equal=True,arms=totals)
    (ROOT/"training_audit/verified.json").write_text(json.dumps(audit,indent=2)+"\n")

def digest_forms(arm,pairs,final):
    return {kind:dict(total=sum(p["kind"]==kind for p in pairs),
             own_gap_increased=sum(f["chosen_gap_shift"]>0 for f in final if f["kind"]==kind)) for kind in ["reversal","anchor"]}

if __name__=="__main__":main()
