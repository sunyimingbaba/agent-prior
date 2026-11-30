"""Reuse the fixed one-prior decoder on predeclared training-side panels."""
import argparse, hashlib, inspect, json, textwrap
from pathlib import Path
from importlib.util import spec_from_file_location,module_from_spec

ROOT=Path(__file__).resolve().parent
STAGE=ROOT.parent
BASE=STAGE.parent
PRIOR=BASE/"detail_recall_validation_20261130/decode"
COMMON=BASE/"image_only_pair_reward_20261128/image_only"
END=BASE/"joint_selected24_20261130"
QUERY="Describe the visible features of this remote sensing image."
ENDPOINTS={"strict":"41ce494494f57c0fcdc5cf3025002be5e60d4d20d46576a87953a5f402073e9c","new":"a24d0fd1bd70bad4320da9cc5d9c0337bce2b9d8ca28efe5c87b0f2b98d5f45c"}
def read(p):return json.loads(p.read_bytes())
def sha(p):
    with p.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()
def put(p,v):
    p.parent.mkdir(parents=True,exist_ok=True)
    if p.is_file():assert read(p)==v,p
    else:
        t=p.with_suffix(".tmp");t.write_text(json.dumps(v,ensure_ascii=False,indent=2)+"\n");t.replace(p)
def weights(tag):
    return (STAGE if tag=="guard" else END)/"models"/tag
def identical(guard,endpoint):
    cfg="adapter/adapter_config.json"
    if read(guard/cfg)!=read(endpoint/cfg):return False
    from safetensors import safe_open
    import torch
    path="adapter/adapter_model.safetensors"
    with safe_open(str(guard/path),framework="pt",device="cpu") as a,safe_open(str(endpoint/path),framework="pt",device="cpu") as b:
        return set(a.keys())==set(b.keys()) and all(torch.equal(a.get_tensor(k),b.get_tensor(k)) for k in a.keys())
def main(tag):
    import torch
    cohort=STAGE/"heldout/cohort.json"
    assert sha(cohort)=="1a302152718c3c9fd9d0ff1a161b12f36d6d1461edad3264efde3884ca895562"
    extra=read(cohort);assert extra["query"]==QUERY and extra["pairs"]==12 and extra["images"]==24 and not any(extra["rgb_intersections"].values())
    small=[dict(panel="24",image=r["image"],rgb=r["rgb_sha256"],split=r["split"],row=r["row"],feedback=r["feedback"]) for r in extra["rows"]]
    existing=read(PRIOR/"roster.json")
    assert len(existing)==176 and len(small)==24 and len({r["rgb"] for r in small+existing})==200
    model=weights(tag)
    cp=read(model/"complete.json")
    adapter=sha(model/"adapter/adapter_model.safetensors")
    assert cp["final"]==adapter
    if tag=="guard":
        assert (STAGE/"training.done").exists()
        # Using an existing greedy prior is exact when both tensor values and the adapter config match.
        for end,signature in ENDPOINTS.items():
            if adapter==signature or identical(model,weights(end)):
                assert sha(weights(end)/"adapter/adapter_model.safetensors")==signature
                put(ROOT/"runs/guard/reused.json",dict(model=adapter,endpoint=end,source_adapter=signature,
                    proof=sha(model/"complete.json"),byte_identical=adapter==signature,
                    source176=str(PRIOR/"runs"/end/"complete.json"),source24=str(ROOT/"runs"/end/"complete.json")))
                return
    else:assert adapter==ENDPOINTS[tag]
    active=("110","66","24") if tag=="guard" else ("24",)
    rows=existing+small if tag=="guard" else small
    training=read(END/"inputs/rows.json")
    assert set(r["rgb"] for r in rows).isdisjoint(r["rgb_sha256"] for r in training)
    assert len({r["image"] for r in rows})==len(rows) and {r["split"] for r in rows}=={"train"}
    feedback=BASE/"aftertool_joint_pool_20261127/sampling/feedback_verified.json"
    assert sha(feedback)=="ac458fb7b2d3f33e26674d7639a5741e559e4f332e877e767aca6aaaa2c167c8"
    raw=read(feedback)["images"];checked={}
    for r in rows:
        x=raw[r["image"]];assert x["rgb"]==r["rgb"] and x["feedback"]==r["feedback"]
        checked[r["rgb"]]=x
    run=ROOT/"runs"/tag
    put(run/"roster.json",rows);put(run/"feedback_verified.json",dict(checks=checked))
    lock=dict(query=QUERY,policies={tag:dict(adapter=adapter,proof=sha(model/"complete.json"))},
              roster=sha(run/"roster.json"),cohort24=sha(cohort),cohort176=sha(PRIOR/"roster.json"),
              code=sha(Path(__file__)))
    put(run/"inputs/manifest.json",lock);put(run/"inputs/server_lock.json",dict(manifest=sha(run/"inputs/manifest.json"),feedback=sha(run/"feedback_verified.json")))
    source=COMMON/"code/predict.py"
    assert sha(source)=="2d32151dbc390478854da283b1b46f5e3a094290abefac9b82dbef678de24237"
    spec=spec_from_file_location("original_predict",source);dec=module_from_spec(spec);spec.loader.exec_module(dec)
    proof=read(COMMON/"inputs/server_lock.json")
    assert sha(COMMON/"inputs/server_lock.json")=="3ab1ccd1798ec09e4a44ac8bca0783751d8d2756cd387117ca05836af974111e"
    for fn in (dec.setup,dec.policy,dec.greedy,dec.reader):assert sha(Path(inspect.getfile(fn)))==proof["functions"][fn.__name__]
    assert sha(dec.ASSETS/"ucm/ucm_caption_karpathy_label_train.arrow")==extra["training_arrow_sha256"]
    assert sha(BASE/"source_transfer_2h_20261125/scratch/export/cup_native_trace.pt")==proof["reader"]
    dec.ROOT=run;dec.weights=weights;dec.locked=lambda:(lock,rows)
    marker='for panel in ("official","extra"):'
    body=textwrap.dedent(inspect.getsource(dec.generate));assert body.count(marker)==1
    exec(compile(body.replace(marker,"for panel in "+repr(active)+":"),str(source),"exec"),dec.__dict__)
    dec.generate(tag)
    result={}
    for panel in active:
        rset=[r for r in rows if r["panel"]==panel]
        folder=run/"records"/tag/panel; done=read(folder/"complete.json")
        t=torch.load(folder/"features.pt",weights_only=True,map_location="cpu")
        assert done["adapter"]==t["adapter"]==adapter and done["features"]==sha(folder/"features.pt")
        assert done["template"]=="3b1ecc1a5ee18fada0f7d2096be28a76894d26962418432fb4a43a4e7a8a601e"
        assert t["images"]==[r["image"] for r in rset] and t["features"].shape==(len(rset),768)
        calls=[]
        for i,r in enumerate(rset):
            p=folder/(r["image"]+".pt")
            assert sha(p)==done["images"][r["image"]]
            z=torch.load(p,weights_only=True,map_location="cpu")
            assert (z["actual_query"],z["query"],z["template"],z["rgb"],z["adapter"])==(QUERY,QUERY,done["template"],r["rgb"],adapter)
            assert z["first_input_ids_sha256"]=="86854f7db13f34b84b5c7dc446d060f44c1c5b3c70b9b0f07153c65b32c87b95"
            assert torch.isfinite(z["v"]).all() and torch.equal(z["v"],t["features"][i]) and all(x==r["feedback"] for x in z["calls"])
            calls.append(len(z["calls"]))
        result[panel]=dict(images=len(rset),adapter=adapter,features=done["features"],complete=sha(folder/"complete.json"),
                           total_tool_calls=sum(calls),images_with_tools=sum(n>0 for n in calls))
    put(run/"complete.json",result)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("tag",choices=["strict","new","guard"]);main(p.parse_args().tag)
