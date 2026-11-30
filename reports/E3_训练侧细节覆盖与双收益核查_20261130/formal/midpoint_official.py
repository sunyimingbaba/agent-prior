"""Evaluate one frozen midpoint after the training-side decision; use the original 210-image decoding code."""
import hashlib
import inspect
import json
from importlib.util import module_from_spec,spec_from_file_location
from pathlib import Path
import tarfile
import textwrap

ROOT=Path(__file__).resolve().parent
BASE=ROOT.parents[1]
LAST=BASE/"joint_selected24_20261130/evaluation"
COMMON=BASE/"image_only_pair_reward_20261128/image_only"
MID=ROOT.parent/"models/mid"
MID_SHA="d630db74305eeb14cd4e90ced470b0c3ae5aac256110f441936704917e2db7ca"


def read(p):return json.loads(p.read_bytes())


def sha(p):
    with p.open("rb") as s:return hashlib.file_digest(s,"sha256").hexdigest()


def put(p,v):
    p.parent.mkdir(parents=True,exist_ok=True)
    if p.is_file():assert read(p)==v,p
    else:
        t=p.with_suffix(".tmp");t.write_text(json.dumps(v,ensure_ascii=False,indent=2)+"\n");t.replace(p)


def main():
    assert sha(LAST/"predict_official.py")=="b6f1043be397c9a02572403086abeaea1aea0e7dcb73b0b3f2eeffcf0704c393"
    source=COMMON/"code/predict.py"
    assert sha(source)=="2d32151dbc390478854da283b1b46f5e3a094290abefac9b82dbef678de24237"
    old=read(LAST/"inputs/manifest.json")
    server=read(LAST/"inputs/server_lock.json")
    assert sha(LAST/"inputs/manifest.json")==server["manifest"] and sha(LAST/"feedback_verified.json")==server["feedback"]
    assert sha(LAST/"inputs/roster.json")==old["roster"]
    assert (MID/"decode_ready.sha256").read_text().split()[0]==sha(MID/"adapter/adapter_model.safetensors")==MID_SHA
    rows=read(LAST/"inputs/roster.json")
    assert len(rows)==len({r["rgb"] for r in rows})==len({r["image"] for r in rows})==210
    assert {r["panel"] for r in rows}=={"official"} and {r["split"] for r in rows}=={"test"}
    training=read(BASE/"joint_selected24_20261130/inputs/rows.json")
    assert len(training)==216 and {r["rgb"] for r in rows}.isdisjoint(r["rgb_sha256"] for r in training)
    panel176=read(ROOT.parent/"decode/roster.json")
    assert len(panel176)==176 and {r["rgb"] for r in rows}.isdisjoint(r["rgb"] for r in panel176)
    fb=read(LAST/"feedback_verified.json")
    assert all(fb["checks"][r["rgb"]]["feedback"]==r["feedback"] for r in rows)
    put(ROOT/"feedback_verified.json",fb)
    assert sha(ROOT/"feedback_verified.json")==server["feedback"]
    put(ROOT/"inputs/roster.json",rows)
    assert sha(ROOT/"inputs/roster.json")==old["roster"]
    lock=dict(query=old["query"],policies={"mid":dict(adapter=MID_SHA,proof=sha(MID/"complete.json"))},
              source=sha(LAST/"inputs/manifest.json"),decoder=sha(source),wrapper=sha(Path(__file__)),
              roster=old["roster"],score_inputs=old["score_inputs"])
    put(ROOT/"inputs/manifest.json",lock)
    put(ROOT/"inputs/server_lock.json",dict(server,manifest=sha(ROOT/"inputs/manifest.json")))
    spec=spec_from_file_location("original_image_predict",source);common=module_from_spec(spec);spec.loader.exec_module(common)
    for fn in (common.setup,common.greedy,common.policy,common.reader):
        assert sha(Path(inspect.getfile(fn)))==server["functions"][fn.__name__]
    assert sha(common.ASSETS/"ucm/ucm_caption_karpathy_label_test.arrow")==server["arrows"]["test"]
    assert sha(BASE/"source_transfer_2h_20261125/scratch/export/cup_native_trace.pt")==server["reader"]
    common.ROOT=ROOT
    common.weights=lambda tag:MID
    common.locked=lambda:(lock,rows)
    marker='for panel in ("official","extra"):'
    src=textwrap.dedent(inspect.getsource(common.generate));assert src.count(marker)==1
    exec(compile(src.replace(marker,'for panel in ("official",):'),str(source),"exec"),common.__dict__)
    common.generate("mid")
    f=ROOT/"records/mid/official"
    cp=read(f/"complete.json")
    assert cp["adapter"]==MID_SHA and sha(f/"features.pt")==cp["features"] and set(cp["images"])=={r["image"] for r in rows}
    reference=read(LAST/"archives/../results/archives_index.json")["strict"]
    assert cp["template"]==reference["template"] and cp["lock"]==sha(ROOT/"inputs/server_lock.json")
    tensors=common.torch.load(f/"features.pt",weights_only=True,map_location="cpu")
    assert tensors["images"]==[r["image"] for r in rows] and tensors["adapter"]==MID_SHA
    calls=[]
    hashes={}
    for i,r in enumerate(rows):
        name=r["image"]
        item=f/(name+".pt")
        assert sha(item)==cp["images"][name]
        tr=common.torch.load(item,weights_only=True,map_location="cpu")
        assert (tr["actual_query"],tr["query"],tr["template"],tr["rgb"],tr["adapter"],tr["feedback"])==(
            old["query"],old["query"],cp["template"],r["rgb"],MID_SHA,r["feedback"])
        assert reference["first_input_token_hashes"][tr["first_input_ids_sha256"]]==210
        assert all(x==r["feedback"] for x in tr["calls"])
        assert common.torch.equal(tr["v"],tensors["features"][i]) and common.torch.isfinite(tr["v"]).all()
        hashes[item.name]=cp["images"][name]
        calls.append(len(tr["calls"]))
    hashes.update({"complete.json":sha(f/"complete.json"),"features.pt":sha(f/"features.pt")})
    archive=ROOT/"archives/mid_official.tar.gz";archive.parent.mkdir(exist_ok=True)
    if not archive.is_file():
        tmp=archive.with_suffix(".part")
        with tarfile.open(tmp,"w:gz",compresslevel=3) as t:
            for name in sorted(hashes):t.add(f/name,arcname=name)
        tmp.replace(archive)
    with tarfile.open(archive,"r|gz") as tar:
        actual={entry.name:hashlib.file_digest(tar.extractfile(entry),"sha256").hexdigest() for entry in tar}
    assert hashes==actual
    put(ROOT/"archive_index.json",dict(images=210,files=len(hashes),bytes=archive.stat().st_size,
                 adapter=MID_SHA,features=cp["features"],completion=hashes["complete.json"],roster=old["roster"],
                 archive_sha256=sha(archive),archive_path=str(archive),image_tool_calls=sum(n>0 for n in calls),
                 total_tool_calls=sum(calls),template=cp["template"],first_input_token_hashes=reference["first_input_token_hashes"]))


if __name__=="__main__":main()
