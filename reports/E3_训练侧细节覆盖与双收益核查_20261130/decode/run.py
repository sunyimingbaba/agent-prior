"""Greedy generation on the 110- and 66-image training-side cohorts in one model load."""
import argparse
import hashlib
import inspect
import json
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
import textwrap

ROOT = Path(__file__).resolve().parent
BASE = ROOT.parents[1]
TRAIN = BASE / "joint_selected24_20261130"
HISTORY = BASE / "candidate_joint_mr_20261130"
COMMON = BASE / "image_only_pair_reward_20261128/image_only"
COHORTS = [("110", "independent", "4e48cc7708a7e7733f9a13d3be6e6f952ec2301505a53946fa1279dc0898421a"),
           ("66", "independent_remaining", "fdefd9266fe6d8f8347ba2970870c29d01fbc7891dc7c14c3a5f5b2259d576a8")]
POLICIES = {"strict":"41ce494494f57c0fcdc5cf3025002be5e60d4d20d46576a87953a5f402073e9c",
            "new":"a24d0fd1bd70bad4320da9cc5d9c0337bce2b9d8ca28efe5c87b0f2b98d5f45c"}
QUERY = "Describe the visible features of this remote sensing image."


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def put(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        assert read(path) == value, path
    else:
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
        tmp.replace(path)


def weights(tag):
    return (ROOT.parent if tag=="mid" else TRAIN) / "models" / tag


def prepare(tag):
    old = read(TRAIN/"inputs/manifest.json")
    assert sha(TRAIN/"inputs/manifest.json") == "ebe3e1cab2a711f81eca6f8c2d747527331774ad0b11b77a6842956b1fe1a506"
    train_records = []
    for file in ("roster.json", "rows.json"):
        assert sha(TRAIN/"inputs"/file) == old["files"][file]
        v = read(TRAIN/"inputs"/file)
        train_records.extend(v["rows"] if file=="roster.json" else v)
    fb = BASE/"aftertool_joint_pool_20261127/sampling/feedback_verified.json"
    assert sha(fb) == "ac458fb7b2d3f33e26674d7639a5741e559e4f332e877e767aca6aaaa2c167c8"
    original_fb=read(fb)["images"]
    rows, verified = [], {}
    for panel, directory, expected in COHORTS:
        cohort=HISTORY/directory/"cohort.json"
        assert sha(cohort)==expected
        source=read(cohort)
        assert source["question"]==QUERY and len(source["rows"])==int(panel)
        for r in source["rows"]:
            name=r["image"]
            rgb=r["rgb_sha256"]
            assert (original_fb[name]["rgb"], original_fb[name]["feedback"])==(rgb,r["feedback"])
            assert r["split"]=="train"
            rows.append(dict(panel=panel,image=name,rgb=rgb,split=r["split"],row=r["row"],feedback=r["feedback"]))
            verified[rgb]=original_fb[name]
    assert len({r["rgb"] for r in rows})==len(set(r["image"] for r in rows))==len(rows)==176
    assert set(verified).isdisjoint(r["rgb_sha256"] for r in train_records)
    assert {r["image"] for r in rows}.isdisjoint(r["image"] for r in train_records)
    put(ROOT/"roster.json",rows)
    run=ROOT/"runs"/tag
    put(run/"feedback_verified.json",{"checks":verified,"source":sha(fb)})
    adapter=weights(tag)/"adapter/adapter_model.safetensors"
    expected = (weights(tag)/"decode_ready.sha256").read_text().split()[0] if tag=="mid" else POLICIES[tag]
    assert len(expected)==64 and sha(adapter)==expected
    lock=dict(query=QUERY,policies={tag:dict(adapter=expected)},roster=sha(ROOT/"roster.json"),
              code=sha(Path(__file__)), cohorts=[r[2] for r in COHORTS], training_source=sha(TRAIN/"inputs/manifest.json"))
    put(run/"inputs/manifest.json",lock)
    put(run/"inputs/server_lock.json",dict(manifest=sha(run/"inputs/manifest.json"),feedback=sha(run/"feedback_verified.json")))
    return lock,rows


def main(tag):
    reference=COMMON/"code/predict.py"
    assert sha(reference)=="2d32151dbc390478854da283b1b46f5e3a094290abefac9b82dbef678de24237"
    spec=spec_from_file_location("pinned_decoder",reference)
    dec=module_from_spec(spec)
    spec.loader.exec_module(dec)
    lock_file=COMMON/"inputs/server_lock.json"
    assert sha(lock_file)=="3ab1ccd1798ec09e4a44ac8bca0783751d8d2756cd387117ca05836af974111e"
    protocol=read(lock_file)
    for fn in (dec.policy,dec.reader,dec.greedy,dec.setup):
        assert sha(Path(inspect.getfile(fn)))==protocol["functions"][fn.__name__]
    assert sha(BASE/"source_transfer_2h_20261125/scratch/export/cup_native_trace.pt")==protocol["reader"]
    assert sha(dec.ASSETS/"ucm/ucm_caption_karpathy_label_train.arrow")=="4dd3c7eed39d309ffba1e77066a7fffae7912768c0a01f18fb578f3e6e5f967f"
    frozen=prepare(tag)
    dec.ROOT=ROOT/"runs"/tag
    dec.weights=weights
    dec.locked=lambda: frozen
    marker='for panel in ("official","extra"):'
    src=textwrap.dedent(inspect.getsource(dec.generate))
    assert src.count(marker)==1
    exec(compile(src.replace(marker,'for panel in ("110","66"):'),str(reference),"exec"),dec.__dict__)
    dec.generate(tag)
    summary={}
    for panel, _, _ in COHORTS:
        folder=dec.ROOT/"records"/tag/panel
        cp=read(folder/"complete.json")
        batch=[r for r in frozen[1] if r["panel"]==panel]
        bundle=dec.torch.load(folder/"features.pt",weights_only=True,map_location="cpu")
        assert cp["features"]==sha(folder/"features.pt") and cp["adapter"]==frozen[0]["policies"][tag]["adapter"]==bundle["adapter"]
        assert cp["template"]=="3b1ecc1a5ee18fada0f7d2096be28a76894d26962418432fb4a43a4e7a8a601e"
        assert [r["image"] for r in batch]==bundle["images"] and set(cp["images"])==set(bundle["images"])
        calls=[]
        for i,r in enumerate(batch):
            path=folder/(r["image"]+".pt")
            assert sha(path)==cp["images"][r["image"]]
            tr=dec.torch.load(path,weights_only=True,map_location="cpu")
            assert tr["first_input_ids_sha256"] and tr["actual_query"]==QUERY and tr["rgb"]==r["rgb"]
            assert tr["template"]==cp["template"] and tr["adapter"]==cp["adapter"] and all(z==r["feedback"] for z in tr["calls"])
            assert dec.torch.equal(bundle["features"][i],tr["v"]) and dec.torch.isfinite(bundle["features"][i]).all()
            calls.append(len(tr["calls"]))
        summary[panel]=dict(images=len(batch),adapter=cp["adapter"],features=cp["features"],complete=sha(folder/"complete.json"),
                            total_tool_calls=sum(calls),images_with_tools=sum(n>0 for n in calls))
    put(dec.ROOT/"complete.json",summary)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("tag",choices=("strict","new","mid"))
    main(p.parse_args().tag)
