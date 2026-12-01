"""Read frozen CUDA CUP, verify its exact historical logits-free image features, and project a DPO arm."""
from collections import Counter
import hashlib
import importlib.util
import inspect
import json
import os
from pathlib import Path
import sys

import torch
from transformers import AutoProcessor

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT.parent
HIST = BASE / "joint_extended40_20261130/decode/runs/strict"
CANONICAL = BASE / "image_only_pair_reward_20261128/image_only/code/predict.py"
STRICT = "9a9fbe8faf472d0091b14da48357daeebde07409a810b427eddf092a992fb266"
STRICT_ENV = "3871c87ab7c5597b8f24af2b02f207ab7c05f6c7a3f55c8cbdc9879bfe98b4ab"
PANELS = {"110":"a5f88238f054acc5d1a1bbcce6b6c81c82d384d72932868998548f90fd1044ae",
          "66":"09a9a36adb92b125b5b8d5e427ded77fd31287295f997f4f1c622dfd3e29a86b",
          "24":"17fe73123cb2a059cb844f5dfe92cd2e447b043c5f98a36ef2caa83ee6d516ad"}
TEMPLATE = "3b1ecc1a5ee18fada0f7d2096be28a76894d26962418432fb4a43a4e7a8a601e"
PREFIX = "86854f7db13f34b84b5c7dc446d060f44c1c5b3c70b9b0f07153c65b32c87b95"
QUERY = "Describe the visible features of this remote sensing image."


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def tensor_sha(t):
    return hashlib.sha256(t.contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()


def read(path, expected=None):
    if expected:
        assert sha(path) == expected, path
    return json.loads(path.read_bytes())


def load(path):
    return torch.load(path, weights_only=True, map_location="cpu")


def save_json(path, obj):
    payload = (json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode()
    if path.exists():
        assert path.read_bytes() == payload, path
    else:
        temp = path.with_name(path.name+f".{os.getpid()}.part")
        temp.write_bytes(payload)
        temp.replace(path)


def save_features(path, adapter, names, vectors):
    feat = torch.stack(vectors)
    assert feat.shape == (len(names),768) and feat.dtype == torch.float32 and torch.isfinite(feat).all()
    if path.exists():
        old = load(path)
        assert old["images"] == names and old["adapter"] == adapter and torch.equal(old["features"],feat)
    else:
        temp = path.with_name(path.name+".part")
        torch.save(dict(adapter=adapter, images=names, features=feat),temp)
        temp.replace(path)


def environment():
    env = read(HIST/"inputs/server_lock.json", STRICT_ENV)
    manifest = read(HIST/"inputs/manifest.json", env["manifest"])
    assert sha(CANONICAL) == manifest["decoder"]
    spec = importlib.util.spec_from_file_location("protected_projection_historical_decoder", CANONICAL)
    d = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(d)
    for fn in (d.reader,d.setup):
        assert sha(Path(inspect.getfile(fn))) == env["functions"][fn.__name__]
    reader_path = BASE/"source_transfer_2h_20261125/scratch/export/cup_native_trace.pt"
    assert sha(reader_path) == env["reader"]
    assert sha(d.ASSETS/"ucm/ucm_caption_karpathy_label_train.arrow") == env["arrows"]["train"]
    all_rows = read(HIST/"roster.json",manifest["roster"])
    rows = [row for row in all_rows if row["panel"] in PANELS]
    assert len({r["rgb"] for r in rows}) == len(rows) == len({r["image"] for r in rows}) == 200
    assert all(r["split"]=="train" for r in rows)
    assert Counter(r["panel"] for r in rows)=={p:int(p) for p in PANELS}
    d.setup()
    return d, env, manifest, rows


@torch.inference_mode()
def main(arm):
    assert arm in ("rank","protected")
    d, env, historical_manifest, rows = environment()
    run = ROOT/"holdout/runs"/arm
    target = run/"features"
    target.mkdir(exist_ok=True)
    model = ROOT/"models"/arm
    adapter = sha(model/"adapter/adapter_model.safetensors")
    training = read(model/"complete.json")
    assert training["arm"] == arm and training["initial"] == STRICT and training["final"] == adapter
    comparison = read(ROOT/"endpoint_comparison.json")
    assert comparison["sha256"][arm] == adapter
    assert comparison["unique_decode_source"][arm] == arm, "reused endpoints must reference their single archived feature source"
    run_hash = sha(run/"manifest.json")
    done = read(run/"complete.json")
    assert set(done["panels"]) == set(PANELS)
    assert read(run/"roster.json") == rows
    images = d.table("train")
    warm = d.reader().eval()
    proc = AutoProcessor.from_pretrained(str(d.ASSETS/"models/Qwen2.5-VL-7B-Instruct"))
    from model_run import prompt
    template = prompt(proc,QUERY)
    assert hashlib.sha256(template.encode()).hexdigest() == TEMPLATE
    proof = {}
    initialized = False
    for panel, reference_hash in PANELS.items():
        src = run/"records"/panel
        dst = target/panel
        dst.mkdir(exist_ok=True)
        cur_index = read(src/"complete.json",done["panels"][panel])
        old_dir = HIST/"records/strict"/panel
        old_index = read(old_dir/"complete.json",reference_hash)
        assert old_index["device"] == torch.cuda.get_device_name() and old_index["torch"] == str(torch.__version__)
        assert old_index["cuda"] == torch.version.cuda and old_index["lock"] == STRICT_ENV
        assert old_index["adapter"] == STRICT and old_index["query"] == QUERY and old_index["template"] == TEMPLATE
        assert sha(old_dir/"features.pt") == old_index["features"]
        old_vecs = load(old_dir/"features.pt")
        selected = [r for r in rows if r["panel"]==panel]
        names = [r["image"] for r in selected]
        assert old_vecs["adapter"] == STRICT and old_vecs["images"] == names and set(old_index["images"])==set(names)
        assert cur_index["adapter"] == adapter and cur_index["lock"] == run_hash
        assert set(cur_index["images"]) == set(names) and len(names)==int(panel)
        vectors, evidence = [], {}
        for i,r in enumerate(selected):
            name = r["image"]
            old_file, cur_file = old_dir/(name+".pt"), src/(name+".pt")
            assert sha(old_file) == old_index["images"][name] and sha(cur_file) == cur_index["images"][name]
            old, cur = load(old_file), load(cur_file)
            for record, identity in ((old,STRICT),(cur,adapter)):
                assert record["image"] == name and record["rgb"] == r["rgb"] and record["adapter"] == identity
                assert record["template"] == TEMPLATE and record["actual_query"] == record["query"] == QUERY
                assert record["first_input_ids_sha256"] == PREFIX and record["feedback"] == r["feedback"]
                assert record["prior"].shape == (3584,) and torch.isfinite(record["prior"]).all()
            assert old["actions"] == [[151645]] and not old["calls"] and old["lock"] == STRICT_ENV
            assert cur["panel"] == panel and cur["lock"] == run_hash
            assert 1 <= len(cur["actions"]) == len(cur["prefix_ids"]) <= 3
            assert all(v==r["feedback"] for v in cur["calls"])
            assert torch.equal(old_vecs["features"][i],old["v"]) and old["v"].dtype == torch.float32
            im = d.pixels(images,r)
            qwen = proc(text=[template],images=[im],return_tensors="pt")
            assert torch.equal(qwen.image_grid_thw,cur["grid"])
            assert tensor_sha(qwen.pixel_values) == cur["pixel_values_sha256"]
            assert torch.equal(qwen.input_ids,cur["prefix_ids"][0]) and tensor_sha(qwen.input_ids) == PREFIX
            pix = d.TRANS(im)[None].cuda()
            old_h, new_h = (v["prior"].float()[None].cuda() for v in (old,cur))
            if not initialized:
                for _ in range(5):
                    warm(pix,old_h)
                initialized = True
            ref = warm(pix,old_h)[0].cpu()
            mode = "warm"
            if torch.equal(ref,old["v"]):
                v = warm(pix,new_h)[0].cpu()
            else:
                # An interrupted historical run can resume with a cold TorchScript executor.
                with torch.jit.optimized_execution(False):
                    cold = d.reader().eval()
                    assert torch.equal(cold(pix,old_h)[0].cpu(),old["v"]), (panel,name,"historical CUP parity")
                    v = cold(pix,new_h)[0].cpu()
                    del cold
                mode = "cold"
            assert torch.isfinite(v).all() and v.shape == (768,) and abs(v.double().norm().item()-1.) < 1e-5
            if torch.equal(old_h,new_h):
                assert torch.equal(v,old["v"])
            evidence[name] = dict(mode=mode, historical_raw=old_index["images"][name], historical_visual=tensor_sha(old["v"]),
                                  visual=tensor_sha(v), prior=tensor_sha(cur["prior"]))
            vectors.append(v)
        save_features(dst/"features.pt",adapter,names,vectors)
        save_json(dst/"historical_parity.json",evidence)
        save_json(dst/"complete.json",dict(adapter=adapter,images=cur_index["images"],features=sha(dst/"features.pt"),
                  panel=panel,count=len(names),arm=arm,lock=run_hash,raw_complete_sha=done["panels"][panel],
                  reference_completion=reference_hash,reference_parity=sha(dst/"historical_parity.json"),
                  exact_reference_rows=len(evidence),reference_max_abs=0.0))
        proof[panel] = dict(complete_sha256=sha(dst/"complete.json"),features_sha256=sha(dst/"features.pt"))
        print(arm,panel,len(evidence),"exact",Counter(v["mode"] for v in evidence.values()),flush=True)
    save_json(target/"complete.json",dict(arm=arm,adapter=adapter,lock=run_hash,panels=proof,
              decode_completion=sha(run/"complete.json"),training_completion=sha(model/"complete.json"),
              baseline=STRICT,reference_lock=STRICT_ENV,reader=env["reader"],
              text_bank_digests={k:v for k,v in historical_manifest["score_inputs"].items() if k.endswith(".pt")},
              exact_reference_rows=200,script=sha(Path(__file__))))


if __name__ == "__main__":
    main(sys.argv[1])
