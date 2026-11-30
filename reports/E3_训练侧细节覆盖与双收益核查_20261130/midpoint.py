"""Build the midpoint of the two effective LoRA updates and verify it on every layer."""
import argparse
import hashlib
import json
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file


def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read(p):
    return json.loads(p.read_bytes())


def main(previous, output):
    dirs = [previous / "models" / k for k in ("strict","new")]
    meta = [read(d/"complete.json") for d in dirs]
    assert meta[0]["initial"] == meta[1]["initial"] and meta[0]["train"] == meta[1]["train"]
    assert meta[0]["steps"] == meta[1]["steps"] == 24
    hashes = ["41ce494494f57c0fcdc5cf3025002be5e60d4d20d46576a87953a5f402073e9c",
              "a24d0fd1bd70bad4320da9cc5d9c0337bce2b9d8ca28efe5c87b0f2b98d5f45c"]
    configs = [read(d/"adapter/adapter_config.json") for d in dirs]
    cfg = configs[0]
    assert cfg == configs[1] and (cfg["r"],cfg["lora_alpha"],cfg["bias"]) == (32,64,"none")
    assert not any(cfg.get(k) for k in ["use_dora","use_rslora","fan_in_fan_out","modules_to_save","alpha_pattern","rank_pattern"])
    paths = [d/"adapter/adapter_model.safetensors" for d in dirs]
    assert [sha(p) for p in paths] == hashes == [m["final"] for m in meta]
    src = [safe_open(str(p), framework="pt",device="cpu") for p in paths]
    assert set(src[0].keys()) == set(src[1].keys())
    modules = sorted({k.rsplit(".lora_",1)[0] for k in src[0].keys()})
    assert len(modules)==292 and len(src[0].keys())==584
    out = {}
    gen = torch.Generator().manual_seed(301130)
    worst = 0.
    for m in modules:
        ka, kb = m+".lora_A.weight", m+".lora_B.weight"
        a = [h.get_tensor(ka) for h in src]
        b = [h.get_tensor(kb) for h in src]
        out[ka], out[kb] = torch.cat(a, dim=0), torch.cat(b, dim=1)
        x = torch.randn((3,a[0].shape[1]), dtype=torch.float64,generator=gen)
        target = sum((x @ aa.double().T) @ bb.double().T for aa,bb in zip(a,b))
        observed = (x @ out[ka].double().T) @ out[kb].double().T
        torch.testing.assert_close(observed,target,rtol=1e-11,atol=1e-13)
        worst = max(worst,float((target-observed).abs().max()))
    folder = output/"adapter"
    folder.mkdir(parents=True, exist_ok=True)
    ckpt = folder/"adapter_model.safetensors"
    if not ckpt.exists():
        tmp = ckpt.with_suffix(".part")
        save_file(out,str(tmp),metadata={"format":"pt"})
        tmp.replace(ckpt)
    with safe_open(str(ckpt), framework="pt") as final:
        assert set(final.keys())==set(out)
        assert all(torch.equal(final.get_tensor(k),t) for k,t in out.items())
    (folder/"adapter_config.json").write_text(json.dumps(dict(cfg,r=64),indent=2)+"\n")
    result=dict(source_adapters=hashes,initial=meta[0]["initial"],roster_sha256=meta[0]["train"],mix=[0.5,0.5],
                modules=len(modules),max_test_error=worst,final=sha(ckpt),config=sha(folder/"adapter_config.json"))
    (output/"complete.json").write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(result))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("previous",type=Path)
    p.add_argument("output",type=Path)
    a=p.parse_args()
    torch.set_num_threads(2)
    main(a.previous,a.output)
