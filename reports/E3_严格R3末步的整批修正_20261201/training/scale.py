"""Recover the historical AdamW displacement from saved strict40 step 40."""
from pathlib import Path
import hashlib
import json
import torch
from safetensors import safe_open

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT.parent / "joint_extended40_20261130/models/strict"
INITIAL = "9a9fbe8faf472d0091b14da48357daeebde07409a810b427eddf092a992fb266"


def sha(path):
    with path.open("rb") as fp:
        return hashlib.file_digest(fp, "sha256").hexdigest()


def save(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".part")
    temp.write_text(json.dumps(obj, allow_nan=False, ensure_ascii=False, indent=2) + "\n")
    temp.replace(path)


def main():
    resume = MODEL / "resume.pt"
    adapter = MODEL / "adapter/adapter_model.safetensors"
    history = MODEL / "steps.json"
    done = json.loads((MODEL / "complete.json").read_text())
    assert sha(adapter) == done["final"] == INITIAL and sha(history) == done["scores"]
    state = torch.load(resume, map_location="cpu", weights_only=True, mmap=True)
    assert json.loads(json.dumps(state["history"])) == json.loads(history.read_text()) and state["history"][-1]["step"] == 40
    assert state["history"][-1]["before_weights"] != state["history"][-1]["after_weights"]
    group, = state["opt"]["param_groups"]
    beta1, beta2 = group["betas"]
    assert not group["amsgrad"] and not group["maximize"] and group["lr"] == 5e-6
    lr, decay = group["lr"], group["weight_decay"]
    norm2 = 0.
    count = 0
    with safe_open(str(adapter), framework="pt") as archive:
        for (name, weight), index in zip(state["weights"].items(), group["params"], strict=True):
            assert torch.equal(weight, archive.get_tensor(name.replace(".default.", ".")))
            s = state["opt"]["state"][index]
            t = int(s["step"])
            assert t == done["updates"]
            moment = s["exp_avg"].double() / (1 - beta1 ** t)
            denom = (s["exp_avg_sq"].double() / (1 - beta2 ** t)).sqrt() + group["eps"]
            # w_after = (1-lr*wd)*w_before - lr*m_hat/(sqrt(v_hat)+eps).
            # Reconstruct displacement in float64 without subtracting nearby parameters.
            displacement = (moment.div_(denom).add_(weight.double(), alpha=decay)).mul_(-lr / (1 - lr * decay))
            norm2 += displacement.square().sum().item()
            count += weight.numel()
    save(ROOT / "scale.json", dict(source=str(resume), source_sha256=sha(resume), adapter_sha256=INITIAL,
         history_sha256=sha(history), step=40, optimizer_step=t, lr=lr, betas=group["betas"], eps=group["eps"],
         weight_decay=decay, trainable_elements=count, tensors=len(group["params"]), l2=norm2**.5,
         before_hash=state["history"][-1]["before_weights"], after_hash=state["history"][-1]["after_weights"],
         method="Analytical float64 inversion of saved final parameters and bias-corrected AdamW moments. The penultimate snapshot was not stored; this scale excludes per-operation fp32 rounding."))
    print((ROOT / "scale.json").read_text())


if __name__ == "__main__":
    main()
