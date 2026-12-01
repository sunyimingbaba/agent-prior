"""One full-gallery, full-batch supervised LoRA correction on the deployed strict endpoint."""
from collections import Counter
import json
import os
from pathlib import Path
import sys
import numpy as np
import torch
from torch.nn import functional as F
from safetensors.torch import load_file
from scale import MODEL, ROOT, INITIAL, sha, save

SOURCE = ROOT.parent / "paired_rank20_20261201"
sys.path.insert(0, str(SOURCE / "training"))
import run as prior
from margin import FineReadout
from rank_directions import cutoff_loss

WEIGHT = "adapter_model.safetensors"
OUT = ROOT / "evidence"


def tensor_save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    prior.save_tensor(path, value)


def metric_vectors(visual, fine, rows, pairs):
    x = visual.detach().cpu().double().requires_grad_()
    gallery = fine.directions
    ix = torch.tensor([r["gallery_index"] for r in rows])
    assert len(set(ix.tolist())) == 40 and all(gallery.images[i] == r["image"] for i, r in zip(ix, rows))
    scores = gallery.frozen.index_copy(0, ix, x @ gallery.texts.T)
    i2t = cutoff_loss(scores, gallery.positive)
    t2i = cutoff_loss(scores.T, gallery.positive.T)
    rank = (i2t + t2i) / 2
    features = torch.stack([fine.targets[r["panel"]][r["image"]][:4] for r in rows]).double().view(40, 2, 2, -1)
    pairs_ix = torch.tensor([[m["index"] for m in p["members"]] for p in pairs])
    assert torch.equal(features[pairs_ix[:,0]], features[pairs_ix[:,1]].flip(2))
    margins = ((features[:,:,0] - features[:,:,1]) * x[:,None]).sum(-1)
    paired = margins[pairs_ix]
    weakest = torch.minimum(paired[:,0], paired[:,1])
    detail = F.softplus(-weakest / .02).mean()
    gr = torch.autograd.grad(rank, x)[0]
    gd = torch.autograd.grad(detail, x)[0]
    both = (paired.detach() > 0).all(1)
    recall = {k: float(v.mean()) for k, v in prior.evaluate(scores.detach().numpy(), gallery.positive.numpy()).items()}
    stats = dict(rank_loss=rank.item(), rank_i2t=i2t.item(), rank_t2i=t2i.item(), detail_loss=detail.item(),
                 mR=float(np.mean(list(recall.values()))), recall=recall, ab_correct=int((margins>0).sum()),
                 pair_wordings_correct=int(both.sum()), ab_by_wording=(margins>0).sum(0).tolist(),
                 paired_by_wording=both.sum(0).tolist(), margins=margins.detach().tolist())
    return stats, (gr, gd)


class Runner:
    def __init__(self):
        assert os.environ["CUBLAS_WORKSPACE_CONFIG"] == ":4096:8"
        prior.setup()
        torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.benchmark = False
        cfg = prior.seal()
        done = prior.read(MODEL / "complete.json")
        assert sha(MODEL / "adapter" / WEIGHT) == INITIAL == done["final"]
        self.model, self.proc = prior.policy("R0")
        self.named = {n:p.requires_grad_() for n,p in self.model.named_parameters() if ".lora_" in n}
        weights = load_file(str(MODEL / "adapter" / WEIGHT))
        self.base = {n:weights[n.replace(".default.", ".")] for n in self.named}
        assert len(self.base) == len(weights)
        for n,p in self.named.items():
            p.data.copy_(self.base[n])
        self.start_digest = prior.param_digest(self.named)
        assert self.start_digest == prior.read(MODEL / "steps.json")[-1]["after_weights"]
        self.rows = prior.read(SOURCE / "inputs/roster.json")["rows"]
        self.pairs = prior.read(SOURCE / "inputs/pairs.json")
        assert len(self.rows) == 40 and len(self.pairs) == 20
        assert sha(SOURCE / "inputs/roster.json") == done["train"]
        assert sorted(m["index"] for pair in self.pairs for m in pair["members"]) == list(range(40))
        for pair in self.pairs:
            for m in pair["members"]:
                row = self.rows[m["index"]]
                assert (row["image"],row["side"],row["pair"]) == (m["image"],m["side"],pair["pair"])
        self.fine = FineReadout()
        self.frozen = [(p,p._version) for p in [*self.model.parameters(), *self.fine.cup.parameters()] if not p.requires_grad]
        self.examples = []
        images = prior.table("train")
        for row in self.rows:
            assert row["split"] == "train"
            archive = prior.ARCHIVE / "records" / row["panel"] / (row["image"] + ".pt")
            assert sha(archive) == row["source_record_sha256"]
            src = torch.load(archive, map_location="cpu", weights_only=True)
            assert src["feedback"]==row["feedback"] and src["query"] == prior.QUERY
            image = prior.pixels(images, {k:row[k] for k in ("image","row","rgb_sha256","split")})
            sample = self.proc(text=[src["template"]], images=[image], return_tensors="pt")
            assert torch.equal(sample.input_ids, src["context_ids"][0])
            assert prior.tensor_sha(sample.pixel_values) == src["pixel_values"]
            self.examples.append((image, sample))
        self.scale = prior.read(ROOT / "scale.json")["l2"]
        assert self.scale > 0
        save(ROOT/"source_lock.json", dict(initial=INITIAL,source=sha(SOURCE/"training_lock.json"),
             scale=sha(ROOT/"scale.json"),roster=done["train"],pairs=sha(SOURCE/"inputs/pairs.json"),
             gallery=sha(SOURCE/"inputs/gallery.npz"),training_sha256={p.name:sha(p) for p in (ROOT/"training").glob("*") if p.is_file()},
             protocol=sha(ROOT/"实验口径.md"),pre_registration=sha(ROOT/"preregistered.json"),matched_policy=cfg["adapter"]))

    def generate(self, tag):
        obs = [self.fine.generate(self.model,self.proc,r,im,s) for r,(im,s) in zip(self.rows,self.examples)]
        visual = torch.stack([o["visual"] for o in obs])
        assert visual.shape == (40,768)
        tensor_save(OUT/tag/"greedy.pt", obs)
        tensor_save(OUT/tag/"visuals.pt", dict(images=[r["image"] for r in self.rows], visual=visual,
                    gallery_indices=[r["gallery_index"] for r in self.rows], weights_digest=prior.param_digest(self.named)))
        stats, signals = metric_vectors(visual,self.fine,self.rows,self.pairs)
        stats["decoded_tokens_histogram"] = dict(Counter(sum(map(len,o["actions"])) for o in obs))
        stats["tool_calls"] = sum(len(o["calls"]) for o in obs)
        stats["visuals_sha256"] = sha(OUT/tag/"visuals.pt")
        stats["greedy_sha256"] = sha(OUT/tag/"greedy.pt")
        save(OUT/tag/"metrics.json",stats)
        print(tag, {k:stats[k] for k in ("rank_loss","detail_loss","mR","ab_correct","pair_wordings_correct","decoded_tokens_histogram")},flush=True)
        return obs,stats,signals

    def gradient(self, obs, signal, tag):
        sums = {n:torch.zeros_like(p,device="cpu",dtype=torch.float64) for n,p in self.named.items()}
        verification = []
        for row,(image,sample),ev,upstream in zip(self.rows,self.examples,obs,signal):
            self.model.zero_grad(set_to_none=True)
            # Historical backward forms -(visual * direction). Thus -upstream is the positive objective VJP.
            item = dict(ev)
            info = self.fine.backward(self.model,row,image,type(sample)(dict(sample)),item,-upstream)
            assert torch.equal(item["replay"], item["hidden"]), (row["image"],info)
            for n,p in self.named.items():
                if p.grad is not None:
                    sums[n].add_(p.grad.detach().cpu())
            verification.append(dict(image=row["image"],exact_terminal=True, **info))
        self.model.zero_grad(set_to_none=True)
        assert prior.param_digest(self.named) == self.start_digest
        assert all(p.grad is None and p._version == v for p,v in self.frozen)
        save(OUT/"gradients"/(tag+".json"), verification)
        tensor_save(OUT/"gradients"/(tag+".pt"), sums)
        return sums

    def move(self, direction, displacement):
        norm2 = 0.
        for n,p in self.named.items():
            start = self.base[n]
            target = start.double().add_(direction[n], alpha=displacement).float()
            norm2 += (target.double()-start).square().sum().item()
            p.data.copy_(target)
        return norm2**.5


def norm(vec):
    return sum(v.square().sum().item() for v in vec.values())**.5


def main():
    root = Runner()
    obs, initial, (rank_signal, detail_signal) = root.generate("start")
    tensor_save(OUT/"gradients"/"visual_upstream.pt",dict(rank=rank_signal,detail=detail_signal))
    gradients = {tag:root.gradient(obs,signal,tag) for tag,signal in [("rank",rank_signal),("detail",detail_signal)]}
    norms = {k:norm(g) for k,g in gradients.items()}
    assert all(np.isfinite(v) and v>0 for v in norms.values())
    for tag,grad in gradients.items():
        for g in grad.values():
            g.div_(-norms[tag])
    rank,detail = gradients["rank"], gradients["detail"]
    cosine = sum((rank[n]*detail[n]).sum().item() for n in rank)
    for n in rank:
        detail[n].add_(rank[n])
    combined_norm = norm(detail)
    assert combined_norm > 0
    for v in detail.values():
        v.div_(combined_norm)
    save(OUT/"gradients"/"geometry.json",dict(norms=norms,cosine=cosine,unit_sum_l2=combined_norm,step_l2=root.scale,
         num_parameters=sum(v.numel() for v in rank.values()),cpu_accumulation="float64, one VJP per image per objective"))
    decision = dict(initial_sha256=INITIAL, initial_metrics=initial, arms={})
    for arm,direction in [("rank",rank),("joint",detail)]:
        trials = []
        result = dict(accepted=False,multiplier=0.,adapter=str(MODEL/"adapter"),sha256=INITIAL,actual_displacement=0.)
        for multiplier in (1.,.5,.25):
            label = {1.:"1",.5:"half",.25:"quarter"}[multiplier]
            displacement = root.move(direction, root.scale*multiplier)
            tag = arm+"_"+label
            _,stats,_ = root.generate(tag)
            gates = dict(rank_loss_down=stats["rank_loss"] < initial["rank_loss"], mR_up=stats["mR"]>initial["mR"]+1e-12)
            if arm=="joint":
                gates.update(detail_loss_down=stats["detail_loss"]<initial["detail_loss"], ab_preserved=stats["ab_correct"]>=initial["ab_correct"],
                             both_images_preserved=stats["pair_wordings_correct"]>=initial["pair_wordings_correct"])
            trials.append(dict(multiplier=multiplier,gates=gates,actual_displacement=displacement,tag=tag,metrics=stats))
            if all(gates.values()):
                directory = ROOT/"batches/a/models"/arm/"adapter"
                root.model.save_pretrained(directory)
                result=dict(accepted=True,multiplier=multiplier,adapter=str(directory),sha256=sha(directory/WEIGHT),actual_displacement=displacement)
                break
        result["trials"] = trials
        decision["arms"][arm]=result
        save(ROOT/"batches/a/models"/arm/"complete.json",result)
        print(arm,"accepted",result["accepted"],"multiplier",result["multiplier"],flush=True)
    assert all(p.grad is None and p._version == v for p,v in root.frozen)
    save(ROOT/"training_decision.json",decision)
    (ROOT/"training.done").touch()


if __name__ == "__main__":
    main()
