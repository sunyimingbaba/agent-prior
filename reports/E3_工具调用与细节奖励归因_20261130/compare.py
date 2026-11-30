"""Separate changes in tool routing from changes among actual answers on the same route."""
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch

OUT = Path(__file__).resolve().parent
OLD = OUT.parent / "E3_仅据图像的单次检索与双向困难奖励_20261128"
POOL = OUT.parent / "E3_回填后双收益训练图筛选_20261127/scoring"
sys.path.insert(0, str(OLD / "audit"))
from image_inputs import CONVERT, READOUT, image, load, read, sha, tables

KEYS = ("AB", "DE", "FG", "other_mrr", "tool")
ARMS = ("r2", "within_only", "route_only", "r3", "projected_fixed_route", "projected_top")

def winners(scores):
    hit = scores == scores.max()
    return hit / hit.sum()

def mixture(route_scores, answer_scores, called):
    old = winners(route_scores)
    result = np.zeros(len(old))
    for group in np.unique(called):
        mask = called == group
        result[mask] = old[mask].sum() * winners(answer_scores[mask])
    return result

def standardize(score):
    return (score - score.mean()) / (score.std(ddof=1) + 1e-8)

def one(step, signed, names):
    r2, r3, adv2, adv3 = [np.array(step[k]) for k in ("r2", "r3", "adv2", "adv3")]
    np.testing.assert_allclose(standardize(r2), adv2, atol=1e-12)
    np.testing.assert_allclose(standardize(r3), adv3, atol=1e-12)
    called = np.array([len(turns) > 1 for turns in step["actions"]])
    change = adv3 - adv2
    residual = change.copy()
    for group in np.unique(called):
        m = called == group
        residual[m] -= change[m].mean()
        assert abs(residual[m].mean()) < 1e-10
    projected = adv2 + residual
    # Projecting a group constant can introduce only roundoff between tied values.
    # Within each route projected = adv3 + constant, so use adv3 there for exact ties.
    weights = [mixture(r2, r2, called), mixture(r2, r3, called),
               mixture(r3, r2, called), mixture(r3, r3, called),
               mixture(r2, adv3, called)]
    hits = np.isclose(projected, projected.max(), rtol=0, atol=1e-12)
    weights.append(hits / hits.sum())
    for w, base in [(weights[0], r2), (weights[3], r3)]:
        np.testing.assert_allclose(w, winners(base), rtol=0, atol=1e-15)
    np.testing.assert_allclose(weights[1], weights[4], atol=1e-15)
    values = np.column_stack([(signed[:, j:j+2] > 0).mean(axis=1) for j in (0, 2, 4)]
                             + [np.mean(step["other_caption_rr"], axis=1), called])
    assert values.shape == (8, len(KEYS))
    levels = np.stack(weights) @ values
    within = ((levels[1] - levels[0]) + (levels[3] - levels[2])) / 2
    route = ((levels[2] - levels[0]) + (levels[3] - levels[1])) / 2
    np.testing.assert_allclose(within + route, levels[3] - levels[0], atol=1e-14)
    assert abs(within[-1]) < 1e-14
    return dict(**names, image=step["image"], levels=dict(zip(ARMS, levels.tolist())),
                within=within.tolist(), route=route.tolist(),
                changed=bool(np.abs(change).max()>1e-8),
                remaining=bool(np.abs(residual).max()>1e-8),
                original_energy=float(change@change), residual_energy=float(residual@residual),
                tool_slots=int(called.sum()))

@torch.inference_mode()
def main():
    protocol = OUT / "实验口径.md"
    assert sha(protocol) == "ef865a538cee59d73fc83775022a89642fff70f0fec0f96320aa80ebb40b83ed"
    vectors = POOL / "inputs/vectors.pt"
    assert sha(vectors) == read(POOL/"inputs/manifest.json")["compiled"]["vectors.pt"]
    fields = load(vectors)
    cases = read(POOL/"locks/training.json")["rows"]
    native = READOUT/"cup_native_trace.pt"
    assert sha(native) == read(READOUT/"proof.json")["trace"]
    reader = torch.jit.load(str(native), map_location="cpu").eval()
    db = tables()
    groups = []
    score_hashes = {}
    maxerr = 0.
    for seed in "ab":
        for arm in ("r2","strict"):
            folder = OLD/"first_round/models"/f"{seed}_{arm}"
            scores = folder/"steps.json"
            score_hashes[folder.name] = sha(scores)
            assert score_hashes[folder.name] == read(folder/"complete.json")["scores"]
            for case, step in zip(cases,read(scores), strict=True):
                name = case["image"]
                assert name == step["image"]
                trajectory = folder/"trajectories"/(name+".pt")
                assert sha(trajectory) == step["trajectory"]
                tr = load(trajectory)
                for turns, recorded in zip(tr["actions"],step["actions"],strict=True):
                    assert [t["ids"] for t in turns] == [t["ids"] for t in recorded]
                h, inverse = torch.unique(tr["terminal_hidden"].float(), dim=0, return_inverse=True)
                pixels = image(dict(image=name,row=case["row"],split=case["split"],rgb=case["rgb_sha256"]),db)
                feats = reader(CONVERT(pixels)[None].repeat(len(h),1,1,1),h)[inverse]
                sim = (feats.double() @ fields[name].double().T).numpy()
                signed = sim[:,::2]-sim[:,1::2]
                assert signed.shape == (8,6)
                logged = np.array(step["hard"])
                assert np.array_equal(signed[:,:2]>0, logged>0)
                maxerr = max(maxerr, np.abs(signed[:,:2]-logged).max())
                assert maxerr < 3e-4
                groups.append(one(step, signed, dict(seed=seed,arm=arm,pair=[case["cohort"],case["pair"]])))
    clusters = sorted({tuple(x["pair"]) for x in groups})
    images = sorted({x["image"] for x in groups})
    assert len(images)==24 and len(groups)==96
    draw = np.random.default_rng(271127).multinomial(len(clusters),np.full(len(clusters),1/len(clusters)),size=20000)
    by_image=defaultdict(list)
    for g in groups:
        by_image[g["image"]].append(g)
    assert all(len(gg)==4 for gg in by_image.values())
    ids = np.array([clusters.index(tuple(by_image[name][0]["pair"])) for name in images])
    def stats(key, baseline=None):
        def arr(g):
            vals = np.array(g["levels"][key] if key in ARMS else g[key])
            return vals if baseline is None else vals-g["levels"][baseline]
        values = np.array([np.mean([arr(g) for g in by_image[name]],axis=0) for name in images])
        draws = (draw[:,ids] @ values) / draw[:,ids].sum(1)[:,None]
        return {k:dict(mean=float(values[:,j].mean()),ci=np.quantile(draws[:,j],[.025,.975]).tolist()) for j,k in enumerate(KEYS)}
    levels = {a:stats(a) for a in ARMS}
    delta = {a:stats(a,"r2") for a in ARMS[1:]}
    proposed = delta["projected_fixed_route"]
    gate = (all(proposed[k]["mean"]>0 for k in ("DE","FG")) and
            any(proposed[k]["ci"][0]>0 for k in ("DE","FG")) and proposed["other_mrr"]["mean"]>=0)
    old = read(OLD/"first_round/behavior/未用于奖励的措辞.json")["summary"]
    for key in ("AB","DE","FG"):
        for label, arm in (("r2","r2"),("r3","r3")):
            assert abs(levels[arm][key]["mean"]-old[key][label]) < 1e-12
        np.testing.assert_allclose(delta["r3"][key]["ci"], old[key]["interval"], atol=1e-12)
    summary = dict(groups=len(groups),images=len(images),clusters=len(clusters),metrics=KEYS,
        prior_protocol=sha(protocol),scores=score_hashes,readout=sha(native),vectors=sha(vectors),
        code=sha(Path(__file__)),max_AB_error=float(maxerr),levels=levels,delta=delta,
        contribution={key:stats(key) for key in ("within","route")},advance=bool(gate))
    for name, subset in [("all",groups)]+[(s+'_'+a,[g for g in groups if g["seed"]==s and g["arm"]==a]) for s in "ab" for a in ("r2","strict")]:
        total=sum(g["original_energy"] for g in subset)
        summary.setdefault("advantage",{})[name]=dict(groups=len(subset),changed=sum(g["changed"] for g in subset),remaining=sum(g["remaining"] for g in subset),
                energy_retained=sum(g["residual_energy"] for g in subset)/total if total else None)
    for name,data in [("结果.json",summary),("逐组.json",groups)]:
        (OUT/name).write_text(json.dumps(data,indent=2,ensure_ascii=False,allow_nan=False)+"\n")

if __name__ == "__main__":
    torch.set_num_threads(3)
    main()
