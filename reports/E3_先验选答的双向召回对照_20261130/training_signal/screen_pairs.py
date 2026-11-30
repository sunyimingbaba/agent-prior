"""Training-only feasibility: find complete pairs offering visible, non-tied preference changes."""
from pathlib import Path
from collections import defaultdict
import argparse
import numpy as np

from replay import HERE, ROWS, digest, gold_mask, read, redistribute, save, visible_scores
from independent.select_jointly import choose
from select_and_evaluate import load_panel, reciprocal_ranks


def main(cache, scores_path):
    with np.load(cache / "bank.npz") as b:
        panels = [load_panel(tag, cache, scores_path, b["features"]) for tag in ROWS]
        even = b["even"]
    panel = {"rows":sum((p["rows"] for p in panels), []), "scores":sum((p["scores"] for p in panels), []),
             "sims":np.concatenate([p["sims"] for p in panels]), "ids":np.concatenate([p["ids"] for p in panels])}
    ids = panel["ids"]
    hidden = np.zeros_like(even)
    hidden[ids] = True
    hidden[even] = False
    hidden[ids[:, 0]] = False
    choices, visible = choose(panel, even, hidden)
    by_pair = defaultdict(list)
    signal = {}
    for i, (r, z, d) in enumerate(zip(panel["rows"], panel["scores"], choices)):
        by_pair[r["pair"]].append(i)
        if d["strict"] == d["new"]:
            continue
        neg = ~even
        neg[r["native_ids"]] = False
        neg[hidden] = False
        alt = [k for k in r["alt_ids"] if not hidden[k]]
        rr = reciprocal_ranks(panel["sims"][i], alt, neg)
        ab = np.array(z["text_scores"])[:, :4]
        ab = ab[:, ::2] - ab[:, 1::2]
        base = np.array(z["r2"])
        top = base == base.max()
        weak = ab.min(1)
        cnt = (ab>0).sum(1)
        strict = redistribute(base, np.where((cnt*top.sum()>cnt[top].sum())|top, weak, weak.min()), rr)
        a, n = d["strict"], d["new"]
        assert a == int(strict.argmax())
        if strict[a] > strict[n]:
            signal[i] = d["visible_mR_gain"]
    def pair_order(key):
        members = by_pair[key]
        return (-sum(i in signal for i in members), -round(sum(signal.get(i,0.) for i in members),12),
                tuple(sorted(panel["rows"][i]["rgb_sha256"] for i in members)))
    for ix in by_pair.values():
        assert len(ix)==2 and {panel["rows"][i]["side"] for i in ix}=={0,1}
    picked = sorted(by_pair,key=pair_order)[:12]
    selected = sorted((i for pair in picked for i in by_pair[pair]),key=lambda j:panel["rows"][j]["rgb_sha256"])
    # Reset all rows to strict in the same 216-image gallery. Only the 24 selected
    # training groups can move in this second, ordered pass.
    captions = np.unique(ids)
    captions = captions[~hidden[captions]]
    gold = gold_mask(ids,captions)
    gallery = panel["sims"][np.arange(len(ids)),[d["strict"] for d in choices]][:, captions].copy()
    before = visible_scores(gallery,gold)
    current = before.copy()
    trial = []
    for i in selected:
        d = choices[i]
        winner = d["strict"]
        best = current.copy()
        for k in d["allowed"]:
            gallery[i] = panel["sims"][i,k,captions]
            v = visible_scores(gallery,gold)
            if (v[1:]>=current[1:]-1e-12).all() and v[0]>best[0]+1e-12:
                best, winner = v, k
        gallery[i] = panel["sims"][i,winner,captions]
        trial.append(dict(image=d["image"],pair=d["pair"],strict=d["strict"],new=winner,
                          same_as_initial_screen=winner==d["new"],gain=float(best[0]-current[0])))
        current = best
    save(HERE / "screened_pairs.json",dict(scope="training-only development screen; one R0 A candidate draw",
        inputs=[digest(x) for x in ROWS.values()],gallery_images=len(ids),candidate_pairs=len(by_pair),
        initially_signal_images=len(signal),initially_signal_pairs=sum(any(i in signal for i in v) for v in by_pair.values()),
        selected_pairs=picked,selected_images=[dict(image=panel["rows"][i]["image"],rgb=panel["rows"][i]["rgb_sha256"],
            pair=panel["rows"][i]["pair"],initial_non_tied_gain=signal.get(i,0.)) for i in selected],
        confirmation_same_draw=trial,visible_before=before.tolist(),visible_after=current.tolist()))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("cache",type=Path)
    p.add_argument("scores",type=Path)
    a=p.parse_args()
    main(a.cache,a.scores)
