"""Test whether a larger frozen training gallery exposes additional usable advantages."""
from pathlib import Path
import argparse
import numpy as np
from replay import HERE, POOL, ROWS, STAGE, TOL, advantages, baseline, digest, gold_mask, read, save, visible_scores


def main(cache):
    names = read(STAGE / "inputs/roster.json")["rows"]
    rows = {r["image"]: r for r in read(POOL / "rows.json")}
    target = [rows[r["image"]] for r in names]
    background = []
    vectors = []
    for tag, path in ROWS.items():
        panel = read(path)
        with np.load(cache / f"{tag}.npz") as data:
            np.testing.assert_array_equal(data["images"], [r["image"] for r in panel])
            assert digest(cache / f"{tag}.npz") == read(HERE.parent / "features" / f"{tag}.json")["npz_sha256"]
            vectors.extend(data["visual"][:, 0])
        background.extend(panel)
    rows = target + background
    assert len(rows) == len({r["rgb_sha256"] for r in rows}) == 240
    ids = np.array([r["native_ids"] for r in rows])
    with np.load(cache / "bank.npz") as b:
        pos = np.unique(ids)
        visible = pos[b["even"][pos] | np.isin(pos, ids[:, 0])]
        text = b["features"][visible].astype(float)
    gold = gold_mask(ids, visible)
    fixed = np.asarray(vectors).astype(float) @ text.T
    projection = read(HERE / "projection.json")
    result = {"gallery_images":len(rows), "trainable_groups":len(target),
              "visible_captions":len(visible), "background": "frozen R0 A, first candidate for 216 training images",
              "arms":{}}
    for arm in "ab":
        steps = read(STAGE / "models" / (arm + "_strict") / "steps.json")
        feats = cache / "training_signal" / (arm + ".npz")
        assert digest(feats) == projection["arms"][arm]["features"]
        with np.load(feats) as p:
            np.testing.assert_array_equal(p["images"], [r["image"] for r in target])
            sims = p["visual"].astype(float) @ text.T
        groups = [baseline(z) for z in steps]
        base = [a[2] for a in groups]
        gallery = np.concatenate([sims[np.arange(len(target)),base],fixed])
        before = visible_scores(gallery, gold)
        current = before.copy()
        changes = []
        for i in sorted(range(len(target)), key=lambda j:target[j]["rgb_sha256"]):
            scores, _, strict, allowed = groups[i]
            best = current.copy()
            winner = strict
            for slot in allowed:
                gallery[i] = sims[i,slot]
                v = visible_scores(gallery, gold)
                if v[0] > best[0] + TOL and (v[1:] >= current[1:] - TOL).all():
                    best, winner = v, slot
            gallery[i] = sims[i,winner]
            if winner != strict:
                swapped = scores.copy()
                swapped[[strict,winner]] = swapped[[winner,strict]]
                fmt = np.array(steps[i]["format"])
                gain = advantages(swapped + fmt) - advantages(scores + fmt)
                changes.append(dict(image=target[i]["image"],step=int(i+1),strict=int(strict),winner=int(winner),
                                    winner_advantage_gain=float(gain[winner]), max_advantage_delta=float(np.abs(gain).max()),
                                    mR_gain=float(best[0]-current[0])))
            current = best
        np.testing.assert_allclose(current, visible_scores(gallery,gold),rtol=0,atol=TOL)
        result["arms"][arm] = dict(before=before.tolist(),after=current.tolist(),changes=changes,
                                   changed_advantage_groups=sum(c["max_advantage_delta"]>1e-10 for c in changes))
    save(HERE / "expanded.json", result)


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("cache",type=Path)
    main(parser.parse_args().cache)
