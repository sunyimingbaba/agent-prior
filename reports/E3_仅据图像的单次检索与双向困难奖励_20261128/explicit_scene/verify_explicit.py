"""Check mR from explicit caption slots using lexicographic tie probabilities."""
from pathlib import Path

import numpy as np

from calibrate_explicit import ExplicitNames, HERE, OUTPUT, load, read, save, sha
from verify import hits
from image_metrics import metric, score_inputs
from image_inputs import ROOT, IMAGE


def main():
    lock = read(OUTPUT)
    results = read(HERE / "结果.json")
    rules = ExplicitNames(lock["classes"])
    official, fine, subix, banks, galleries = score_inputs()
    tool = read(IMAGE / "feedback_verified.json")["checks"]
    donor = read(ROOT / "scene_evidence/inputs/assignments.json")
    checked = {}
    for p, rows in galleries.items():
        panel = "official" if p == "official" else "extra164"
        x = banks[p]["captions"].double().numpy()
        slots = [j for r in rows for j in r["panel_positive_ids"]]
        pred = np.array([rules.match(s) for row in rows for s in row["captions"]])
        values = {}
        for seed in "ab":
            f = ROOT / "first_round/evaluation/records" / f"{seed}_strict" / p / "features.pt"
            mat = (load(f)["features"].double().numpy() @ x.T)[:, slots]
            for c in ("none", "real", "shuffled"):
                conflict = np.zeros_like(mat, dtype=bool)
                for i, r in enumerate(rows):
                    k = r["rgb_sha256"]
                    desc = tool[donor[k] if c == "shuffled" else k]["feedback"]
                    name, prob = desc.split(", ")[0].rsplit(" (", 1)
                    label = lock["classes"].index(name)
                    if c != "none" and label not in (0,5) and float(prob.rstrip(")")) >= .30:
                        conflict[i] = np.isin(pred, lock["retained"]) & (pred != label)
                vectors = []
                for i in range(len(rows)):
                    correct = list(range(5*i, 5*i+5))
                    fwd = hits(mat[i], conflict[i], correct)
                    rev = [hits(mat[:, j], conflict[:, j], [i]) for j in correct]
                    vectors.append((fwd + np.mean(rev)) / 2)
                values[c, seed] = np.asarray(vectors)
        for c in ("none", "shuffled"):
            delta = np.stack([values["real", s] - values[c, s] for s in "ab"])
            clusters = [r["image"] if p == "official" else r["pair"] for r in rows]
            val = metric(delta, clusters, p == "extra")
            present = results["stats"]["strict_real-strict_" + c][panel]["mR"]
            for key in ("mean", "interval", "seeds"):
                np.testing.assert_allclose(val[key], present[key], rtol=0, atol=1e-13)
            checked[panel + "_real_minus_" + c] = val
    save(HERE / "整库mR复核.json", dict(source=sha(HERE / "结果.json"), implementation=sha(Path(__file__)),
                                      checked_conditions=12, comparisons=checked))


if __name__ == "__main__":
    main()
