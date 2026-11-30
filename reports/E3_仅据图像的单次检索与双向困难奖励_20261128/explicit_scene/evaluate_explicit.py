"""Score the registered UCM comparison with frozen predictions and the fixed literal rule."""
from collections import defaultdict
from pathlib import Path

import numpy as np

from calibrate_explicit import ExplicitNames, HERE, OUTPUT, REGISTERED, read, save, sha
from score import ordered, rank_metrics
from image_inputs import FORM, FINE, IMAGE, ROOT, load
from image_metrics import metric, score_inputs


def mapped_labels(count, observations, rules, eligible):
    result = np.full(count, -1, dtype=int)
    assigned = {}
    for indices, sentences in observations:
        for idx, sentence in zip(indices, sentences, strict=True):
            label = rules.match(sentence)
            value = label if label in eligible else -1
            assert idx not in assigned or assigned[idx] == value
            assigned[idx] = value
            result[idx] = value
    return result


def conflict_mask(feedback, classes, supported, cutoff, labels):
    top = [item.split(", ")[0].rsplit(" (", 1) for item in feedback]
    image_id = np.array([classes.index(name) for name, confidence in top])
    high = np.array([float(confidence[:-1]) >= cutoff for name, confidence in top])
    good = high & np.isin(image_id, supported)
    return good[:, None] & (labels[None, :] >= 0) & (image_id[:, None] != labels[None, :])


def summarize(observations, units, baseline):
    conditions = ("real", "shuffled", "none")
    arms = ("strict", "r2")
    comparisons = [(f"{arm}_{cond}", None) for arm in arms for cond in conditions]
    comparisons += [(f"{arm}_real", f"{arm}_{control}") for arm in arms for control in ("shuffled", "none")]
    comparisons += [(f"strict_{c}", f"r2_{c}") for c in conditions]
    result = {}
    for a, b in comparisons:
        tag = f"{a}-{b}" if b else a
        result[tag] = {}
        for panel, clusters in units.items():
            measured = {}
            for k in observations[a, panel]:
                values = np.stack([observations[a, panel][k][seed] for seed in "ab"])
                if b:
                    values -= np.stack([observations[b, panel][k][seed] for seed in "ab"])
                stats = metric(values, clusters, panel == "extra164")
                if not b and a.endswith("_none"):
                    old = baseline[a][panel][k]
                    for field in ("mean", "seeds", "interval"):
                        np.testing.assert_allclose(old[field], stats[field], atol=1e-13, rtol=0)
                measured[k] = stats
            result[tag][panel] = measured
    return result


def main():
    lock = read(OUTPUT)
    assert lock["validation"]["passed"] and lock["protocol"] == REGISTERED == sha(HERE / "事前口径.md")
    assert lock["implementation"] == sha(HERE / "calibrate_explicit.py")
    manifest = read(IMAGE / "inputs/manifest.json")
    assert lock["scene_head"] == manifest["scene_head"]
    assert all(sha(ROOT.parent / f) == digest for f, digest in manifest["score_inputs"].items())
    rules = ExplicitNames(lock["classes"])
    official, fine, subix, banks, galleries = score_inputs()
    units = {"official": [r["image"] for r in official], "first106": [r["pair"] for r in fine],
             "extra164": [r["pair"] for r in galleries["extra"]]}
    proofs = read(IMAGE / "feedback_verified.json")["checks"]
    donor = read(ROOT / "scene_evidence/inputs/assignments.json")
    original = read(ROOT / "semantic_fusion/结果.json")["levels"]
    first = ROOT / "first_round/evaluation"
    scores = defaultdict(lambda: defaultdict(dict))
    counts = {}
    for p, rows in galleries.items():
        n = len(rows)
        valid = np.array(subix if p == "official" else list(range(n)))
        x = banks[p]["captions"].double().numpy()
        h = banks[p]["details"].double().numpy()
        pos = np.array([r["panel_positive_ids"] for r in rows])
        capids = mapped_labels(len(x), ((inds, r["captions"]) for inds, r in zip(pos, rows, strict=True)),
                               rules, lock["retained"])
        hard_indices = np.array([r["panel_de_ids"] for r in rows])[valid]
        fine_rows = fine if p == "official" else rows
        assert [rows[i]["image"] for i in valid] == [r["image"] for r in fine_rows]
        hardids = mapped_labels(len(h), ((idx, r["D"] + r["E"]) for idx, r in zip(hard_indices, fine_rows, strict=True)),
                                rules, lock["retained"])
        keys = [r["rgb_sha256"] for r in rows]
        assert set(donor[k] for k in keys) == set(keys)
        for condition in ("real", "shuffled", "none"):
            evidence = [proofs[donor[k] if condition == "shuffled" else k]["feedback"] for k in keys]
            def mask(labels):
                if condition == "none":
                    return np.zeros((n, len(labels)), bool)
                return conflict_mask(evidence, lock["classes"], lock["supported_images"], lock["image_cutoff"], labels)
            low, hard_low = mask(capids), mask(hardids)
            own = low[np.arange(n)[:, None], pos]
            detail = hard_low[valid[:, None], hard_indices]
            counts[p + "_" + condition] = dict(images=n, candidate_comparisons=n*n*5,
                named_caption_slots=int(np.sum(capids[pos]>=0)), positive_caption_slots=n*5,
                demoted_comparisons=int(low[:, pos.ravel()].sum()), demoted_positive_caption_slots=int(own.sum()),
                detail_pairs=len(valid)*2, named_detail_sentences=int(np.sum(hardids[hard_indices]>=0)),
                demoted_true_detail_sentences=int(detail[:, ::2].sum()), demoted_false_detail_sentences=int(detail[:, 1::2].sum()),
                differentially_demoted_pairs=int(np.count_nonzero(detail[:, ::2] != detail[:, 1::2])))
            for arm in ("r2","strict"):
                for seed in "ab":
                    base = first / "records" / f"{seed}_{arm}" / p
                    feature_file = base / "features.pt"
                    assert sha(feature_file) == read(base / "complete.json")["features"]
                    data = load(feature_file)
                    assert data["images"] == [r["image"] for r in rows]
                    visual = data["features"].double().numpy()
                    metrics = rank_metrics(rows, ordered(visual @ x.T, low), ordered(visual @ h.T, hard_low))
                    panels = {"official":np.arange(n), "first106":valid} if p == "official" else {"extra164":valid}
                    for panel, indices in panels.items():
                        for k, arr in metrics.items():
                            if panel == "first106" and k not in ("mrr", "DE"):
                                continue
                            if panel == "official" and k in ("mrr", "DE"):
                                continue
                            scores[arm + "_" + condition, panel][k][seed] = arr[indices]
    stats = summarize(scores, units, original)
    real = stats["strict_real-strict_none"]
    shuffled = stats["strict_real-strict_shuffled"]
    reward = stats["strict_real-r2_real"]
    checks = dict(official_real_lower=real["official"]["mR"]["interval"][0] > 0,
                  official_shuffled_lower=shuffled["official"]["mR"]["interval"][0] > 0,
                  extra_real=real["extra164"]["mR"]["mean"] > 0,
                  extra_shuffled=shuffled["extra164"]["mR"]["mean"] > 0,
                  DE_106=real["first106"]["DE"]["mean"] >= 0,
                  DE_164=real["extra164"]["DE"]["mean"] >= 0,
                  within_210=real["official"]["R1_within"]["mean"] >= 0,
                  within_164=real["extra164"]["R1_within"]["mean"] >= 0)
    reward_checks = dict(DE_106_lower=reward["first106"]["DE"]["interval"][0] > 0,
                         mrr_106=reward["first106"]["mrr"]["mean"] >= 0,
                         mR_210=reward["official"]["mR"]["mean"] >= 0)
    reward_checks.update({k+"_164": reward["extra164"][k]["mean"] >= 0 for k in ("DE", "mR", "mrr")})
    save(HERE / "结果.json", dict(calibration=sha(OUTPUT), implementation=sha(Path(__file__)),
                               stats=stats, trigger_counts=counts, joint_system_checks=checks,
                               joint_system_pass=all(checks.values()), reward_checks=reward_checks,
                               reward_pass=all(reward_checks.values())))


if __name__ == "__main__":
    main()
