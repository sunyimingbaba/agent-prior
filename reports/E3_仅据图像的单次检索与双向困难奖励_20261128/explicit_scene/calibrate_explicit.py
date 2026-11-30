"""Confirm the previously registered explicit-name rule on the locked UCM roster."""
from collections import Counter, defaultdict
from pathlib import Path
import json
import re
import sys

import numpy as np
from scipy.stats import beta

HERE = Path(__file__).resolve().parent
SELECTIVE = HERE.parent / "selective_scene"
sys.path.insert(0, str(SELECTIVE))
from calibrate import ASSETS, clip, key, load, read, sha, tables

REGISTERED = "9ee04d11845e4f2a1a961eb93aa2caf9c458178c3b329036a1855b8ddad41fb4"
OUTPUT = HERE / "校准决定.json"


def save(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n")


class ExplicitNames:
    def __init__(self, classes):
        self.rules = []
        for name in classes:
            words = name.split()
            last = words[-1]
            if last in ("buildings", "tanks"):
                words[-1] = last[:-1] + "s?"
            elif last in ("beach", "overpass"):
                words[-1] += "(?:es)?"
            elif last not in ("agricultural", "chaparral", "residential"):
                words[-1] += "s?"
            phrase = r"[\s\-‐‑‒–—]+".join(words)
            self.rules.append(re.compile(r"(?<![a-z0-9])" + phrase + r"(?![a-z0-9])"))

    def match(self, sentence):
        text = sentence.lower()
        matches = [i for i, rule in enumerate(self.rules) if rule.search(text)]
        return matches[0] if len(matches) == 1 and matches[0] not in (0, 5) else -1


def sentence_inventory(rules):
    # Different original strings may share a frozen token key. Check every such string.
    banks = tables()
    by_split = {}
    for split in ("train", "val"):
        captions = banks[split]["caption"].to_pylist()
        sentences = sorted({s for row in captions for s in row})
        tokens = clip.tokenize(sentences, context_length=61, truncate=True)
        by_token = defaultdict(set)
        for sentence, token in zip(sentences, tokens, strict=True):
            by_token[key(token)].add(rules.match(sentence))
        by_split[split] = by_token
    return by_split


def main():
    assert sha(HERE / "事前口径.md") == REGISTERED
    prior = read(SELECTIVE / "校准锁定.json")
    roster_path = SELECTIVE / "训练与校准名册.json"
    assert sha(roster_path) == prior["roster"]
    roster = read(roster_path)
    classes = load(ASSETS / "experiment_archive_2026-09/models_aux/ucm_scene_cls.pt")["classes"]
    rules = ExplicitNames(classes)
    by_split = sentence_inventory(rules)
    train, val = roster["fit"], roster["calibration_text"]
    assert len(train) == len({r["token"] for r in train}) == 1071
    assert len(val) == len({r["token"] for r in val}) == len({r["rgb"] for r in val}) == 123
    assert not {r["token"] for r in train} & {r["token"] for r in val}

    def matched(row, split):
        votes = by_split[split][row["token"]]
        assert len(votes) == 1, (row, votes)
        return next(iter(votes))

    triggered = Counter()
    correct = Counter()
    for row in train:
        prediction = matched(row, "train")
        if prediction >= 0:
            triggered[prediction] += 1
            correct[prediction] += prediction == row["label"]
    retained = [i for i in range(len(classes)) if triggered[i] >= 5 and correct[i] * 10 >= triggered[i] * 9]
    val_hits = [(p, row["label"]) for row in val if (p := matched(row, "val")) in retained]
    n = len(val_hits)
    good = sum(p == label for p, label in val_hits)
    lower = float(beta.ppf(0.05, good, n - good + 1)) if good else 0.0
    assert prior["image"]["cutoff"] == 0.30 and set(prior["supported"]) == set(range(21)) - {0, 5}
    result = dict(protocol=REGISTERED, implementation=sha(Path(__file__)), roster=sha(roster_path),
                  scene_head=sha(ASSETS / "experiment_archive_2026-09/models_aux/ucm_scene_cls.pt"),
                  image_calibration=sha(SELECTIVE / "校准锁定.json"), classes=classes,
                  n_train=len(train), n_validation=len(val), retained=retained, supported_images=prior["supported"],
                  image_cutoff=0.30, train_by_class={c: dict(seen=triggered[i], correct=correct[i])
                                                    for i, c in enumerate(classes)},
                  validation=dict(triggered=n, correct=good, lower95=lower, passed=n >= 30 and lower >= .90))
    save(OUTPUT, result)
    print(json.dumps(result["validation"]))


if __name__ == "__main__":
    main()
