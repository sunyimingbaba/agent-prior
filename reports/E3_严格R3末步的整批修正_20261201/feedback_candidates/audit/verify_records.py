"""Read-only CPU verification of the frozen 40-image trajectory and projection archive."""
from collections import Counter
import hashlib
import json
import math
import os
from pathlib import Path
import re
import sys

import numpy as np
import torch
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))
from quality import classify

EOS = [151645, 151643]
FIRST_TOOL = [151657, 22483, 4790, 1437, 151645]
HASH_TOKENIZER = "c0382117ea329cdf097041132f6d735924b697924d6f6fc3945713e96ce87539"
TOKENIZER = Path("/private/AGSE_E1_20261110/legacy/assets/models/Qwen2.5-VL-7B-Instruct/tokenizer.json")


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def load(path):
    return torch.load(path, weights_only=True, map_location="cpu")


def tensor_bytes(t):
    return t.detach().contiguous().view(torch.uint8).numpy().tobytes()


def identical(x, y):
    return x.shape == y.shape and x.dtype == y.dtype and torch.equal(x, y)


def tool_request(text):
    first = re.search(r"<tool_call>\s*([\w_]+)\s*(?:</tool_call>)?", text)
    return bool(first and first.group(1) == "scene_classify")


def verify_action(action, decoder):
    ids, logp, support = action["ids"], action["sampled_logp"], action["support"]
    assert 1 <= len(ids) == len(logp) == len(support) <= 64
    assert not set(ids[:-1]).intersection(EOS)
    assert ids[-1] in EOS or len(ids) == 64
    assert all(math.isfinite(p) and p <= 0.0 for p in logp)
    assert decoder.decode(ids, skip_special_tokens=True) == action["text"]
    for token, finite_ids in zip(ids, support):
        assert finite_ids.ndim == 1 and finite_ids.numel() >= 50 and finite_ids.dtype == torch.int32
        assert int(finite_ids[0]) >= 0 and (finite_ids[1:] > finite_ids[:-1]).all()
        assert bool((finite_ids == token).any())


def verify_first_action(action, original):
    assert action.keys() == original.keys()
    for k in action.keys() - {"support"}:
        assert action[k] == original[k], k
    assert len(action["support"]) == len(original["support"])
    assert all(identical(x, y) for x, y in zip(action["support"], original["support"]))


def verify_image(i, name, lock, raw_complete, projection_complete, decoder, archive_vectors, seeds_seen):
    binding = lock["records"][name]
    archived_path = ROOT.parent / "image_only_candidates_20261130/records" / binding["panel"] / (name + ".pt")
    raw_path = ROOT / "raw" / (name + ".pt")
    sample_path = ROOT / "samples" / (name + ".pt")
    assert digest(archived_path) == binding["sha256"]
    assert digest(raw_path) == raw_complete["files"][name]
    assert digest(sample_path) == projection_complete["files"][name]
    old, raw, sample = (load(p) for p in (archived_path, raw_path, sample_path))
    assert name == raw["image"] == old["image"] == sample["image"]
    assert sample["source_sha"] == raw["source_sha"] == binding["sha256"]
    assert raw["rgb"] == sample["rgb"] == old["rgb"]
    assert sample["raw_sha"] == raw_complete["files"][name]
    assert sample["lock"] == raw["lock"] == raw_complete["lock"]
    assert raw["feedback"] == old["feedback"] and raw["original_rng"] == old["rng"]
    assert raw["question"] == lock["question"] == old["query"] and old["adapter"] == lock["initial"]
    assert hashlib.sha256(old["template"].encode()).hexdigest() == lock["template"]
    assert raw["pixel_sha"] == old["pixel_values"] and raw["eos"] == EOS
    first = raw["initial_input"]
    assert identical(first, old["context_ids"][0])
    assert hashlib.sha256(tensor_bytes(first)).hexdigest() == old["image_input_token_hash"]
    assert first.shape[0] == 1 and first[0, -3:].tolist() == [151644,77091,198]
    assert raw["terminal_hidden"].shape == old["terminal_hidden"].shape and raw["terminal_hidden"].shape[0] == 8
    assert raw["terminal_hidden"].dtype == old["terminal_hidden"].dtype and torch.isfinite(raw["terminal_hidden"]).all()
    visual = sample["visual"]
    assert visual.is_floating_point() and visual.shape == (8, 768) and torch.isfinite(visual).all()
    norm_error = float((torch.linalg.vector_norm(visual.double(), dim=1) - 1).abs().max())
    assert norm_error < 1e-5
    assert len(raw["slots"]) == len(old["actions"]) == len(sample["quality"]) == 8
    transition = ("<tool_call>scene_classify</tool_call><|im_end|>\n"
                  "<|im_start|>user\n<result>" + old["feedback"] + "</result><|im_end|>\n"
                  "<|im_start|>assistant\n")
    count, classes = Counter(), Counter()
    by_hidden = {}
    for j, slot in enumerate(raw["slots"]):
        actions = slot["actions"]
        orig = old["actions"][j]
        verify_first_action(actions[0], orig[0])
        assert actions[0]["context"] == 0
        first_call = tool_request(orig[0]["text"])
        assert first_call == (len(orig) > 1) and slot["reused_whole"] == (not first_call)
        assert slot["historical_first_noise"] == (first_call and orig[0]["ids"] != FIRST_TOOL)
        count["first_actions"] += 1
        count["historical_first_noise"] += int(slot["historical_first_noise"])
        count["slots_with_continuation"] += int(first_call)
        assert 1 <= len(actions) <= 3
        assert len(slot["rendered"]) == len(slot["extra_prefix"]) == len(actions)-1
        assert len(slot["tool_dispatch"]) == len(actions)
        for turn, action in enumerate(actions):
            verify_action(action, decoder)
            count["checked_token_supports"] += len(action["ids"])
            expected_dispatch = tool_request(action["text"]) and turn < 2
            assert slot["tool_dispatch"][turn] == expected_dispatch == (turn + 1 < len(actions))
            if turn:
                seed = 412010000 + i * 1000 + j * 10 + turn
                assert action["context"] == turn and action["seed"] == seed and seed not in seeds_seen
                seeds_seen.add(seed)
                text_suffix = transition * turn
                assert slot["rendered"][turn-1] == text_suffix
                expected_suffix = decoder.encode(text_suffix, add_special_tokens=False).ids
                actual_prefix = slot["extra_prefix"][turn-1]
                assert actual_prefix.tolist() == [first[0].tolist() + expected_suffix]
                count["checked_chat_prefixes"] += 1
        if not first_call:
            assert identical(raw["terminal_hidden"][j], old["terminal_hidden"][j])
            assert identical(visual[j], archive_vectors[j])
            count["reused_hidden_and_visual"] += 1
        state_key = tensor_bytes(raw["terminal_hidden"][j])
        if state_key in by_hidden:
            assert identical(visual[j], visual[by_hidden[state_key]])
        by_hidden[state_key] = j
        ids = [a["ids"] for a in actions]
        q = classify(decoder, ids, slot["tool_dispatch"], EOS)
        q.update(reused_whole=slot["reused_whole"], ids=ids,
                 historical_first_noise=slot["historical_first_noise"], round_seeds=[a.get("seed") for a in actions])
        assert q == sample["quality"][j]
        classes[q["category"]] += 1
    return dict(counts=dict(count), categories=dict(classes), max_unit_norm_error=norm_error,
                raw_sha=raw_complete["files"][name], projection_sha=projection_complete["files"][name],
                historical_sha=binding["sha256"])


def main():
    torch.set_num_threads(1)
    lock_path = ROOT / "lock.json"
    lock = read(lock_path)
    assert lock["scope"] == "40 train images only" and len(set(lock["images"])) == len(lock["images"]) == 40
    assert lock["local"]["code/quality.py"] == digest(ROOT / "code/quality.py")
    assert set(lock["records"]) == set(lock["images"])
    assert digest(TOKENIZER) == HASH_TOKENIZER
    decoder = Tokenizer.from_file(str(TOKENIZER))
    raw_path, sample_path = ROOT / "raw/complete.json", ROOT / "samples/complete.json"
    raw_done, sample_done = map(read, (raw_path, sample_path))
    assert raw_done["lock"] == sample_done["lock"] == digest(lock_path) and raw_done["adapter"] == lock["initial"]
    assert sample_done["raw"] == digest(raw_path)
    assert set(raw_done["files"]) == set(sample_done["files"]) == set(lock["images"])
    archive_vectors = {}
    for panel in ("98","118"):
        bank = ROOT.parent / "candidate_joint_mr_20261130/features/data" / (panel+".npz")
        assert digest(bank) == lock["external"][str(bank)]
        names = {name for name in lock["images"] if lock["records"][name]["panel"] == panel}
        with np.load(bank) as data:
            row = {name:k for k,name in enumerate(data["images"].tolist())}
            vectors = data["visual"]
            for name in names:
                archive_vectors[name] = torch.from_numpy(vectors[row[name]].copy())
    counts, classes = Counter(), Counter()
    results, seeds = {}, set()
    for i, name in enumerate(lock["images"]):
        row = verify_image(i,name,lock,raw_done,sample_done,decoder,archive_vectors[name],seeds)
        results[name] = row
        counts.update(row["counts"])
        classes.update(row["categories"])
    assert counts["first_actions"] == sum(classes.values()) == 320
    assert counts["reused_hidden_and_visual"] == lock["first_no_tool"] == 173
    assert counts["historical_first_noise"] == lock["actual_first_call"]["mixed"] == 4
    assert counts["slots_with_continuation"] - counts["historical_first_noise"] == lock["actual_first_call"]["clean"] == 143
    assert counts["checked_chat_prefixes"] == len(seeds) and len(seeds) >= 147
    out = dict(lock_sha=digest(lock_path), audit_script=digest(Path(__file__)),
               raw_manifest=digest(raw_path), sample_manifest=digest(sample_path), tokenizer_sha=HASH_TOKENIZER,
               actual_unique_continuation_seeds=len(seeds), counts=dict(counts), categories=dict(classes),
               projection_check="Archived unchanged outputs checked exactly; new vectors checked for slot binding, finite unit norm, and consistency on identical hidden state within image.",
               per_image=results)
    dest = ROOT / "audit/checks.json"
    payload = (json.dumps(out,ensure_ascii=False,indent=2,allow_nan=False)+"\n").encode()
    if dest.exists():
        assert dest.read_bytes() == payload
    else:
        tmp = dest.with_name(f"checks.{os.getpid()}.part")
        tmp.write_bytes(payload)
        tmp.replace(dest)
    print(dict(counts),dict(classes),flush=True)


if __name__ == "__main__":
    main()
