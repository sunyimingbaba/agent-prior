"""Immutable source bindings shared by generation and frozen retrieval scoring."""
from pathlib import Path
import hashlib
import json

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT.parent
ORIGINAL = BASE / 'second_answer_5090_20261124'
FIRST = BASE / 'image_only_pair_reward_20261128/first_round'
TRACE = BASE / 'source_transfer_2h_20261125/code'
SOURCES = {
    '98': BASE / 'joint_answer_pairs_20261127/fresh98',
    '118': BASE / 'hard_reward_calibration_20261127/followup_pool',
}
QUERY = 'Describe the visible features of this remote sensing image.'


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(4 << 20), b''):
            h.update(block)
    return h.hexdigest()


def save(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.part')
    tmp.write_text(json.dumps(obj, ensure_ascii=False, allow_nan=False, indent=2) + '\n')
    tmp.replace(path)


def locked():
    lock = read(ROOT / 'lock.json')
    for rel, digest in lock['files'].items():
        assert sha(ROOT / rel) == digest, rel
    for tag, folder in SOURCES.items():
        for rel, digest in lock['sources'][tag].items():
            assert sha(folder / rel) == digest, (tag, rel)
    assert sha(FIRST / 'training/batch.py') == lock['batch']
    assert sha(FIRST / 'training/common.py') == lock['common']
    assert sha(TRACE / 'full_traces.py') == lock['sampler']
    return lock
