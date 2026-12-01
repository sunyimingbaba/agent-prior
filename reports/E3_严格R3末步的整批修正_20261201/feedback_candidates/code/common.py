from pathlib import Path
import hashlib
import json
import os

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT.parent
RAW = BASE / 'image_only_candidates_20261130'
GAL = BASE / 'greedy_joint_rank40/inputs'
VIS = BASE / 'candidate_joint_mr_20261130/features/data'
ORIGINAL = BASE / 'second_answer_5090_20261124'
ASSETS = Path('/private/AGSE_E1_20261110/legacy/assets')

def digest(p):
    with p.open('rb') as f: return hashlib.file_digest(f, 'sha256').hexdigest()

def read(p): return json.loads(p.read_bytes())

def save(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name+f'.{os.getpid()}.part')
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False)+'\n')
    tmp.replace(path)

def sealed():
    cfg = read(ROOT/'lock.json')
    assert all(digest(ROOT/k)==v for k,v in cfg['local'].items())
    for filename, expected in cfg['external'].items():
        assert digest(Path(filename)) == expected, filename
    return cfg

def rows(cfg):
    roster = read(GAL/'roster.json')['rows']
    assert len(roster)==40 and len(set(r['pair'] for r in roster))==20
    assert [r['image'] for r in roster] == cfg['images']
    assert all(r['split']=='train' for r in roster)
    return roster
