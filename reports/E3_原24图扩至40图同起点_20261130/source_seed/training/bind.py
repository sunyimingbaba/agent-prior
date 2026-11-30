from pathlib import Path
import hashlib
import json

HOME = Path(__file__).resolve().parents[1]
BASE = HOME.parent
ORIGINAL = BASE / 'second_answer_5090_20261124'
FIRST = BASE / 'image_only_pair_reward_20261128/first_round'
TRACE = BASE / 'source_transfer_2h_20261125/code'
POOL = BASE / 'aftertool_joint_pool_20261127/scoring/code'
ARCHIVE = BASE / 'image_only_candidates_20261130'
PANELS = {'98': BASE / 'joint_answer_pairs_20261127/fresh98',
          '118': BASE / 'hard_reward_calibration_20261127/followup_pool'}
REWARD = BASE / 'hard_reward_calibration_20261127/code/reward.py'


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def save(path, values):
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_suffix(path.suffix+'.part')
    part.write_text(json.dumps(values, ensure_ascii=False, allow_nan=False, indent=2)+'\n')
    part.replace(path)


def seal():
    inputs = HOME / 'inputs'
    manifest = read(inputs/'manifest.json')
    assert all(sha(inputs/f)==h for f,h in manifest['files'].items())
    original_lock = read(FIRST/'inputs/train_lock.json')
    old = read(ARCHIVE/'lock.json')
    assert sha(FIRST/'training/common.py') == old['common']
    assert sha(FIRST/'training/batch.py') == old['batch']
    assert sha(TRACE/'full_traces.py') == old['sampler']
    assert sha(REWARD) == original_lock['redistribution']
    assert sha(POOL/'pool_reader.py') == old['reader']
    assert sha(ORIGINAL/'R0/adapter/adapter_model.safetensors') == old['adapter'] == original_lock['starts']['a']
    original_files = read(BASE/'aftertool_joint_pool_20261127/training/train_lock.json')['historical']['a']
    assert all(sha(ORIGINAL/f)==h for f,h in original_files.items())
    sources = {str(p):sha(p) for p in (ARCHIVE/'lock.json',FIRST/'inputs/train_lock.json', REWARD,
             ORIGINAL/'initial.json', BASE/'aftertool_joint_pool_20261127/training/train_lock.json',
             *[f/'feedback_verified.json' for f in PANELS.values()],
             *[f/'inputs/manifest.json' for f in PANELS.values()],
             *[ARCHIVE/'records'/tag/'complete.json' for tag in PANELS])}
    files = {p.name:sha(p) for p in Path(__file__).parent.glob('*') if p.is_file()}
    result = dict(inputs=sha(inputs/'manifest.json'),adapter=old['adapter'], sources=sources, code=files,
                  query=old['query'], template=old['template'], seed_source="hashed_R0_candidate_record_rng", source_rng=sha(inputs/'source_rng.json'), optimizer='AdamW', lr=5e-6)
    path = HOME/'training_lock.json'
    if path.is_file():
        assert read(path)==result
    else:
        save(path,result)
    return result
