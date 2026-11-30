"""Bind the intervention to the established 216-image trial."""
import hashlib,json
from pathlib import Path
STAGE = Path(__file__).resolve().parents[1]
BASE = STAGE.parent
CAND = BASE/'image_only_candidates_20261130'
ORIGINAL = BASE/'second_answer_5090_20261124'
PANELS = {'98':BASE/'joint_answer_pairs_20261127/fresh98','118':BASE/'hard_reward_calibration_20261127/followup_pool'}
QUERY='Describe the visible features of this remote sensing image.'
def read(p):return json.loads(p.read_bytes())
def sha(p):return hashlib.file_digest(p.open('rb'),'sha256').hexdigest()
def save(p,obj):
    p.parent.mkdir(exist_ok=True,parents=True)
    q=p.with_suffix('.part');q.write_text(json.dumps(obj,ensure_ascii=False,allow_nan=False,indent=2)+'\n');q.replace(p)
def locked():
    lock=read(STAGE/'lock.json'); parent=read(CAND/'lock.json')
    assert lock['candidate']==sha(CAND/'lock.json') and all(sha(STAGE/f)==h for f,h in lock['files'].items())
    assert all(sha(PANELS[tag]/f)==h for tag in PANELS for f,h in parent['sources'][tag].items())
    return lock,parent
