"""Summarize and verify locally retained evidence against persistent server files."""
import hashlib
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
MODEL=ROOT/'models/guard'


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def main():
    proof=read(MODEL/'complete.json')
    steps=read(MODEL/'steps.json')
    audit=read(ROOT/'training_audit/result.json')
    assert len(steps)==proof['steps']==24 and proof['scores']==sha(MODEL/'steps.json')
    assert sha(MODEL/'adapter/adapter_model.safetensors')==proof['final']==audit['arms']['guard']['final']
    assert proof['lock']==sha(ROOT/'training_lock.json') and proof['train']==sha(ROOT/'inputs/roster.json')
    assert all(s['gate']==sha(MODEL/'trials'/str(s['step'])/'decision.json') for s in steps if s['gate'])
    files={str(p.relative_to(ROOT)):{'bytes':p.stat().st_size,'sha256':sha(p)} for p in sorted(MODEL.rglob('*')) if p.is_file()}
    payload=dict(remote=str(ROOT),model=proof,training_roster=proof['train'],
      gallery=sha(ROOT/'inputs/gallery.npz'),audit=sha(ROOT/'training_audit/result.json'),
      heldout=ROOT.name+'/decode',files=files)
    (ROOT/'training_audit/archive.json').write_text(json.dumps(payload,ensure_ascii=False,indent=2)+'\n')


if __name__=='__main__':
    main()
