"""Bundle this frozen rerun and record the original files needed to reproduce it."""
from pathlib import Path
import hashlib
import json
import tarfile

root=Path(__file__).resolve().parents[1]
def sha(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
lock=json.loads((root/'lock.json').read_text())
assert (root/'complete').is_file() and (root/'audit/checks.json').is_file()
relative=[p for p in sorted(root.rglob('*')) if p.is_file() and p.relative_to(root).parts[0]!='archives'
          and p.name!='controller.lock' and '__pycache__' not in p.parts]
dest=root/'archives';dest.mkdir(exist_ok=True)
bundle=dest/'feedback_candidates40.tar.gz';tmp=bundle.with_suffix('.part')
files={str(p.relative_to(root)):sha(p) for p in relative}
with tarfile.open(tmp,'w:gz',compresslevel=6) as tar:
    for p in relative:tar.add(p,arcname=str(p.relative_to(root)))
tmp.replace(bundle)
with tarfile.open(bundle,'r:gz') as tar:
    assert {m.name for m in tar.getmembers()}==set(files)
    for m in tar.getmembers(): assert hashlib.file_digest(tar.extractfile(m),'sha256').hexdigest()==files[m.name]
index=dict(bundle=str(bundle),bytes=bundle.stat().st_size,sha256=sha(bundle),files=files,lock=sha(root/'lock.json'),
           dependencies=lock['external'],original_40=lock['records'],
           environment=dict(generator='/private/AGSE_E1_20261110/e1_prior_compat_20261111/venv/bin/python',
                            scorer='/private/AGSE_E1_20261110/legacy/env/bin/python'))
(dest/'index.json').write_text(json.dumps(index,indent=2,ensure_ascii=False)+'\n')
print(len(relative), bundle.stat().st_size, sha(bundle), flush=True)
