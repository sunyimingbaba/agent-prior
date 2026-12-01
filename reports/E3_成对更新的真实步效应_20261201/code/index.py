"""Index the exact restart, branch evidence, code and training-only source chain."""
from pathlib import Path
import json
import hashlib

root=Path(__file__).resolve().parents[1]
source=root.parent/'paired_rank20_20261201'
def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(4<<20),b''):h.update(block)
    return h.hexdigest()
def listing(files,base):
    return {str(f.relative_to(base)):dict(bytes=f.stat().st_size,sha256=sha(f)) for f in sorted(files)}
artifacts=[*root.joinpath('code').glob('*.py'),*root.joinpath('code').glob('*.sh'),
           *root.joinpath('results').glob('*.json'),*root.joinpath('predictions').glob('*.pt'),
           root/'state19.pt',root/'诊断口径.md',root/'末步归因.md']
inputs=[source/'training_lock.json',source/'batches/a/models/pair/steps.json',
        source/'batches/a/models/pair/complete.json',source/'batches/a/pair_audit.json',
        source/'decode/runs/a/pair/records/pair/fit/features.pt']
out=dict(remote=str(root),files=listing(artifacts,root),original_train=str(source),sources=listing(inputs,source))
(root/'服务器索引.json').write_text(json.dumps(out,indent=2,ensure_ascii=False)+'\n')
