from pathlib import Path
import hashlib,json
ROOT=Path(__file__).resolve().parents[1]
def read(p):return json.loads(p.read_bytes())
def dump(p,value):
    p.parent.mkdir(exist_ok=True,parents=True)
    q=p.with_suffix('.part');q.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n');q.replace(p)
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as stream:
        for block in iter(lambda:stream.read(4<<20),b''):h.update(block)
    return h.hexdigest()
def canonical(c):
    return dict(c,target_modules=sorted(c['target_modules']))
