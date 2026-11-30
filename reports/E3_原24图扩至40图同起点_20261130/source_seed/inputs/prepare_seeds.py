import json,torch,hashlib
from pathlib import Path
d=Path(__file__).resolve().parent
records=d.parents[1]/'image_only_candidates_20261130/records'
rows=json.loads((d/'roster.json').read_bytes())['rows']
rng={}
for r in rows:
 f=records/str(r['panel'])/(r['image']+'.pt')
 assert hashlib.sha256(f.read_bytes()).hexdigest()==r['source_record_sha256']
 t=torch.load(f,weights_only=True,map_location='cpu')
 assert (t['image'],t['rgb'],t['feedback'])==(r['image'],r['rgb_sha256'],r['feedback'])
 rng[r['image']]=int(t['rng'])
assert len(rng)==40
p=d/'source_rng.json'
s=json.dumps(rng,ensure_ascii=False,indent=2)+'\n'
assert not p.exists() or p.read_text()==s
p.write_text(s)
