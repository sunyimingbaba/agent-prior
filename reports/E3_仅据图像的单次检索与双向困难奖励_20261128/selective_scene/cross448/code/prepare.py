"""Freeze prospective RSITMD inputs, pixel exclusions, and the UCM ranking operator."""
from pathlib import Path
import json,hashlib
ROOT=Path(__file__).resolve().parents[1];SEL=ROOT.parent;STAGE=SEL.parent
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(p):return json.loads(p.read_bytes())
def main():
    cross=STAGE/'cross_replication';old=read(cross/'inputs/manifest.json')
    for n in ('roster.json','donors.json'):
        original=cross/'inputs'/n
        assert old['files']['inputs/'+n]==sha(original)
        (ROOT/'inputs'/n).write_bytes(original.read_bytes())
    files=sorted((ROOT/'code').glob('*.py'))+[ROOT/'code/queue.sh',ROOT/'独立验证事前口径.md',ROOT/'inputs/donors.json',ROOT/'inputs/roster.json']
    spec={k:old[k] for k in ('query','label','images','captions','overlap','donor_shift','prior_gallery','arrow','tool_cache','head','scorer_sources','external')}
    spec.update(cross_generator=sha(cross/'code/generate.py'),first_train=sha(STAGE/'first_round/inputs/train_lock.json'),
                pixel_proof=sha(SEL/'validation/results/独立性核验.json'),calibration=sha(SEL/'校准锁定.json'),
                classify=sha(SEL/'calibrate.py'),score_method=sha(SEL/'score.py'),ranking_protocol=sha(SEL/'事前口径.md'),
                amendment=sha(SEL/'文本覆盖补充口径.md'),files={str(p.relative_to(ROOT)):sha(p) for p in files})
    content=json.dumps(spec,ensure_ascii=False,indent=2)+'\n';p=ROOT/'inputs/manifest.json'
    if p.exists():assert p.read_text()==content
    else:p.write_text(content)
if __name__=='__main__':main()
