"""Bind the frozen UCM result to the predeclared independent panel and original four policies."""
from pathlib import Path
import hashlib,json
ROOT=Path(__file__).resolve().parents[1];SELECT=ROOT.parent;STAGE=SELECT.parent
def read(f):return json.loads(f.read_bytes())
def sha(f):
    with f.open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()
def save(f,d):
    v=json.dumps(d,ensure_ascii=False,indent=2)+'\n'
    if f.exists():assert f.read_text()==v
    else:f.write_text(v)
def main():
    p=ROOT/'inputs/manifest.json';spec=read(p)
    assert all(sha(ROOT/f)==h for f,h in spec['files'].items())
    tests=SELECT/'结果.json';valfile=SELECT/'validation/results/独立性核验.json'
    u=read(tests);v=read(valfile)
    assert sha(valfile)==spec['pixel_proof'] and all(z==0 for z in v['cross448_per_reason'].values())
    assert len(u['system_checks'])==4 and u['system_gain']==all(u['system_checks'].values())
    assert u['calibration']==sha(SELECT/'校准锁定.json')==spec['calibration']
    use=u['system_gain'] and v['eligible']==0
    z=dict(lock=sha(p),branch='first_round' if use else 'skip',system_gain=u['system_gain'],validation_eligible=v['eligible'],
           ucm_result=sha(tests),thresholds=spec['calibration'],first_priors_reused=False,source='self',tags=[],policies={})
    if use:
        for s in 'ab':
            for a in ('r2','strict'):
                tag=s+'_'+a;cp=STAGE/'first_round/models'/tag/'complete.json';m=read(cp)
                assert m['steps']==24 and m['lock']==spec['first_train']
                z['policies'][tag+'_none']=dict(adapter=m['final'],initial=m['initial'],proof=sha(cp))
        z['tags']=list(z['policies'])
        for name in ('cross_replication','semantic_fusion/cross448'):
            prev=read(STAGE/name/'inputs/gate.json')
            if prev.get('branch')=='first_round' and set(prev['policies'])==set(z['policies']):
                assert all(prev['policies'][k]['adapter']==v['adapter'] and prev['policies'][k]['proof']==v['proof'] for k,v in z['policies'].items())
                z.update(first_priors_reused=True,source=name,source_gate=sha(STAGE/name/'inputs/gate.json'));break
    save(ROOT/'inputs/gate.json',z);print(z['branch'],z['source'])
if __name__=='__main__':main()
