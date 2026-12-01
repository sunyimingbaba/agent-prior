"""Collect compact scoring inputs and compare each digest with the server before scoring."""
import argparse
import base64
import hashlib
import io
import json
from pathlib import Path
import shlex
import subprocess
import sys
import tarfile

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
REMOTE='/private/AGSE_E3_1_rebuild_20261112/protected_preference40_20261201'


def sha(b):return hashlib.sha256(b).hexdigest()


def save(p,b):
    p.parent.mkdir(parents=True,exist_ok=True)
    if p.exists():assert p.read_bytes()==b,p
    else:
        f=p.with_suffix(p.suffix+'.part');f.write_bytes(b);f.replace(p)


def main(helper):
    def remote(cmd):
        return subprocess.check_output([sys.executable,helper,cmd])
    def fetch(files):
        raw=remote(f'cd {REMOTE} && tar -czf - {shlex.join(files)} | base64 -w0')
        with tarfile.open(fileobj=io.BytesIO(base64.b64decode(raw,validate=True)),mode='r:gz') as t:
            assert set(t.getnames())==set(files) and len(t.getnames())==len(files) and all(v.isfile() for v in t)
            return {n:t.extractfile(n).read() for n in files}
    head=['training_seal.json','endpoint_comparison.json','evaluation/verified/complete.json']
    data=fetch(head)
    trained=json.loads(data['training_seal.json']);end=json.loads(data['endpoint_comparison.json'])
    cert=json.loads(data['evaluation/verified/complete.json'])
    assert cert['scorer']==sha((HERE/'audit_episodes.py').read_bytes())
    assert (cert['images'],cert['arm_images'])==(200,400)
    assert cert['training_seal']==sha(data['training_seal.json']) and cert['endpoint_sha256']==end['sha256']
    assert trained['protocol']==cert['protocol']==sha((ROOT/'事前协议.md').read_bytes())
    assert trained['pairs']==cert['pairs']==sha((ROOT/'pairs.json').read_bytes())
    save(HERE/'assets/verified.json',data[head[2]])
    checked={f'{REMOTE}/{p}':sha(b) for p,b in data.items()}
    result={}
    for a in ('rank','protected'):
        actual=end['sha256'][a];path=f'holdout/runs/{a}'
        checked[f'{REMOTE}/models/{a}/adapter/adapter_model.safetensors']=actual
        paths=['complete.json','roster.json','manifest.json','features/complete.json'];panels=('110','66','24')
        for panel in panels:
            paths.extend([f'records/{panel}/complete.json',f'features/{panel}/features.pt',f'features/{panel}/complete.json',f'features/{panel}/historical_parity.json'])
        names=[f'{path}/{f}' for f in paths]+[f'evaluation/verified/{a}/{p}/behavior_checked.json' for p in panels]
        data=fetch(names)
        checked.update({f'{REMOTE}/{p}':sha(b) for p,b in data.items()})
        target=HERE/'assets'/a
        for f in paths[:3]:save(target/f,data[f'{path}/{f}'])
        assert sha((target/'complete.json').read_bytes())==cert['arm_completion'][a]
        feature_proof=json.loads(data[path+'/features/complete.json'])
        assert feature_proof['exact_reference_rows']==200 and feature_proof['decode_completion']==cert['arm_completion'][a]
        save(target/'feature_index.json',data[path+'/features/complete.json'])
        out={}
        for p in panels:
            proof=cert['panels'][a][p];d=target/p;bt=data[f'evaluation/verified/{a}/{p}/behavior_checked.json']
            assert sha(bt)==proof['behavior']
            save(d/'behavior_checked.json',bt)
            for rel,label,field in [(f'records/{p}/complete.json','raw_complete.json','panel_completion'),
                                    (f'features/{p}/complete.json','feature_complete.json','feature_completion'),
                                    (f'features/{p}/features.pt','features.pt','features')]:
                b=data[f'{path}/{rel}'];assert sha(b)==proof[field];save(d/label,b)
            feature_check=json.loads((d/'feature_complete.json').read_bytes())
            raw_check=json.loads((d/'raw_complete.json').read_bytes())
            parity=data[f'{path}/features/{p}/historical_parity.json']
            assert feature_check['images']==raw_check['images'] and feature_check['raw_complete_sha']==proof['panel_completion']
            assert feature_check['features']==proof['features'] and sha(parity)==feature_check['reference_parity']
            assert feature_check['reference_max_abs']==0 and feature_check['exact_reference_rows']==int(p)
            assert all(json.loads(parity)[r['image']]['visual']==r['visual_sha256'] for r in json.loads(bt))
            save(d/'historical_parity.json',parity)
            out[p]=dict(features_sha256=proof['features'],behavior_sha256=proof['behavior'],raw_completion=proof['panel_completion'])
        result[a]=dict(adapter=actual,panels=out)
    evidence=remote('sha256sum '+shlex.join(checked)).decode().splitlines()
    assert {p:h for h,p in (line.split(maxsplit=1) for line in evidence)}==checked
    initial='9a9fbe8faf472d0091b14da48357daeebde07409a810b427eddf092a992fb266'
    assert initial in end['sha256'].values()
    obj=dict(arms=result,initial=initial,protocol=trained['protocol'],pairs=trained['pairs'],unique_images=200,evaluated_arm_images=400,
             new_image_decodes=200*len({s for s in end['unique_decode_source'].values() if s in ('rank','protected')}),
             verified_remote_sha256=checked,training_seal=cert['training_seal'],raw_evidence=sha((HERE/'assets/verified.json').read_bytes()))
    save(HERE/'input_verification.json',(json.dumps(obj,indent=2)+'\n').encode())


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--helper',required=True);main(p.parse_args().helper)
