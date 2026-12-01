"""Bind decode jobs to verified unique endpoints and expose the three exact feature partitions."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile

HERE=Path(__file__).resolve().parent
OUT=HERE.parent
ROOT=OUT.parent
BASE=ROOT.parent
STRICT=BASE/'joint_extended40_20261130/decode/runs/strict/records/strict'
PANELS=('110','66','24')
def read(p):return json.loads(p.read_bytes())
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def save(p,x):
    data=(json.dumps(x,indent=2,ensure_ascii=False,allow_nan=False)+'\n').encode()
    if p.exists():assert p.read_bytes()==data,p
    else:
        p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_suffix('.part');tmp.write_bytes(data);tmp.replace(p)
def main():
    for filename,h in read(OUT/'protocol.json')['files'].items():assert sha(OUT/filename)==h,filename
    assert sha(ROOT/'training_seal.json')==read(OUT/'protocol.json')['training_seal']
    assert (ROOT/'training.done').is_file()
    end=read(ROOT/'endpoint_comparison.json');mapping=end['unique_decode_source']
    strict_sha=end['sha256']['strict']
    assert set(mapping)=={'rank','protected'}
    for arm,src in mapping.items():
        proof=read(ROOT/'models'/arm/'complete.json')
        assert proof['final']==end['sha256'][arm]==sha(ROOT/'models'/arm/'adapter/adapter_model.safetensors')
        assert proof['initial']==strict_sha and proof['reference']==sha(ROOT/'ref.json')
        if src!=arm:
            assert src in ('strict','rank') and end['distance'][arm+'-'+src]['changed_tensors']==0
    save(OUT/'endpoint_map.json',dict(comparison=sha(ROOT/'endpoint_comparison.json'),training=sha(ROOT/'training_seal.json'),
                                      ref=sha(ROOT/'ref.json'),unique_decode_source=mapping,adapters=end['sha256']))
    libraries={}
    for arm in ('rank','protected'):
        source=mapping[arm]
        if source=='strict':
            libraries[arm]={'origin':'strict','adapter':end['sha256'][arm],'strict_reference':strict_sha,
                            'partitions':{p:str(STRICT/p) for p in PANELS}}
            continue
        if source!=arm:
            assert source in libraries
            libraries[arm]={**libraries[source],'origin':source,'adapter':end['sha256'][arm]}
            continue
        folder=OUT/'runs'/arm
        for cmd in ('decode.py','project.py'):
            subprocess.run([sys.executable,'-Bu',str(HERE/cmd),arm],check=True)
        assert (folder/'complete.json').is_file()
        files={}
        for p in PANELS:
            panel=folder/'features'/p
            f=panel/'features.pt';d=panel/'complete.json';raw=folder/'records'/p
            assert sha(f)==read(d)['features']
            bundle=OUT/'archives'/(arm+'_'+p+'.tar.gz');bundle.parent.mkdir(exist_ok=True)
            payload=[folder/'manifest.json',folder/'complete.json',folder/'features/complete.json',
                     panel/'historical_parity.json',d,f,*sorted(raw.glob('*'))]
            expected={str(v.relative_to(folder)):sha(v) for v in payload if v.is_file()}
            if not bundle.is_file():
                tmp=bundle.with_suffix('.part')
                with tarfile.open(tmp,'w:gz',compresslevel=5) as tar:
                    for rel in expected:tar.add(folder/rel,arcname=rel)
                tmp.replace(bundle)
            with tarfile.open(bundle,'r:gz') as tar:
                assert set(tar.getnames())==set(expected)
                assert all(hashlib.file_digest(tar.extractfile(k),'sha256').hexdigest()==digest for k,digest in expected.items())
            files[p]=dict(folder=str(panel),features=sha(f),complete=sha(d),raw_folder=str(raw),
                          raw_complete=sha(raw/'complete.json'),archive=str(bundle),archive_sha=sha(bundle))
        libraries[arm]=dict(origin=arm,adapter=end['sha256'][arm],partitions=files,
                            raw_complete=sha(folder/'complete.json'),manifest=sha(folder/'manifest.json'))
    save(OUT/'complete.json',dict(endpoint_map=sha(OUT/'endpoint_map.json'),protocol=sha(OUT/'protocol.json'),
                strict_reference=str(STRICT),arms=libraries,actual_images=200*len(set(mapping.values())-{'strict'})))

if __name__=='__main__':main()
