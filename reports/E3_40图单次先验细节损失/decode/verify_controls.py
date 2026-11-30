"""Bind the six existing control policies to their verified per-image score inputs."""
import hashlib
import json
from pathlib import Path

import torch


ROOT=Path(__file__).resolve().parents[1]
OLD=ROOT.parent/'E3_原24图扩至40图同起点_20261130'


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def js(p):return json.loads(p.read_bytes())

def main():
    all_batches={}
    for b in 'abc':
        stage=OLD if b=='a' else OLD/'replication'/b
        all_batches[b]={}
        idx=js(stage/'decode/outputs/index.json')
        for arm in ('strict','new'):
            policy=js(stage/'models'/arm/'complete.json')
            files={}
            for name,n in [('official',210),('110',110),('66',66),('24',24)]:
                folder=stage/'formal/outputs'/arm if name=='official' else stage/'decode/outputs'/arm/name
                saved=js(folder/'archive_index.json')
                assert saved==idx[arm][name]
                p=folder/'features.pt';data=torch.load(p,weights_only=True,map_location='cpu')
                assert len(data['images'])==len(set(data['images']))==saved['images']==n
                assert saved['adapter']==policy['final']==data['adapter']
                assert saved['features']==sha(p) and saved['completion']==sha(folder/'complete.json')
                files[name]=dict(file=str(p.relative_to(ROOT.parent)),sha256=saved['features'],
                                 archive=saved['archive_path'],archive_sha256=saved['archive_sha256'])
            all_batches[b][arm]=dict(adapter=policy['final'],rows=policy['steps'],panels=files)
    assert len({x['adapter'] for d in all_batches.values() for x in d.values()})==6
    (ROOT/'decode/matched_control_index.json').write_text(json.dumps(all_batches,ensure_ascii=False,indent=2)+'\n')

if __name__=='__main__':main()
