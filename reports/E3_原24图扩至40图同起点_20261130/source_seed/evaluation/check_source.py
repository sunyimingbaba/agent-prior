"""Read historical candidate archives directly on the training server, independently of the training runner."""
import hashlib
import json
from pathlib import Path
import argparse
import torch


def main(run, output):
    roster=json.loads((run/'inputs/roster.json').read_text())['rows']
    verified={}
    for row in roster:
        image=row['image']
        p=run.parent/'image_only_candidates_20261130/records'/str(row['panel'])/(image+'.pt')
        with p.open('rb') as f:
            h=hashlib.file_digest(f,'sha256').hexdigest()
        r=torch.load(p,weights_only=True,map_location='cpu')
        assert h==row['source_record_sha256']
        assert (image,row['rgb_sha256'],row['feedback'])==(r['image'],r['rgb'],r['feedback'])
        verified[image]=dict(rng=int(r['rng']),sha256=h,rgb=r['rgb'])
    assert len(verified)==40
    assert {i:r['rng'] for i,r in verified.items()}==json.loads((run/'inputs/source_rng.json').read_text())
    output.write_text(json.dumps(verified,indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('run',type=Path)
    p.add_argument('output',type=Path)
    a=p.parse_args();main(a.run,a.output)
