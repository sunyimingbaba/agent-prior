"""Compare terminal checkpoints in the visible training gallery with 176 background rows fixed."""
import argparse
from pathlib import Path
import hashlib
import json
import sys

import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[1]
OLD=ROOT.parent/'E3_原24图扩至40图同起点_20261130'
BANK_RECORD=ROOT.parent/'E3_先验选答的双向召回对照_20261130/training_signal/replay.json'
sys.path.insert(0,str(ROOT/'training'))
from evaluate import evaluate


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def measure(matrix,gold):
    all_six={k:float(v.mean()) for k,v in evaluate(matrix,gold).items()}
    return dict(mR=float(np.mean(list(all_six.values()))),**all_six)


def main(bank):
    bank_hash=sha(bank)
    assert bank_hash==read(BANK_RECORD)['bank_npz_sha256']
    gallery=OLD/'inputs/gallery.npz'
    roster=OLD/'inputs/roster.json'
    manifest=read(ROOT/'inputs/manifest.json')['files']
    assert sha(gallery)==manifest['gallery.npz'] and sha(roster)==manifest['roster.json']
    training=read(roster)['rows']
    rows=np.array([r['gallery_index'] for r in training])
    names=[r['image'] for r in training]
    assert len(set(rows))==40
    with np.load(bank) as b, np.load(gallery) as g:
        captions=b['features'][g['visible_ids']].astype(np.float64)
        indices=g['visible_ids']
        assert g['images'][rows].tolist()==names and np.array_equal(b['even'],g['even_mask'])
        gold=g['gold']
        frozen=g['sim']
        np.testing.assert_allclose(g['strict_visual'].astype(np.float64)@captions.T,frozen,atol=1e-12,rtol=0)
    assert frozen.shape==gold.shape==(216,260)
    results={'inputs':dict(gallery=sha(gallery),visible_text_bank=bank_hash,roster=sha(roster)),
             'visible_caption_ids':indices.tolist(),'varying_image_rows':len(rows),'frozen_background_rows':len(gold)-len(rows),
             'all_frozen':measure(frozen,gold),'batches':{}}
    for batch in 'abc':
        arms={}
        for arm in ('new_baseline','margin'):
            folder=ROOT/'batch'/batch/'fit/outputs'/arm
            path=folder/'features.pt'
            meta=read(folder/'complete.json')
            assert sha(path)==meta['features']
            features=torch.load(path,weights_only=True,map_location='cpu')
            assert features['images']==names and features['adapter']==meta['adapter']
            scores=features['features'].double().numpy()@captions.T
            matrix=frozen.copy()
            matrix[rows]=scores
            arms[arm]=dict(sha256=meta['features'],adapter=meta['adapter'],training_gallery=measure(matrix,gold))
        results['batches'][batch]=arms
    results['pooled']={a:{k:float(np.mean([v[a]['training_gallery'][k] for v in results['batches'].values()]))
                       for k in results['all_frozen']} for a in ('new_baseline','margin')}
    path=Path(__file__).with_suffix('.json')
    path.write_text(json.dumps(results,indent=2,allow_nan=False)+'\n')
    print({a:round(v['mR']*100,3) for a,v in results['pooled'].items()})
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('bank',type=Path)
    main(p.parse_args().bank)
