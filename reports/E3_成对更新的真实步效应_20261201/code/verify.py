"""Recompute all endpoint and perturbed scores on CPU from the real training-pair greedy traces."""
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[1];BASE=ROOT.parent;ORIG=BASE/'paired_rank20_20261201'
spec=importlib.util.spec_from_file_location('old_pair',ORIG/'training_audit/verify.py')
pair=importlib.util.module_from_spec(spec);spec.loader.exec_module(pair)
sha,read=pair.sha,pair.read

def main():
    record=read(ROOT/'results/branches.json')
    assert read(ROOT/'results/reconstruction.json')['exact_steps']==20
    before=record['before'];source_rows=read(ORIG/'inputs/roster.json')['rows']
    entry=read(ORIG/'batches/a/models/pair/steps.json')[-1]
    rows=[source_rows[m['index']] for m in entry['members']]
    assert [r['image'] for r in rows]==['805.tif','868.tif']
    with np.load(ORIG/'inputs/gallery.npz') as d:
        initial=d['sim'];gold=d['gold'];visible=d['visible_ids']
    pair.old.pool_reader.SCORING=pair.old.PANELS['98'];rd=pair.old.pool_reader.Reader()
    hard=[]
    for r in rows:
        src=pair.old.PANELS[r['panel']]/'inputs/vectors.pt'
        hard.append(torch.load(src,weights_only=True,map_location='cpu')[r['image']][:4].double().numpy().reshape(2,2,-1))
    hard=np.stack(hard);indices=[r['gallery_index'] for r in rows];texts=rd.features.numpy()[visible];evidence={}
    fit=ORIG/'decode/runs/a/pair/records/pair/fit/features.pt'
    endpoint=torch.load(fit,map_location='cpu',weights_only=True)
    for key,val in record.items():
        if key.startswith('sgd_fd_'):continue
        f=ROOT/'predictions'/(key+'.pt')
        assert sha(f)==val['prediction']
        traces=torch.load(f,map_location='cpu',weights_only=True)
        stored=[];verify=[]
        for r,t in zip(rows,traces):
            assert (t['image'],t['rgb'],t['query'])==(r['image'],r['rgb_sha256'],entry['members'][0]['query'])
            pixels=rd.native.preprocess(rd.rgb(rd.images,r))[None]
            with torch.no_grad():
                cpu=rd.native.img_embeds(pixels,agent_hidden=t['hidden'].float()[None])['image_feats'][0].double()
            actual=t['visual'].double()
            np.testing.assert_allclose(cpu.numpy(),actual.numpy(),atol=1e-5,rtol=1e-5)
            stored.append(actual.numpy());verify.append(cpu.numpy())
            if key=='combined':
                torch.testing.assert_close(endpoint['features'][endpoint['images'].index(r['image'])],t['visual'],atol=1e-5,rtol=0)
        close=pair.directions(np.stack(stored),hard,initial,gold,texts,indices)
        native=pair.directions(np.stack(verify),hard,initial,gold,texts,indices)
        frozen=pair.directions(np.stack(stored),hard,initial,gold,texts,indices,np.abs(before['bias']))
        for k in ('rank_loss','pair_loss'):
            np.testing.assert_allclose(close[k],val[k],atol=1e-13,rtol=1e-10)
        np.testing.assert_allclose(frozen['pair_loss'],val['frozen_center_pair_loss'],atol=1e-13,rtol=1e-10)
        evidence[key]=dict(predictions_sha256=sha(f),native_max_error=float(np.max(np.abs(np.array(verify)-stored))),
                           native_rank=float(native['rank_loss']),native_pair=float(native['pair_loss']))
    out=dict(endpoints=evidence,old_final_fit_features=sha(fit),old_final_match_images=[r['image'] for r in rows],
             trace_reconstruction=sha(ROOT/'results/reconstruction.json'),branches=sha(ROOT/'results/branches.json'))
    (ROOT/'results/independent.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')

if __name__=='__main__':main()
