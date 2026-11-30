"""Check saved branch states and per-question continuous A/B margins without changing the decisions."""
from pathlib import Path
import hashlib
import json
import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[1]
MODEL=ROOT/'models/guard'


def read(p):
    return json.loads(p.read_bytes())


def write(p,obj):
    tmp=p.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj,indent=2,ensure_ascii=False,allow_nan=False)+'\n')
    tmp.replace(p)


def weight_digest(weights):
    h=hashlib.sha256()
    for n,p in weights.items():
        h.update(n.encode())
        h.update(p.contiguous().reshape(-1).view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def check_identical(a,b):
    if isinstance(a,torch.Tensor):
        assert a.dtype==b.dtype and torch.equal(a,b)
    elif isinstance(a,dict):
        assert list(a)==list(b)
        for k in a:check_identical(a[k],b[k])
    elif isinstance(a,(tuple,list)):
        assert len(a)==len(b)
        for x,y in zip(a,b):check_identical(x,y)
    else:
        assert a==b


def range_info(v):
    return dict(min=float(v.min()),median=float(np.median(v)),max=float(v.max()))


def main():
    from safetensors.torch import load_file
    complete=read(MODEL/'complete.json')
    steps=read(MODEL/'steps.json')
    roster=read(ROOT/'inputs/roster.json')['rows']
    with np.load(ROOT/'inputs/gallery.npz') as g:gallery=g['sim'].copy()
    out={}
    for s,r in zip(steps,roster):
        sim=np.load(MODEL/'trajectories'/(s['image']+'.npy'))
        gallery[r['gallery_index']]=sim[s['winner']]
        if not s['gate']:continue
        folder=MODEL/'trials'/str(s['step'])
        decision=read(folder/'decision.json')
        records={}
        for mode in ('strict','new'):
            proof=decision['trials'][mode]
            state=torch.load(folder/(mode+'_state.pt'),map_location='cpu',weights_only=True)
            assert weight_digest(state['weights'])==proof['weights']
            np.testing.assert_array_equal(state['selected_row'].numpy(),sim[proof['winner']])
            assert len(state['opt']['state'])==len(state['weights'])
            del state
            rows=torch.load(folder/(mode+'_greedy.pt'),map_location='cpu',weights_only=True)['rows']
            assert [x['image'] for x in rows]==[x['image'] for x in roster]
            margins=np.asarray([t['ab'] for t in rows]).ravel()
            assert (margins>0).tolist()==proof['correct']
            records[mode]=margins
        strict,joint=(records[k] for k in ('strict','new'))
        diff=joint-strict
        positives=np.flatnonzero(strict>0)
        worst=positives[np.argmin(diff[positives])]
        def label(i):return dict(image=roster[i//2]['image'],question='AB'[i%2],strict=float(strict[i]),joint=float(joint[i]),delta=float(diff[i]))
        out[s['step']]=dict(selected=decision['selected'],
          increased=int((diff>0).sum()),equal=int((diff==0).sum()),decreased=int((diff<0).sum()),
          all_delta=range_info(diff),strict_correct=int(len(positives)),
          strict_correct_min_margin=label(int(positives[np.argmin(strict[positives])])),
          strict_correct_min_joint_margin=label(int(positives[np.argmin(joint[positives])])),
          strict_correct_biggest_decrease=label(int(worst)),
          strict_correct_delta=range_info(diff[positives]),
          rows=[label(i) for i in range(48)])
    write(ROOT/'training_audit/margins.json',out)
    resume=torch.load(MODEL/'resume.pt',weights_only=True,map_location='cpu')
    assert json.loads(json.dumps(resume['history']))==steps and resume['lock']==complete['lock']
    np.testing.assert_array_equal(resume['gallery'].numpy(),gallery)
    assert weight_digest(resume['weights'])==steps[-1]['after_weights']
    exported=load_file(str(MODEL/'adapter/adapter_model.safetensors'))
    assert set(exported)=={n.replace('.default.','.') for n in resume['weights']}
    for n,w in resume['weights'].items():check_identical(w,exported[n.replace('.default.','.')])
    for endpoint in complete['endpoints']:
        origin=torch.load(ROOT.parent/'joint_selected24_20261130/models'/endpoint/'resume.pt',weights_only=True,map_location='cpu')
        for k in ['weights','opt','gallery']:check_identical(resume[k],origin[k])
        del origin
    write(ROOT/'training_audit/state.json',dict(steps=len(steps),trial_state_files=2*len(out),final_weights=steps[-1]['after_weights'],
          exact_export=True,exact_reconstructed_gallery=True,identical_endpoint_weights_optimizer_gallery=complete['endpoints']))


if __name__=='__main__':main()
