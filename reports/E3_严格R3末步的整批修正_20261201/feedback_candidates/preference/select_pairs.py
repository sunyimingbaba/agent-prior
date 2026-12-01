"""Form a matched training pair only when the frozen clean policy labels disagree on real actions."""
import hashlib
import json
from pathlib import Path

import torch

HERE=Path(__file__).resolve().parent
BASE=HERE.parents[2]
SOURCE=BASE/'feedback_candidates40_20261201'
ROSTER=BASE/'greedy_joint_rank40/inputs/roster.json'
CLEAN={'direct_eos','canonical_tool','readable_answer','readable_plain'}
TOL=1e-12


def read(p): return json.loads(p.read_bytes())


def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def load(p):return torch.load(p,map_location='cpu',weights_only=True)


def peak(rows):
    top=max(r['delta_mr'] for r in rows)
    return [r for r in rows if top-r['delta_mr']<=TOL]


def tdigest(tensor):
    return hashlib.sha256(tensor.detach().contiguous().numpy().tobytes()).hexdigest()


def main():
    eval_dir=SOURCE/'evaluation'; summary=read(eval_dir/'summary.json')
    scores=read(eval_dir/'slots.json'); assert sha(eval_dir/'slots.json')==summary['sources']['records']
    manifest=read(SOURCE/'samples/complete.json');raw_manifest=read(SOURCE/'raw/complete.json')
    assert sha(SOURCE/'samples/complete.json')==summary['sources']['samples']
    assert sha(SOURCE/'raw/complete.json')==manifest['raw'] and manifest['lock']==raw_manifest['lock']==summary['sources']['sampling_lock']
    roster=read(ROSTER)['rows'];assert sha(ROSTER)==summary['sources']['old_gallery']['roster']
    assert [r['image'] for r in scores]==[r['image'] for r in roster] and len(roster)==40
    reversals=[];eligible_anchors=[]
    for r,y in zip(roster,scores,strict=True):
        name=r['image'];rawf=SOURCE/'raw'/(name+'.pt');samplef=SOURCE/'samples'/(name+'.pt')
        assert raw_manifest['files'][name]==sha(rawf) and manifest['files'][name]==y['source']==sha(samplef)
        raw=load(rawf); sample=load(samplef)
        assert sample['raw_sha']==sha(rawf) and raw['lock']==sample['lock']==manifest['lock']
        assert r['split']=='train' and raw['image']==sample['image']==name and raw['rgb']==sample['rgb']==r['rgb_sha256']
        paths = []
        for i,(v,q,s) in enumerate(zip(raw['slots'],sample['quality'],y['slots'],strict=True)):
            assert s['slot']==i and v['historical_first_noise']==q['historical_first_noise']==s['historical_first_noise']
            sequence=[a['ids'] for a in v['actions']]
            assert q['category']==s['category'] and q['ids']==sequence
            paths.append(tuple(tuple(a) for a in sequence))
        candidate=[v for v in y['slots'] if v['category'] in CLEAN and not v['historical_first_noise']]
        tied=peak(candidate);win=tied[0];policy=y['clean']
        assert win['slot']==policy['rank'] and [v['slot'] for v in tied]==policy['rank_ties']
        strict=[v for v in candidate if v['delta_mr']>=-TOL and v['delta_correct']>max([0]+[t['delta_correct'] for t in tied])]
        assert [v['slot'] for v in strict]==policy['strict']
        if strict:
            gain=max(s['delta_correct'] for s in strict);other=peak([s for s in strict if s['delta_correct']==gain])[0]
            assert other['slot']==policy['joint']
            if paths[win['slot']]==paths[other['slot']]:continue
            kind='reversal'
        else:
            assert win['slot']==policy['joint']
            pool=[v for v in candidate if paths[v['slot']]!=paths[win['slot']]]
            if not pool:continue
            other=peak(pool)[0]
            if win['delta_mr']-other['delta_mr']<=TOL or win['correct']<other['correct']:continue
            kind='anchor'
        selected=[win,other];slots=[v['slot'] for v in selected]
        item=dict(image=name,kind=kind,rgb=r['rgb_sha256'],slots=slots,rank_chosen=0,joint_chosen=int(kind=='reversal'),
                  raw_sha256=sha(rawf),sample_sha256=sha(samplef),pixel_sha256=raw['pixel_sha'],
                  input_sha256=tdigest(raw['initial_input']),prefix_sha256=[[tdigest(t) for t in raw['slots'][i]['extra_prefix']] for i in slots],
                  paths=[paths[i] for i in slots],scores=selected)
        (reversals if kind=='reversal' else eligible_anchors).append(item)
    anchors=sorted(eligible_anchors,key=lambda v:v['rgb'])[:min(4,len(reversals))]
    result=dict(pairs=reversals+anchors,reversals=len(reversals),anchors=len(anchors),
        eligible_anchor_images=len(eligible_anchors),enabled=bool(reversals),
        protocol_sha256=sha(HERE/'事前协议.md'),sources=dict(
        roster=sha(ROSTER),raw=sha(SOURCE/'raw/complete.json'),samples=sha(SOURCE/'samples/complete.json'),
        score=sha(eval_dir/'summary.json'),slots=sha(eval_dir/'slots.json'),selector=sha(Path(__file__))))
    dest=HERE/'pairs.json'
    payload=(json.dumps(result,ensure_ascii=False,allow_nan=False,indent=2)+'\n').encode()
    if dest.exists():assert dest.read_bytes()==payload
    else:
        pending=dest.with_suffix('.partial');pending.write_bytes(payload);pending.replace(dest)
    print(len(reversals),len(anchors),len(eligible_anchors),sha(dest))


if __name__=='__main__':main()
