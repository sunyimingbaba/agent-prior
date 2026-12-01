"""Select previously registered protection disagreements and readable anchors from observed paths."""
import json
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'preference'))
from select_pairs import CLEAN, ROSTER, SOURCE, TOL, load, peak, read, sha, tdigest


def main():
    eval_dir=SOURCE/'evaluation'
    summary=read(eval_dir/'summary.json');scores=read(eval_dir/'slots.json')
    samp=read(SOURCE/'samples/complete.json');rawidx=read(SOURCE/'raw/complete.json')
    assert sha(eval_dir/'slots.json')==summary['sources']['records'] and sha(SOURCE/'samples/complete.json')==summary['sources']['samples']
    assert sha(SOURCE/'raw/complete.json')==samp['raw'] and samp['lock']==rawidx['lock']==summary['sources']['sampling_lock']
    roster=read(ROSTER)['rows'];assert sha(ROSTER)==summary['sources']['old_gallery']['roster']
    assert len(roster)==40 and [r['image'] for r in roster]==[y['image'] for y in scores]
    reversals=[];anchors=[]
    for row,y in zip(roster,scores):
        name=row['image'];sf=SOURCE/'samples'/(name+'.pt');rf=SOURCE/'raw'/(name+'.pt')
        assert samp['files'][name]==y['source']==sha(sf) and rawidx['files'][name]==sha(rf)
        sample,raw=load(sf),load(rf)
        assert raw['rgb']==sample['rgb']==row['rgb_sha256'] and row['split']=='train'
        assert raw['image']==sample['image']==name and raw['lock']==sample['lock']==samp['lock'] and sample['raw_sha']==sha(rf)
        paths=[]
        for i,(s,q,a) in enumerate(zip(y['slots'],sample['quality'],raw['slots'],strict=True)):
            assert q['category']==s['category'] and i==s['slot']
            assert s['historical_first_noise']==q['historical_first_noise']==a['historical_first_noise']
            path=[v['ids'] for v in a['actions']];assert q['ids']==path
            paths.append(path)
        good=[s for s in y['slots'] if s['category'] in CLEAN and not s['historical_first_noise']]
        eos=next(s for s in good if s['category']=='direct_eos')
        assert paths[eos['slot']]==[[151645]] and abs(eos['delta_mr'])<=TOL and eos['delta_correct']==0
        rank=peak(good)[0]
        protected=peak([s for s in good if s['delta_mr']>=-TOL and s['delta_correct']>=0])[0]
        assert rank['slot']==y['clean']['rank'] and protected['slot']==y['clean']['protected']
        if rank['delta_mr']>TOL and rank['delta_correct']<0 and paths[rank['slot']]!=paths[protected['slot']]:
            kind='reversal';other=protected
        elif rank['category'] in ('readable_answer','readable_plain') and rank['delta_mr']>TOL and rank['delta_correct']>=0:
            kind='anchor';other=eos
        else:
            continue
        slots=[rank['slot'],other['slot']];assert paths[slots[0]]!=paths[slots[1]]
        item=dict(image=name,kind=kind,rgb=row['rgb_sha256'],slots=slots,rank_chosen=0,protected_chosen=int(kind=='reversal'),
                  raw_sha256=sha(rf),sample_sha256=sha(sf),pixel_sha256=raw['pixel_sha'],input_sha256=tdigest(raw['initial_input']),
                  prefix_sha256=[[tdigest(t) for t in raw['slots'][i]['extra_prefix']] for i in slots],paths=[paths[i] for i in slots],
                  scores=[rank,other],eos=eos)
        (reversals if kind=='reversal' else anchors).append(item)
    used=sorted(anchors,key=lambda x:x['rgb'])[:min(4,len(reversals))]
    result=dict(pairs=reversals+used,reversals=len(reversals),anchors=len(used),eligible_anchor_images=len(anchors),
                enabled=bool(reversals),protocol_sha256=sha(HERE/'事前协议.md'),sources=dict(
                    roster=sha(ROSTER),raw=sha(SOURCE/'raw/complete.json'),samples=sha(SOURCE/'samples/complete.json'),
                    score=sha(eval_dir/'summary.json'),slots=sha(eval_dir/'slots.json'),selector=sha(Path(__file__)),
                    helper=sha(HERE.parent/'preference/select_pairs.py')))
    dest=HERE/'pairs.json';payload=(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False)+'\n').encode()
    if dest.exists():assert dest.read_bytes()==payload
    else:
        tmp=dest.with_suffix('.partial');tmp.write_bytes(payload);tmp.replace(dest)
    print(len(reversals),len(used),len(anchors),sha(dest))


if __name__=='__main__':main()
