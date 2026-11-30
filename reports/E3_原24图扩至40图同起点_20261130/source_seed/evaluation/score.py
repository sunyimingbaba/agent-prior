"""Validate the fixed image-to-source RNG map, actual training signal, and two holdout gates."""
import json
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
MAIN=ROOT.parent
sys.path.insert(0,str(MAIN/'evaluation'))
import score_holdout

read,sha=score_holdout.read,score_holdout.sha


def check_training():
    lock=read(ROOT/'training_lock.json')
    rng=read(ROOT/'inputs/source_rng.json')
    assert lock['source_rng']==sha(ROOT/'inputs/source_rng.json')
    assert lock['seed_source']=='hashed_R0_candidate_record_rng'
    assert lock['adapter']==read(MAIN/'training_lock.json')['adapter']
    roster=read(ROOT/'inputs/roster.json')['rows']
    eligible=read(ROOT/'inputs/eligibility.json')
    subset=set(eligible['added'])
    assert len(subset)==16 and len(rng)==len(roster)==40
    assert len(set(rng.values()))==40
    prior=read(HERE/'source_check.json')
    assert {name:rec['rng'] for name,rec in prior.items()}==rng
    assert {r['image'] for r in roster}==set(rng)
    indices=next(MAIN.parent.glob('E3_固定问题自然八答的困难奖励验证_*/indices'))
    sources={tag:read(indices/f'trajectories_{tag}.json')['files'] for tag in ('98','118')}
    for r in roster:
        assert prior[r['image']]['rgb']==r['rgb_sha256']
        assert prior[r['image']]['sha256']==r['source_record_sha256']==sources[str(r['panel'])][r['image']]
    arms={}
    for arm in ('strict','new'):
        base=ROOT/'models'/arm
        cp=read(base/'complete.json')
        assert cp['scores']==sha(base/'steps.json')
        rows=read(base/'steps.json')
        assert len(rows)==40
        hits={'original':0,'added':0}
        swaps={'original':0,'added':0}
        for i,(r,step) in enumerate(zip(roster,rows,strict=True)):
            name=r['image']
            assert (i+1,name,r['rgb_sha256'],rng[name])==(step['step'],step['image'],step['rgb'],step['rng'])
            subset_name='added' if name in subset else 'original'
            base_idx,strict_idx,joint_idx=step['r2_slot'],step['strict_slot'],step['winner']
            answers=[sum(m>0 for m in raw['ab']) for raw in step['scores']]
            assert len(answers)==8
            hits[subset_name]+=int(answers[strict_idx]>answers[base_idx])
            if step['reward']!=step['strict']:
                assert joint_idx!=strict_idx and step['visible_after'][0]>step['visible_before'][0]+1e-12
                assert all(t>=s for t,s in zip(step['scores'][joint_idx]['ab'],step['scores'][strict_idx]['ab']))
                swaps[subset_name]+=1
        arms[arm]=dict(actual_detail_improvements=hits,non_tied_joint_retrieval_changes=swaps,steps=cp['scores'])
    return arms


def main():
    for name in ('rows.json','roster.json','manifest.json'):
        assert sha(ROOT/'inputs'/name)==sha(MAIN/'inputs'/name)
    assert sha(MAIN/'evaluation/score_holdout.py')==read(MAIN/'evaluation/holdout/summary.json')['scorer']
    score_holdout.ROOT=ROOT
    score_holdout.HERE=HERE
    arms=check_training()
    score_holdout.compute()
    summary=read(HERE/'holdout/summary.json')
    gates={}
    for panel in ('176','24'):
        contrast=summary['panels'][panel]['contrasts']['new40-strict40']
        gates[panel]=bool(contrast['mR']['mean']>0 and contrast['DE']['mean']>=0)
    gates['actual_detail']=any(sum(x['actual_detail_improvements'].values())>0 for x in arms.values())
    gates['actual_extra_retrieval']=sum(arms['new']['non_tied_joint_retrieval_changes'].values())>0
    result=dict(gates=gates,eligible_for_formal=all(gates.values()),arms=arms,source_rng=sha(ROOT/'inputs/source_rng.json'),
                scorer=sha(Path(__file__)),holdout_summary=sha(HERE/'holdout/summary.json'),
                planned=sha(ROOT/'验证口径.md'))
    (HERE/'decision.json').write_text(json.dumps(result,indent=2)+'\n')


if __name__=='__main__':main()
