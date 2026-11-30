"""Track both original preferred/rejected candidate slots on their actual online trajectories."""
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
REPORTS = ROOT.parents[1]


def read(file):
    return json.loads(file.read_bytes())


def sha(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()


def analyze(log, roster):
    groups = []
    for step in log:
        item = roster[step['image']]
        if not item['strict_detail']:
            continue
        base, target = item['r2'], item['strict']
        count = [sum(x > 0 for x in row['ab']) for row in step['scores']]
        same = step['matches_original_tokens']
        state_same = step['matches_original_terminal']
        assert len(same) == len(state_same) == len(count) == 8
        groups.append(dict(image=step['image'], attribute=item['attribute'], source_base=base, source_target=target,
                           both_original_actions=bool(same[base] and same[target]),
                           both_original_states=bool(state_same[base] and state_same[target]),
                           current_hits_at_source_slots=[count[base], count[target]],
                           detail_gain_source_slots=bool(count[target] > count[base]),
                           detail_gain_actual_winners=bool(count[step['strict_slot']] > count[step['r2_slot']])))
    assert len(groups)==10
    same=[r for r in groups if r['both_original_actions']]
    return dict(rows=groups, original_pair_slots_observed=len(groups), both_original_actions=len(same),
                both_original_states=sum(r['both_original_states'] for r in groups),
                same_actions_and_source_slots_still_gain=sum(r['detail_gain_source_slots'] for r in same),
                same_actions_but_source_slots_lost_gain=sum(not r['detail_gain_source_slots'] for r in same),
                same_actions_slots_gain_but_actual_winners_do_not=sum(
                    r['detail_gain_source_slots'] and not r['detail_gain_actual_winners'] for r in same))


def main():
    source=REPORTS/'E3_原24图单步细节保护_20261130/扩充可行性/拟议清单.json'
    cfg=read(ROOT/'inputs/manifest.json')
    assert sha(source)==cfg['approved_selection']
    roster={r['image']:r for r in read(source)['rosters']['proposed']['selected_images']}
    result={'source':sha(source)}
    for arm in ('strict','new'):
        file=ROOT/'models'/arm/'steps.json'
        assert sha(file)==read(file.parent/'complete.json')['scores']
        result[arm]=analyze(read(file),roster)
    (HERE/'fixed_slots.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')


if __name__=='__main__':
    main()
