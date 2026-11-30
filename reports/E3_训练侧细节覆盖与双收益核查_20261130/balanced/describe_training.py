"""Count which new online groups actually produced protected detail or extra ranking preferences."""
from pathlib import Path
import json


HERE = Path(__file__).resolve().parent
OLD = HERE.parents[1]/'E3_双收益24图同起点单次生成_20261130/training_audit'
def read(p):
    return json.loads(p.read_bytes())


def describe(root):
    out = {}
    for arm in ('strict','new'):
        steps=read(root/'models'/arm/'steps.json')
        assert len(steps)==24
        details=[]
        ranking=[]
        for r in steps:
            base,strict,winner=r['r2_slot'],r['strict_slot'],r['winner']
            correct=[sum(x>0 for x in item['ab']) for item in r['scores']]
            if correct[strict]>correct[base]:
                details.append(dict(step=r['step'], image=r['image'], r2_correct=correct[base],strict_correct=correct[strict]))
            if r['reward']!=r['strict']:
                assert winner!=strict and strict==base and correct[winner]>=correct[strict]
                ranking.append(dict(step=r['step'],image=r['image'],visible_mR_gain=r['visible_after'][0]-r['visible_before'][0]))
        out[arm]=dict(detail_train_groups=details,non_tied_extra_ranking_groups=ranking,nonzero_updates=sum(r['norm']>0 for r in steps))
    return out


if __name__ == '__main__':
    result={k:describe(f) for k,f in [('old24',OLD),('balanced24',HERE)]}
    (HERE/'训练信号核对.json').write_text(json.dumps(result,ensure_ascii=False,allow_nan=False,indent=2)+'\n')
