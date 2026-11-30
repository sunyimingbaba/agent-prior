"""Verify every UCM and comparison pixel from its original Arrow and lock the independent roster."""
from collections import Counter
from pathlib import Path
import hashlib
import io
import json
import sys
import pyarrow as pa
from PIL import Image

ROOT=Path(__file__).resolve().parents[1]
SELECT=ROOT.parent
STAGE=SELECT.parent
REPORTS=STAGE.parent
ARROW=Path('/Users/botlv/cup-deploy-assets/arrow')
FINE=REPORTS/'E3_UCM多描述奖励同预算RFPO_20261124/inputs/panel.json'
RS=STAGE/'cross_replication/inputs/roster.json'
def read(p):return json.loads(p.read_bytes())
def dump(p,v):
    content=json.dumps(v,ensure_ascii=False,indent=2)+'\n'
    if p.exists(): assert p.read_text()==content,(p,'different locked bytes')
    else: p.write_text(content)
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def raw(split):
    f=ARROW/'ucm'/f'ucm_caption_karpathy_label_{split}.arrow'
    t=pa.ipc.open_file(pa.memory_map(str(f))).read_all();rows=[]
    for j in range(len(t)):
        name=t['path'][j].as_py(); captions=t['caption'][j].as_py()
        assert t['split'][j].as_py()==split and name.endswith('.tif') and len(captions)==5
        im=Image.open(io.BytesIO(t['image'][j].as_py())).convert('RGB')
        rows.append(dict(image=name,split=split,row=j,rgb=hashlib.sha256(im.tobytes()).hexdigest(),
                         scene_id=(int(Path(name).stem)-1)//100))
    return rows
def main():
    splits={s:raw(s) for s in ('train','val','test')}
    names={r['image']:r for part in splits.values() for r in part}
    assert len(names)==2100
    ub={s:{r['rgb'] for r in part} for s,part in splits.items()}
    fine=[r for r in read(FINE) if r['split']=='val']
    model=STAGE/'first_round/inputs/roster.json';ev=STAGE/'first_round/evaluation/inputs/roster.json'
    for row in fine+read(model)['rows']:
        one=names[row['image']]
        assert (one['rgb'],one['row'],one['split'])==(row['rgb_sha256'],row['row'],row['split'])
        assert row.get('scene_id',one['scene_id'])==one['scene_id']
    evaluation=read(ev)
    for y in evaluation:
        z=names[y['image']];assert tuple(z[k] for k in ('split','rgb','row'))==tuple(y[k] for k in ('split','rgb','row'))
    masks=dict(previous_val20={r['rgb_sha256'] for r in fine},formal210={r['rgb'] for r in evaluation if r['panel']=='official'},
               additional164={r['rgb'] for r in evaluation if r['panel']!='official'},all_original_ucm_train=ub['train'],
               previous_policy24={r['rgb_sha256'] for r in read(model)['rows']})
    assert list(map(len,[fine,masks['formal210'],masks['additional164'],masks['previous_policy24']]))==[20,210,164,24]
    rs_rows=read(RS)
    rs_source=ARROW/'rsitmd/rsitmd_caption_karpathy_label_test.arrow'
    t=pa.ipc.open_file(pa.memory_map(str(rs_source))).read_all();other=set()
    for r in rs_rows:
        j=r['row'];assert r['image']==t['path'][j].as_py()
        im=Image.open(io.BytesIO(t['image'][j].as_py())).convert('RGB');dig=hashlib.sha256(im.tobytes()).hexdigest()
        assert dig==r['rgb'] and dig not in other;other.add(dig)
    assert len(other)==448
    intersections={s:len(p&other) for s,p in {**ub,**masks}.items()}
    before=ub['val']-set.union(*masks.values())
    stage1=dict(val=len(splits['val']),unique_val=len(ub['val']),initial_exclusions={k:len(ub['val']&v) for k,v in masks.items()},
                before_threshold_calibration=len(before),rsitmd448_unique=len(other),cross_pixel_intersections=intersections,
                sources={str(p.relative_to(REPORTS)):sha(p) for p in [FINE,model,ev,RS]},
                original_arrows={str(p):sha(p) for p in [rs_source]+[ARROW/'ucm'/f'ucm_caption_karpathy_label_{s}.arrow' for s in splits]},
                plan=sha(ROOT/'独立验证事前口径.md'),cross_plan=sha(SELECT/'cross448/独立验证事前口径.md'))
    dump(ROOT/'inputs/母集与排重.json',stage1)
    dump(ROOT/'inputs/校准前验证清单.json',dict(rows=[r for r in splits['val'] if r['rgb'] in before]))
    if '--pre' in sys.argv:
        print(len(before),intersections);return
    lock_file=SELECT/'校准锁定.json';cal_file=SELECT/'训练与校准名册.json';lock=read(lock_file);cs=read(cal_file)
    assert sha(cal_file)==lock['roster']
    for key,values in [('image_confidence_calibration',set(cs['calibration_images'])),
                       ('text_confidence_calibration',{x['rgb'] for x in cs['calibration_text']})]:
        assert values.issubset(ub['val']);masks[key]=values
    allrows=[dict(**r,excluded_by=[k for k,values in masks.items() if r['rgb'] in values]) for r in splits['val']]
    eligible=[r for r in allrows if not r['excluded_by']]
    assert len({r['rgb'] for r in eligible})==len(eligible)
    dump(ROOT/'inputs/逐图排重名册.json',allrows);dump(ROOT/'inputs/合格面板.json',eligible)
    out=dict(original=len(allrows),after_old_panel_and_evaluations=len(before),eligible=len(eligible),
             validation_original_per_reason={k:len(ub['val']&v) for k,v in masks.items()},
             post_previous20_per_reason={k:len(before&v) for k,v in masks.items()},
             cross448_per_reason={k:len(other&v) for k,v in masks.items()},
             actual_image_calibration=lock['n_image_calibration'],actual_text_calibration=lock['n_text_calibration'],
             result='no_independent_validation_pixels' if not eligible else 'await_formal_gate',
             generation=0,independent_validation_metrics=0,
             hashes={str(p.relative_to(STAGE)):sha(p) for p in [cal_file,lock_file,ROOT/'inputs/合格面板.json',
                      ROOT/'inputs/逐图排重名册.json',ROOT/'inputs/校准前验证清单.json',ROOT/'inputs/母集与排重.json']})
    assert not any(out['cross448_per_reason'].values()),out['cross448_per_reason']
    dump(ROOT/'results/独立性核验.json',out)
    print(out['result'],len(eligible),out['validation_original_per_reason'])
if __name__=='__main__':main()
