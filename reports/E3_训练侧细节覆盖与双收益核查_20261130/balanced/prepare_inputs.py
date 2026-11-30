"""Subselect the fixed 12-attribute cohort from the immutable 216-image training gallery."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def write(path, value):
    data = (json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2)+'\n').encode()
    if path.exists():
        assert path.read_bytes() == data, path
    else:
        path.write_bytes(data)


def main(old, screen, target):
    frozen = read(old/'inputs/manifest.json')
    assert sha(old/'inputs/manifest.json') == 'ebe3e1cab2a711f81eca6f8c2d747527331774ad0b11b77a6842956b1fe1a506'
    assert all(sha(old/'inputs'/k)==s for k,s in frozen['files'].items())
    target.mkdir(exist_ok=True,parents=True)
    selection = read(screen)['rosters']['distinct_attributes']
    cases = selection['selected_images']
    all_rows = {r['image']:r for r in read(old/'inputs/rows.json')}
    rows = [all_rows[c['image']] for c in cases]
    rgb = [r['rgb_sha256'] for r in rows]
    assert len(set(rgb))==len(rows)==24 and rgb==sorted(rgb)==[c['rgb'] for c in cases]
    attrs = {r['attribute'] for r in rows}
    assert len(attrs)==12 and len({r['pair'] for r in rows})==12
    for attr in attrs:
        match = [r for r in rows if r['attribute']==attr]
        assert len(match)==2 and {r['side'] for r in match}=={0,1} and len({r['pair'] for r in match})==1
    assert all(r['split']=='train' and r['attribute']==c['attribute'] and r['pair']==c['pair'] for r,c in zip(rows,cases))
    for f in ('rows.json','gallery.npz'):
        dest=target/f
        if not dest.exists():
            shutil.copyfile(old/'inputs'/f,dest)
        assert sha(dest)==frozen['files'][f]
    write(target/'roster.json',dict(rows=rows))
    files={f:sha(target/f) for f in ('rows.json','gallery.npz','roster.json')}
    manifest=dict(frozen, files=files, parent_manifest=sha(old/'inputs/manifest.json'),
                  screen=sha(screen), prepare_script=sha(Path(__file__)), attribute_count=len(attrs),
                  baseline_visible_mR_R1_I2T_R1_T2I=selection['visible_before'],
                  same_draw_visible_mR_R1_I2T_R1_T2I=selection['visible_after'])
    write(target/'manifest.json',manifest)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('old_stage',type=Path)
    p.add_argument('screen',type=Path)
    p.add_argument('output',type=Path)
    a=p.parse_args()
    main(a.old_stage,a.screen,a.output)
