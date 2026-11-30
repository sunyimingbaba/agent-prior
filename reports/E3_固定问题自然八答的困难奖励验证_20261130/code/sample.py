"""Run image-only frozen R0 full trajectories with the original actual-input checks."""
from pathlib import Path
import hashlib
import sys
import torch
from layout import BASE, FIRST, ORIGINAL, ROOT, SOURCES, TRACE, QUERY, locked, read, save, sha

sys.path.insert(0, str(ORIGINAL / 'code'))
from shared import ASSETS, setup, table
from policy import policy, prompt
from train import r_format

sys.path.insert(0, str(FIRST / 'training'))
from common import pixels, tensor_sha
from batch import generate
sys.path.insert(0, str(TRACE))
from full_traces import trace_batch


@torch.inference_mode()
def main():
    lock = locked()
    setup()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    assert sha(ORIGINAL / 'R0/adapter/adapter_model.safetensors') == lock['adapter'] == read(ORIGINAL / 'initial.json')['adapter']
    model, proc = policy('R0')
    model.eval()
    template = prompt(proc, QUERY)
    assert hashlib.sha256(template.encode()).hexdigest() == lock['template']
    tb = table('train')
    digest = sha(ROOT / 'lock.json')
    for tag, folder in SOURCES.items():
        feedback = read(folder / 'feedback_verified.json')
        assert sha(ASSETS / 'ucm_scene_cls.pt') == feedback['classifier']
        assert sha(ASSETS / 'models/ViT-L-14.pt') == feedback['clip']
        out = ROOT / 'records' / tag
        out.mkdir(exist_ok=True, parents=True)
        files = {}
        for row in read(folder / 'inputs/rows.json'):
            name = row['image']
            p = out / (name + '.pt')
            rgb = row['rgb_sha256']
            fb = feedback['images'][name]
            assert (fb['feedback'],fb['rgb']) == (row['feedback'],rgb)
            im = pixels(tb, {k:row[k] for k in ('row','split','image','rgb_sha256')})
            assert tb['caption'][row['row']].as_py() == row['captions']
            expected = proc(text=[template], images=[im], return_tensors='pt')
            reference = dict(template=template, first_input_ids=expected.input_ids,
                             grid=expected.image_grid_thw, pixel_values_sha=tensor_sha(expected.pixel_values))
            rng = 301130000 + row['row'] * 1000
            if not p.exists():
                _, _, _, record = generate(trace_batch, model, proc, im, fb['feedback'], rng, reference)
                record.update(rgb=rgb, image=name, lock=digest, adapter=lock['adapter'], rng=rng, template=template,
                              format=[float(r_format(tr[0]['text'])) for tr in record['actions']])
                tmp = p.with_suffix('.pt.part')
                torch.save(record,tmp)
                tmp.replace(p)
            else:
                record = torch.load(p,map_location='cpu',weights_only=True)
            assert (record['rng'],record['rgb'],record['lock'],record['query'],record['template'],record['feedback']) == (
                rng,rgb,digest,QUERY,template,fb['feedback'])
            assert record['terminal_hidden'].shape == (8,3584) and torch.isfinite(record['terminal_hidden']).all()
            assert torch.equal(record['context_ids'][0],expected.input_ids)
            assert record['format'] == [float(r_format(tr[0]['text'])) for tr in record['actions']]
            assert record['pixel_values'] == reference['pixel_values_sha']
            files[name] = sha(p)
            print(tag,len(files),name,flush=True)
        assert len(files) == int(tag)
        save(out/'complete.json',dict(files=files,lock=digest,query=QUERY,adapter=lock['adapter'],
             torch=str(torch.__version__),gpu=torch.cuda.get_device_name(),cuda=torch.version.cuda))

if __name__ == '__main__':
    main()
