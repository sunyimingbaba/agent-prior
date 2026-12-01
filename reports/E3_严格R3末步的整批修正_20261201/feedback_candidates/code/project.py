"""Project each real terminal hidden vector with the original CPU CUP implementation."""
from collections import Counter
import sys
import time
import numpy as np
import torch
from tokenizers import Tokenizer
from common import ROOT,RAW,VIS,ASSETS,ORIGINAL,digest,read,rows,save,sealed
from quality import classify
sys.path.insert(0,str(ORIGINAL/'code'))
from shared import rgb, setup, table
from readouts import load_model

class Decoder:
    def __init__(self):
        self.backend=Tokenizer.from_file(str(ASSETS/'models/Qwen2.5-VL-7B-Instruct/tokenizer.json'))
    def decode(self, ids, skip_special_tokens=False, **_):
        return self.backend.decode(list(ids),skip_special_tokens=skip_special_tokens)
    def convert_ids_to_tokens(self, value):
        if isinstance(value,(tuple,list)):return [self.backend.id_to_token(int(k)) for k in value]
        return self.backend.id_to_token(int(value))

@torch.inference_mode()
def main():
    lock=sealed();lock_sha=digest(ROOT/'lock.json')
    setup();assert torch.get_num_threads()==4
    native=load_model(False)
    train=table('train');tok=Decoder()
    orig={}
    for tag in ('98','118'):
        with np.load(VIS/(tag+'.npz')) as z:
            orig.update({n:torch.from_numpy(v.copy()) for n,v in zip(z['images'],z['visual']) if n in lock['records']})
    assert set(orig)==set(lock['images'])
    files={};rawfiles={};totals=Counter()
    for i,r in enumerate(rows(lock)):
        name=r['image'];fp=ROOT/'raw'/(name+'.pt')
        while not fp.exists():time.sleep(1)
        raw=torch.load(fp,map_location='cpu',weights_only=True)
        src=lock['records'][name]
        assert raw['source_sha']==src['sha256'] and raw['lock']==lock_sha
        raw_old=torch.load(RAW/'records'/src['panel']/(name+'.pt'),map_location='cpu',weights_only=True)
        assert len(raw['slots'])==8 and raw['rgb']==r['rgb_sha256']
        out=ROOT/'samples'/(name+'.pt')
        if not out.exists():
            pixels=native.preprocess(rgb(train,r))[None]
            vals=[];quality=[];local_cache={}
            for j,(slot,state) in enumerate(zip(raw['slots'],raw['terminal_hidden'])):
                state=state.float().contiguous();key=state.numpy().tobytes()
                if key not in local_cache:
                    local_cache[key]=native.img_embeds(pixels,agent_hidden=state[None])['image_feats'][0]
                val=local_cache[key]
                if slot['reused_whole']:
                    assert torch.equal(state,raw_old['terminal_hidden'][j].float())
                    assert torch.equal(val,orig[name][j]), (name,j,(val-orig[name][j]).abs().max().item())
                vals.append(val)
                ids=[a['ids'] for a in slot['actions']]
                q=classify(tok,ids,slot['tool_dispatch'],raw['eos'])
                q.update(historical_first_noise=slot['historical_first_noise'],reused_whole=slot['reused_whole'],
                         ids=ids,round_seeds=[a.get('seed') for a in slot['actions']])
                quality.append(q)
            visual=torch.stack(vals);assert visual.shape==(8,768) and torch.isfinite(visual).all()
            out.parent.mkdir(parents=True,exist_ok=True);tmp=out.with_suffix('.part')
            torch.save(dict(image=name,rgb=r['rgb_sha256'],quality=quality,visual=visual,raw_sha=digest(fp),
                            lock=lock_sha,source_sha=src['sha256']),tmp)
            tmp.replace(out)
        sample=torch.load(out,map_location='cpu',weights_only=True)
        assert sample['lock']==lock_sha and sample['raw_sha']==digest(fp) and sample['source_sha']==src['sha256']
        totals.update(dict(reused=sum(q['reused_whole'] for q in sample['quality']),
                           mixed=sum(q['historical_first_noise'] for q in sample['quality'])))
        files[name]=digest(out);rawfiles[name]=sample['raw_sha']
        print('CUP',i+1,name,flush=True)
    assert totals['reused']==173 and totals['mixed']==4
    while not (ROOT/'raw/complete.json').exists():time.sleep(1)
    assert rawfiles==read(ROOT/'raw/complete.json')['files']
    save(ROOT/'samples/complete.json',dict(lock=lock_sha,files=files,raw=digest(ROOT/'raw/complete.json'),checks=dict(totals)))

if __name__=='__main__':main()
