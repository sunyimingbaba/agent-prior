"""Replay exact tokens with the causal cache and keep the state which predicted the last token."""
import hashlib,sys
import torch
from transformers import LogitsProcessor
from shared_control import *
sys.path.insert(0,str(ORIGINAL/'code'))
from shared import setup, table
from policy import policy, prompt
sys.path.insert(0,str(BASE/'image_only_pair_reward_20261128/first_round/training'))
from common import pixels,tensor_sha

class Force(LogitsProcessor):
    def __init__(self,tokens,start,pad):
        self.tokens=tokens; self.start=start; self.pad=pad
    def __call__(self,input_ids,scores):
        step=input_ids.shape[1]-self.start
        target=[x[step] if step < len(x) else self.pad for x in self.tokens]
        scores.fill_(-torch.inf);scores.scatter_(1,torch.tensor(target,device=scores.device)[:,None],0.)
        return scores

@torch.inference_mode()
def forced(model,img,prefix,seq):
    cfg=model.generation_config
    batch={k:v.repeat(len(seq),*([1]*(v.ndim-1))) for k,v in dict(img,input_ids=prefix,attention_mask=torch.ones_like(prefix)).items()}
    start=prefix.shape[1]
    result=model.generate(**batch,do_sample=False,max_new_tokens=max(map(len,seq)),logits_processor=[Force(seq,start,cfg.pad_token_id)],
                          output_hidden_states=True,return_dict_in_generate=True)
    states=[]
    for i,t in enumerate(seq):
        got=result.sequences[i,start:].tolist()
        assert got[:len(t)]==t and all(v==cfg.pad_token_id for v in got[len(t):])
        states.append(result.hidden_states[len(t)-1][-1][i,-1].detach().cpu().clone())
    return torch.stack(states)

@torch.inference_mode()
def main():
    lock,prior=locked();setup();torch.set_num_threads(2);torch.use_deterministic_algorithms(True);torch.backends.cudnn.benchmark=False
    model,proc=policy('R0');assert sha(ORIGINAL/'R0/adapter/adapter_model.safetensors')==prior['adapter']
    template=prompt(proc,QUERY);assert hashlib.sha256(template.encode()).hexdigest()==prior['template']
    eos=proc.tokenizer.convert_tokens_to_ids('<|im_end|>');assert eos in model.generation_config.eos_token_id
    tb=table('train'); metrics={}; allrows=[]
    for tag,folder in PANELS.items():
        rows=read(folder/'inputs/rows.json'); checks=read(CAND/'records'/tag/'complete.json');outdir=STAGE/'records'/tag
        outdir.mkdir(exist_ok=True,parents=True)
        files={};pairs={}
        for j,r in enumerate(rows):
            image=r['image']; context=pixels(tb,{k:r[k] for k in ('row','split','image','rgb_sha256')})
            assert len(r['A'])==2 and tb['caption'][r['row']].as_py()[0]==r['captions'][0]
            pairs.setdefault(r['pair'],[]).append(r['A'])
            inp=proc(text=[template],images=[context],return_tensors='pt').to('cuda')
            original=CAND/'records'/tag/(image+'.pt');assert sha(original)==checks['files'][image]
            trace=torch.load(original,weights_only=True,map_location='cpu')
            assert torch.equal(trace['context_ids'][0],inp.input_ids.cpu()) and trace['pixel_values']==tensor_sha(inp.pixel_values)
            plain=r['captions'][0]; texts=['<answer>'+s+'</answer>' for s in (plain,plain+' '+r['A'][0],plain+' '+r['A'][1])]
            ordered=[proc.tokenizer.encode(s,add_special_tokens=False)+[eos] for s in texts]
            assert all(1<len(t)<=64 and not set(t[:-1]).intersection(model.generation_config.eos_token_id) for t in ordered)
            p=outdir/(image+'.pt')
            if p.exists():
                z=torch.load(p,weights_only=True);assert z['tokens']==ordered and z['lock']==sha(STAGE/'lock.json')
                files[image]=sha(p); continue
            h=forced(model,inp,inp.input_ids,ordered)
            parity={};rebuilt=None
            if j in {0,len(rows)//2,len(rows)-1}:
                recovered={}
                for k,n in enumerate(trace['context_batch_sizes']):
                    actions=[(slot,t) for slot,trajectory in enumerate(trace['actions']) for t in trajectory if t['context']==k]
                    assert len(actions)==n
                    subset=forced(model,inp,trace['context_ids'][k].cuda(),[t['ids'] for _,t in actions])
                    for i,(slot,t) in enumerate(actions):
                        if t['context']==trace['actions'][slot][-1]['context']:recovered[slot]=subset[i]
                rebuilt=torch.stack([recovered[k] for k in range(8)])
                expected=trace['terminal_hidden'];err=(rebuilt.float()-expected.float()).abs()
                cosine=torch.nn.functional.cosine_similarity(rebuilt.double(),expected.double(),dim=-1)
                parity=dict(exact=torch.equal(rebuilt,expected),max_abs=float(err.max()),mean_abs=float(err.mean()),
                            min_cosine=float(cosine.min()),actual_record=sha(original))
            z=dict(image=image,rgb=r['rgb_sha256'],query=QUERY,input_hash=tensor_sha(inp.input_ids),pixel_hash=tensor_sha(inp.pixel_values),
                   tokens=ordered,texts=texts,hidden=h,parity=parity,replay=rebuilt,lock=sha(STAGE/'lock.json'))
            tmp=p.with_suffix('.part');torch.save(z,tmp);tmp.replace(p); files[image]=sha(p)
            if (j+1)%20==0:print(tag,j+1,flush=True)
        assert all(a==b[::-1] for a,b in pairs.values())
        save(outdir/'complete.json',dict(files=files,lock=sha(STAGE/'lock.json'),source=sha(CAND/'records'/tag/'complete.json'),gpu=torch.cuda.get_device_name(),torch=str(torch.__version__)))
if __name__=='__main__':main()
