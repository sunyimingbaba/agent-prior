"""Exactly restore paired AdamW from archived sampled actions and deployed greedy priors."""
import hashlib
import os
from pathlib import Path
import sys

import torch

ROOT=Path(__file__).resolve().parents[1]
ORIG=ROOT.parent/'paired_rank20_20261201'
sys.path.insert(0,str(ORIG/'training'))
import run as prior
from margin import FineReadout, grad_norm

OUT=ROOT/'results'
MODEL=ORIG/'batches/a/models/pair'
TRAJ=MODEL/'trajectories'
read,sha,save=prior.read,prior.sha,prior.save
LAM=3.565030217944086


def open_record(reader, row):
    name=row['image']
    tag=row['panel']
    path=prior.ARCHIVE/'records'/tag/(name+'.pt')
    assert sha(path)==row['source_record_sha256']
    src=torch.load(path,map_location='cpu',weights_only=True)
    image=prior.pixels(reader.images,{k:row[k] for k in ('image','row','rgb_sha256','split')})
    sample=reader.proc(text=[src['template']],images=[image],return_tensors='pt')
    assert torch.equal(sample.input_ids,src['context_ids'][0])
    assert prior.tensor_sha(sample.pixel_values)==src['pixel_values']
    return image,sample


class Replay:
    def __init__(self):
        assert os.environ['CUBLAS_WORKSPACE_CONFIG']==':4096:8'
        prior.setup()
        torch.use_deterministic_algorithms(True);torch.backends.cudnn.benchmark=False
        cfg=read(ORIG/'training_lock.json')
        assert all(sha(ORIG/'training'/f)==v for f,v in cfg['code'].items())
        done=read(MODEL/'complete.json')
        assert done['lock']==sha(ORIG/'training_lock.json') and done['scores']==sha(MODEL/'steps.json')
        assert done['final']==sha(MODEL/'adapter/adapter_model.safetensors') and done['initial']==cfg['adapter']
        assert read(ORIG/'calibration.json')['coefficient']==LAM
        self.model,self.proc=prior.policy('R0')
        self.named={n:p.requires_grad_() for n,p in self.model.named_parameters() if '.lora_' in n}
        self.params=list(self.named.values())
        self.opt=torch.optim.AdamW(self.params,lr=5e-6)
        self.roster=read(ORIG/'inputs/roster.json')['rows']
        self.log=read(MODEL/'steps.json')
        self.images=prior.table('train')
        self.fine=FineReadout()

    def gradients(self,entry):
        before=prior.param_digest(self.named)
        assert before==entry['before_weights']
        self.opt.zero_grad(set_to_none=True)
        examples=[]
        for member in entry['members']:
            row=self.roster[member['index']]
            p=TRAJ/(row['image']+'.pt')
            assert sha(p)==member['trajectory'] and member['before_weights']==before
            raw=torch.load(p,map_location='cpu',weights_only=True)
            assert raw['rng']==member['rng'] and raw['image']==row['image']
            image,sample=open_record(self,row)
            examples.append((row,image,sample))
            cpu_sample_ids=sample.input_ids.clone()
            gpu=sample.to('cuda')
            assert torch.equal(raw['context_ids'][0],cpu_sample_ids)
            contexts=[]
            for ids in raw['context_ids']:
                ids=ids.cuda()
                contexts.append(type(gpu)(dict(gpu,input_ids=ids,attention_mask=torch.ones_like(ids))))
            errs=[]
            for adv,path in zip(member['advantage'],raw['actions']):
                if abs(adv)<=1e-10:continue
                for act in path:
                    record=(act['ids'],None,act['sampled_logp'],[s.to(device='cuda',dtype=torch.long) for s in act['support']],act['text'])
                    lp,e=prior.sequence_logp(self.model,contexts[act['context']],record)
                    (-lp*float(adv)/(2*prior.G)).backward()
                    errs.extend(e)
            assert len(errs)==member['rfpo_replay_tokens'] and max(errs,default=0.)==member['rfpo_replay_error']
        rf_norm=grad_norm([p.grad for p in self.params])
        assert rf_norm==entry['rf_norm'],(entry['step'],rf_norm,entry['rf_norm'])
        rf=[p.grad.detach().cpu() if p.grad is not None else None for p in self.params]
        if entry['rf_gradient_sha256']:assert prior.tensor_digest(rf)==entry['rf_gradient_sha256']
        self.opt.zero_grad(set_to_none=True)
        for (row,image,sample),member in zip(examples,entry['members']):
            p=TRAJ/(row['image']+'.greedy.pt')
            assert sha(p)==member['greedy']
            obs=torch.load(p,map_location='cpu',weights_only=True)
            # Reuse the exact historical CUP cotangent archived from replay.grad at the boundary.
            # It contains the original float32 CUDA backward result before propagation through LoRA.
            ids=obs['tokens_before_terminal'].cuda()
            input_gpu=sample.to('cuda')
            args=dict(input_gpu,input_ids=ids,attention_mask=torch.ones_like(ids))
            replay=self.model(**args,output_hidden_states=True,use_cache=False,logits_to_keep=1,
                              return_dict=True).hidden_states[-1][0,-1].float()
            assert torch.equal(replay.detach().cpu(),obs['replay']) and torch.equal(obs['hidden'],obs['replay'])
            replay.backward(obs['hidden_gradient'].cuda())
        aux_norm=grad_norm([p.grad for p in self.params])
        assert aux_norm==entry['aux_norm'],(entry['step'],aux_norm,entry['aux_norm'])
        return rf

    def finish_original(self,entry,rf):
        for p,g in zip(self.params,rf):
            if p.grad is not None:p.grad.mul_(LAM)
            if g is not None:
                if p.grad is None:p.grad=g.to(p.device)
                else:p.grad.add_(g.to(p.device))
        norm=float(torch.nn.utils.clip_grad_norm_(self.params,1.,error_if_nonfinite=True))
        assert norm==entry['norm']
        if norm>0:self.opt.step()
        after=prior.param_digest(self.named)
        assert after==entry['after_weights'],(entry['step'],after,entry['after_weights'])
        return dict(step=entry['step'],pair=entry['pair'],before_weights=entry['before_weights'],after_weights=after,
                    rf_norm=entry['rf_norm'],aux_norm=entry['aux_norm'],combined_norm=norm,exact=True)

    def snapshot(self):
        return dict(after_weights=prior.param_digest(self.named),weights={n:p.detach().cpu() for n,p in self.named.items()},
                    opt=self.opt.state_dict(),source_history=sha(MODEL/'steps.json'))

    def restore(self):
        state=torch.load(ROOT/'state19.pt',map_location='cpu',weights_only=True,mmap=True)
        assert state['source_history']==sha(MODEL/'steps.json')
        with torch.no_grad():
            for n,p in self.named.items():p.copy_(state['weights'][n])
        assert state['after_weights']==prior.param_digest(self.named)==self.log[-1]['before_weights']
        self.opt=torch.optim.AdamW(self.params,lr=5e-6)
        self.opt.load_state_dict(state['opt'])
        self.opt.zero_grad(set_to_none=True)
        return state


def compare_state(current,reference):
    assert current['param_groups']==reference['param_groups']
    assert current['state'].keys()==reference['state'].keys()
    for i,rec in current['state'].items():
        for k,v in rec.items():assert torch.equal(v.detach().cpu(),reference['state'][i][k].cpu()),(i,k)


def main():
    OUT.mkdir(exist_ok=True)
    runner=Replay()
    ledger=[]
    for entry in runner.log:
        rf=runner.gradients(entry); rec=runner.finish_original(entry,rf)
        del rf
        ledger.append(rec); save(OUT/'replay_steps.json',ledger)
        print('matched',rec['step'],rec['after_weights'],flush=True)
        if entry['step']==19:prior.save_tensor(ROOT/'state19.pt',runner.snapshot())
    ref=torch.load(MODEL/'resume.pt',map_location='cpu',weights_only=True,mmap=True)
    compare_state(runner.opt.state_dict(),ref['opt'])
    for n,p in runner.named.items():assert torch.equal(p.detach().cpu(),ref['weights'][n])
    save(OUT/'reconstruction.json',dict(exact_steps=len(ledger),restart_sha256=sha(ROOT/'state19.pt'),
            final_resume_sha256=sha(MODEL/'resume.pt'),source_steps_sha256=sha(MODEL/'steps.json'),
            exact_final_lora_tensors=len(runner.named),exact_final_adamw_states=len(runner.opt.state),
            final_training_parameter_sha256=ledger[-1]['after_weights'],replayed_actions_sampled_again=0))


if __name__=='__main__':main()
