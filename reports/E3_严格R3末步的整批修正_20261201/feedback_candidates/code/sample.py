"""Sample each new continuation once, after its original R0 first action."""
import hashlib
import re
import sys
import torch
from common import ROOT, RAW, ORIGINAL, digest, read, rows, save, sealed
sys.path.insert(0, str(ORIGINAL/'code'))
from shared import rgb, setup, table
from policy import policy, prompt
from rollout import parse_tool_call

CLEAN_CALL = [151657,22483,4790,1437,151645]

class Capture:
    def __init__(self, processor): self.processor=processor
    def apply_chat_template(self, messages, **options):
        self.messages=messages
        return self.processor.apply_chat_template(messages,**options)

def tensor_sha(tensor):
    return hashlib.sha256(tensor.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()

def freeze_save(path, obj):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix('.part')
    torch.save(obj,tmp)
    tmp.replace(path)

def draw(model, inputs, prefix_length, seed):
    torch.manual_seed(seed)
    batch=inputs.to('cuda')
    result=model.generate(**batch,max_new_tokens=64,do_sample=True,temperature=1.,
                          output_hidden_states=True,output_scores=True,return_dict_in_generate=True)
    ids=result.sequences[0,prefix_length:].tolist()
    assert len(result.scores)==len(result.hidden_states)==len(ids) and 0<len(ids)<=64
    support=[];logp=[]
    for scores,token in zip(result.scores,ids):
        scores=scores[0].float()
        finite=torch.where(torch.isfinite(scores))[0]
        assert finite.numel()>=50 and (finite==token).any().item()
        support.append(finite.cpu().to(torch.int32))
        logp.append(float(torch.log_softmax(scores,-1)[token]))
    hidden=result.hidden_states[-1][-1][0,-1].detach().cpu().clone()
    return dict(ids=ids,sampled_logp=logp,support=support,seed=seed), hidden

@torch.inference_mode()
def main():
    lock=sealed()
    setup();torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark=False
    model,proc=policy('R0')
    cfg=model.generation_config
    assert not any(p.requires_grad for p in model.parameters())
    assert (cfg.top_k,cfg.top_p,cfg.repetition_penalty,list(cfg.eos_token_id))==(50,1.,1.05,[151645,151643])
    cap=Capture(proc);template=prompt(cap,lock['question'])
    assert hashlib.sha256(template.encode()).hexdigest()==lock['template']
    assert cap.messages[2]['content']=='<tool_call>scene_classify</tool_call>'
    assert cap.messages[3]['role']=='user' and cap.messages[4]['role']=='assistant'
    train=table('train')
    lock_hash=digest(ROOT/'lock.json')
    all_files={}
    for i,row in enumerate(rows(lock)):
        name=row['image'];entry=lock['records'][name];path=RAW/'records'/entry['panel']/(name+'.pt')
        assert digest(path)==entry['sha256']
        archived=torch.load(path,weights_only=True,map_location='cpu')
        assert archived['image']==name and archived['rgb']==row['rgb_sha256']
        assert archived['query']==lock['question'] and archived['adapter']==lock['initial']
        assert archived['feedback']==row['feedback'] and archived['template']==template
        outfile=ROOT/'raw'/(name+'.pt')
        if not outfile.exists():
            image=rgb(train,row)
            first=proc(text=[template],images=[image],return_tensors='pt')
            if not torch.equal(first.input_ids,archived['context_ids'][0]):raise ValueError(name)
            assert tensor_sha(first.pixel_values)==archived['pixel_values']
            slots=[];states=[]
            for j,old_actions in enumerate(archived['actions']):
                orig=old_actions[0];call=parse_tool_call(orig['text'])
                assert (call=='scene_classify')==(len(old_actions)>1)
                actions=[orig];dispatched=[call=='scene_classify'];extra_prefix=[];rendered=[]
                first_mixed=bool(call=='scene_classify' and orig['ids']!=CLEAN_CALL)
                if call:
                    history=list(cap.messages)
                    for turn in (1,2):
                        history.extend([dict(role='assistant',content='<tool_call>scene_classify</tool_call>'),
                                        dict(role='user',content='<result>'+row['feedback']+'</result>')])
                        text=proc.apply_chat_template(history,tokenize=False,add_generation_prompt=True)
                        assert text.startswith(template) and text.endswith('<|im_start|>assistant\n')
                        assert '<tool_call>scene_classify</tool_call><|im_end|>\n<|im_start|>user\n<result>'+row['feedback']+'</result><|im_end|>\n<|im_start|>assistant\n' in text
                        batch=proc(text=[text],images=[image],return_tensors='pt')
                        assert torch.equal(batch.pixel_values,first.pixel_values)
                        assert torch.equal(batch.image_grid_thw,first.image_grid_thw)
                        assert torch.equal(batch.input_ids[:,:first.input_ids.shape[1]],first.input_ids)
                        pref=batch.input_ids.cpu().clone();extra_prefix.append(pref)
                        rendered.append(text[len(template):])
                        action,state=draw(model,batch,pref.shape[1],412010000+1000*i+10*j+turn)
                        action['text']=proc.decode(action['ids'],skip_special_tokens=True)
                        action['context']=turn
                        actions.append(action)
                        valid=parse_tool_call(action['text'])=='scene_classify'
                        dispatched.append(bool(valid and turn<2))
                        if not dispatched[-1]:break
                else:
                    state=archived['terminal_hidden'][j].clone()
                    assert torch.equal(state,archived['terminal_hidden'][j])
                assert torch.isfinite(state).all()
                states.append(state)
                slots.append(dict(actions=actions,tool_dispatch=dispatched,historical_first_noise=first_mixed,
                                  reused_whole=not call,extra_prefix=extra_prefix,rendered=rendered))
            freeze_save(outfile,dict(image=name,rgb=row['rgb_sha256'],source_sha=entry['sha256'],lock=lock_hash,
                        question=lock['question'],feedback=row['feedback'],eos=list(cfg.eos_token_id),original_rng=archived['rng'],
                        initial_input=first.input_ids.cpu(),pixel_sha=archived['pixel_values'],grid=first.image_grid_thw.cpu(),
                        terminal_hidden=torch.stack(states),slots=slots))
        saved=torch.load(outfile,map_location='cpu',weights_only=True)
        assert saved['lock']==lock_hash and saved['source_sha']==entry['sha256'] and len(saved['slots'])==8
        for j,v in enumerate(saved['slots']):
            assert v['actions'][0]['ids']==archived['actions'][j][0]['ids']
            if v['reused_whole']:assert torch.equal(saved['terminal_hidden'][j],archived['terminal_hidden'][j])
        all_files[name]=digest(outfile)
        print(i+1,name,flush=True)
    save(ROOT/'raw/complete.json',dict(files=all_files,lock=lock_hash,
                adapter=lock['initial'],env=dict(gpu=torch.cuda.get_device_name(),torch=str(torch.__version__))))

if __name__=='__main__':main()
