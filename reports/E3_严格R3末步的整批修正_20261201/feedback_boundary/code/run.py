from pathlib import Path
import inspect,re,sys
import torch
from safetensors.torch import load_file

ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT.parent
ACT=BASE/"strict_full40_action_20261201"
sys.path.insert(0,str(BASE/"strict_full40_20261201/training"))
import full
from margin import TRANS,reader
from policy import prompt
from rollout import parse_tool_call

class Capture:
    def __init__(self,proc):self.proc=proc
    def apply_chat_template(self,messages,**kw):
        self.hist=messages
        return self.proc.apply_chat_template(messages,**kw)


def analyze(proc,actions):
    arr=actions[1:]
    if not arr:
        return dict(tokens=0,immediate_eos=True,complete_answer=False,more_calls=0,content_cjk=False,content_latin=False,
                    roles=[],cap64=False,final_text="",all_text=[],final_token_surface=[],raw=[])
    decoded=[proc.decode(v,skip_special_tokens=True) for v in arr]
    raw=[proc.decode(v,skip_special_tokens=False) for v in arr]
    final=decoded[-1]
    body=re.sub(r"<[^>]*>","",final)
    special=[(i,proc.convert_ids_to_tokens(t)) for i,t in enumerate(arr[-1])]
    roles=[(j,k,proc.convert_ids_to_tokens(t)) for j,a in enumerate(arr) for k,t in enumerate(a)
           if t==151644 or (t==151645 and k!=len(a)-1)]
    return dict(tokens=sum(map(len,arr)),immediate_eos=arr[0]==[151645],complete_answer=bool(re.search(r"<answer>\s*[^<>]+?\s*</answer>",final,re.S)),
                more_calls=sum(parse_tool_call(text) is not None for text in decoded),
                content_cjk=bool(re.search(r"[\u3400-\u9fff]",body)),content_latin=bool(re.search(r"[A-Za-z]",body)),
                roles=roles,cap64=any(len(a)==64 and a[-1]!=151645 for a in arr),
                final_text=final,all_text=decoded,final_token_surface=special,raw=raw)


@torch.inference_mode()
def main():
    r=full.prior.read;sha=full.sha
    pre=r(ROOT/"preregistered.json")
    assert all(sha(ROOT/f)==sig for f,sig in pre["files"].items())
    full.prior.setup();torch.use_deterministic_algorithms(True);torch.backends.cudnn.benchmark=False
    done=r(ACT/"records/complete.json");assert sha(ACT/"records/tool.pt")==done["tool"]
    inline=torch.load(ACT/"records/tool.pt",weights_only=True,map_location="cpu")
    rows=r(full.SOURCE/"inputs/roster.json")["rows"]
    hist_source=BASE/"generation_diagnosis_20261113_attempt02"
    cold=BASE/"cold_start_ucm_20261123"
    origin=sha(cold/"R0/adapter/adapter_model.safetensors")
    assert origin==r(cold/"initial.json")["adapter"]==r(full.MODEL/"complete.json")["initial"]
    assert r(full.MODEL/"complete.json")["final"]==sha(full.MODEL/"adapter/adapter_model.safetensors")==full.INITIAL
    old_plan=r(hist_source/"plan.json")
    historical=[{k:x[k] for k in ("split","image","image_rgb_sha256")} for x in old_plan["images"]]
    assert {x["image_rgb_sha256"] for x in historical}.isdisjoint(q["rgb_sha256"] for q in rows)
    hist_paths=[cold/"code/initialize.py",cold/"initial.json",BASE/"second_answer_5090_20261124/initial.json",full.MODEL/"complete.json",
                hist_source/"diagnose_generation.py",hist_source/"verification.json",hist_source/"plan.json",
                Path("/private/AGSE_E1_20261110/legacy/CUP/agent/sft/make_trajectories.py"),Path(inspect.getfile(inspect.unwrap(full.prior.policy))),
                full.prior.FIRST/"training/batch.py",ACT/"records/complete.json",BASE/"second_answer_5090_20261124/code/train.py"]
    full.save(ROOT/"sources.json",dict(r0=origin,strict=full.INITIAL,strict_training_policy="on-policy RFPO using inline feedback",
              frozen_initialization="Qwen2.5-VL-7B-Instruct, fresh LoRA B zero",historical_three=historical,
              sha256={str(p):sha(p) for p in hist_paths}))
    model,proc=full.prior.policy("R0");named={n:p for n,p in model.named_parameters() if ".lora_" in n}
    strict=load_file(str(full.MODEL/"adapter/adapter_model.safetensors"))
    for n,p in named.items():p.copy_(strict[n.replace(".default.",".")])
    assert not any(p.requires_grad for p in model.parameters())
    digest=full.prior.param_digest(named)
    assert digest==r(full.MODEL/"steps.json")[-1]["after_weights"]
    head_hot=reader().eval();head_cold=reader().eval()
    images=full.prior.table("train")
    # Reuse the verified cold-first, warm-subsequent readout convention.
    row6=rows[5]
    im6=full.prior.pixels(images,{k:row6[k] for k in ("image","row","rgb_sha256","split")})
    for _ in range(5):head_hot(TRANS(im6)[None].cuda(),inline[5]["hidden"][None].cuda())
    outputs=[];stats=[]
    for i,(row,old) in enumerate(zip(rows,inline,strict=True)):
        name=row["image"]
        assert row["split"]=="train" and (old["image"],old["rgb"],old["adapter"])==(name,row["rgb_sha256"],full.INITIAL)
        assert old["actions"]==[[151657,22483,4790,1437,151645],[151645]] and old["calls"]==[row["feedback"]]
        src=Path(old["source"]["record"]);assert sha(src)==old["source"]["record_sha256"]
        orig=torch.load(src,weights_only=True,map_location="cpu")
        cap=Capture(proc);template=prompt(cap,full.prior.QUERY)
        assert template==orig["template"]
        im=full.prior.pixels(images,{k:row[k] for k in ("image","row","rgb_sha256","split")})
        sample=proc(text=[template],images=[im],return_tensors="pt")
        assert sample.input_ids.tolist()==old["prefix_ids"][0] and full.prior.tensor_sha(sample.pixel_values)==old["source"]["pixel_values_sha256"]
        history=list(cap.hist)
        assert history[2]["role"]=="assistant" and history[2]["content"]=="<tool_call>scene_classify</tool_call>" and history[3]["role"]=="user" and history[3]["content"].startswith("<result>")
        action=[old["actions"][0]]
        prefix=[old["prefix_ids"][0]];calls=[];rendered=[]
        for j in range(2):
            assert parse_tool_call(proc.decode(action[-1],skip_special_tokens=True))=="scene_classify"
            calls.append(row["feedback"])
            history.extend([dict(role="assistant",content="<tool_call>scene_classify</tool_call>"),
                            dict(role="user",content="<result>"+row["feedback"]+"</result>")])
            text=proc.apply_chat_template(history,tokenize=False,add_generation_prompt=True)
            assert text.startswith(template) and text.endswith("<|im_start|>assistant\n")
            assert "<tool_call>scene_classify</tool_call><|im_end|>\n<|im_start|>user\n<result>"+row["feedback"]+"</result><|im_end|>\n<|im_start|>assistant\n" in text
            x=proc(text=[text],images=[im],return_tensors="pt")
            assert torch.equal(sample.pixel_values,x.pixel_values) and torch.equal(sample.image_grid_thw,x.image_grid_thw)
            assert torch.equal(x.input_ids[:,:sample.input_ids.shape[1]],sample.input_ids)
            prefix.append(x.input_ids.tolist());rendered.append(text[len(template):]);x=x.to("cuda")
            o=model.generate(**x,max_new_tokens=64,do_sample=False,temperature=1.,output_hidden_states=True,return_dict_in_generate=True)
            ids=o.sequences[0,x.input_ids.shape[1]:].tolist();action.append(ids)
            hidden=o.hidden_states[-1][-1][0,-1].detach().float().cpu()
            if parse_tool_call(proc.decode(ids,skip_special_tokens=True)) is None:break
            if j==1:calls.append(row["feedback"])
        head=head_hot if i else head_cold
        with torch.jit.optimized_execution(i!=0):
            assert torch.equal(head(TRANS(im)[None].cuda(),old["hidden"][None].cuda())[0].cpu(),old["visual"])
            visual=head(TRANS(im)[None].cuda(),hidden[None].cuda())[0].cpu()
        outputs.append(dict(image=name,rgb=row["rgb_sha256"],query=full.prior.QUERY,adapter=full.INITIAL,actions=action,prefix_ids=prefix,
                            rendered_continuation=rendered,calls=calls,source=old["source"],hidden=hidden,visual=visual))
        stats.append(dict(image=name,inline=analyze(proc,old["actions"]),chat_closed=analyze(proc,action),tool_calls=len(calls),
                          new_rounds=len(action)-1,retained_first_from_archive=True))
        if (i+1)%5==0:print("closed",i+1,flush=True)
    assert full.prior.param_digest(named)==digest
    full.tensor_save(ROOT/"records/closed.pt",outputs)
    full.tensor_save(ROOT/"records/visuals.pt",dict(images=[o["image"] for o in outputs],closed=torch.stack([o["visual"] for o in outputs])))
    full.save(ROOT/"records/continuations.json",stats)
    full.save(ROOT/"records/complete.json",dict(model=full.INITIAL,static_parameter_hash=digest,preregistration=sha(ROOT/"preregistered.json"),
             full=sha(ROOT/"records/closed.pt"),visual=sha(ROOT/"records/visuals.pt"),continuations=sha(ROOT/"records/continuations.json"),
             reused_inline=done["tool"],source=sha(ROOT/"sources.json")))
if __name__=="__main__":main()
