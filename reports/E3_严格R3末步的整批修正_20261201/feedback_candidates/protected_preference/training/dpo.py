"""Off-policy DPO from the strict endpoint, replaying only actual assistant actions in every round."""
import argparse
import hashlib
import json
import os
import sys
from collections import Counter
from pathlib import Path

import torch
from torch.nn import functional as F
from safetensors.torch import load_file

ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT.parent
CAND=BASE/"feedback_candidates40_20261201"
sys.path.insert(0,str(BASE/"strict_full40_20261201/training"))
import full
from policy import prompt
from rollout import parse_tool_call

READ, SAVE, SHA=full.prior.read, full.save, full.sha
BETA=.1
LR=5e-6
CLEAN={"readable_answer","readable_plain","direct_eos","canonical_tool"}
EOS={151645,151643}


class Capture:
    def __init__(self,processor):self.processor=processor
    def apply_chat_template(self,messages,**options):
        self.messages=messages
        return self.processor.apply_chat_template(messages,**options)


def validate_pairs():
    path=ROOT/"pairs.json"
    manifest=READ(path)
    assert ROOT.name=="protected_preference40_20261201"
    assert SHA(ROOT/"事前协议.md")=="d6a0c4f76ddeeada3e596db839a21f7c4ba97176f781b5bdb2a281f5d94a1bd6"
    assert SHA(ROOT/"training/dpo.py")==READ(ROOT/"training_seal.json")["trainer"] and SHA(path)==READ(ROOT/"training_seal.json")["pairs"]
    assert manifest["enabled"]
    assert manifest["protocol_sha256"]==SHA(ROOT/"事前协议.md")
    pairs=manifest["pairs"]
    reversal=[p for p in pairs if p["kind"]=="reversal"]
    anchors=[p for p in pairs if p["kind"]=="anchor"]
    assert len(reversal)==manifest["reversals"] and len(anchors)==manifest["anchors"]<=min(4,len(reversal))
    assert reversal+anchors==pairs and len({p["image"] for p in pairs})==len(pairs)
    assert [p["rgb"] for p in anchors]==sorted(p["rgb"] for p in anchors)
    if not reversal:
        assert not pairs
        return [],[],{}
    roster=READ(full.SOURCE/"inputs/roster.json")["rows"]
    order=[r["image"] for r in roster]
    assert [order.index(r["image"]) for r in reversal]==sorted(order.index(r["image"]) for r in reversal)
    sources={name:SHA(CAND/name) for name in ("lock.json","raw/complete.json","samples/complete.json","evaluation/slots.json","evaluation/summary.json")}
    cfg=READ(CAND/"lock.json")
    assert all(SHA(CAND/k)==v for k,v in cfg["local"].items())
    assert all(SHA(Path(k))==v for k,v in cfg["external"].items())
    assert READ(CAND/"evaluation/summary.json")["sources"]["records"]==sources["evaluation/slots.json"]
    return pairs,roster,sources


def strict_policy():
    assert os.environ["CUBLAS_WORKSPACE_CONFIG"]==":4096:8" and os.environ["PYTHONHASHSEED"]=="0"
    full.prior.setup()
    torch.use_deterministic_algorithms(True);torch.backends.cudnn.benchmark=False;torch.set_num_threads(1)
    model,proc=full.prior.policy("R0")
    adapter=full.MODEL/"adapter"/full.WEIGHT
    assert SHA(adapter)==full.INITIAL
    initial=load_file(str(adapter))
    named={n:p.requires_grad_() for n,p in model.named_parameters() if ".lora_" in n}
    assert len(named)==len(initial)==584
    for n,p in named.items():
        assert p.dtype==torch.float32
        p.data.copy_(initial[n.replace(".default.",".")])
    assert full.prior.param_digest(named)==READ(full.MODEL/"steps.json")[-1]["after_weights"]
    assert all(not p.requires_grad for n,p in model.named_parameters() if n not in named)
    return model,proc,named,initial


def prepare(proc,images,rows,pairs):
    lookup={r["image"]:r for r in rows}
    raw_done=READ(CAND/"raw/complete.json");smp_done=READ(CAND/"samples/complete.json")
    assert raw_done["lock"]==smp_done["lock"]==SHA(CAND/"lock.json")
    cfg=READ(CAND/"lock.json")
    assert raw_done["adapter"]==cfg["initial"]==READ(full.MODEL/"complete.json")["initial"]
    score={s["image"]:s for s in READ(CAND/"evaluation/slots.json")}
    cpu=[];ledger=[]
    for pair in pairs:
        n=pair["image"];row=lookup[n];j,k=pair["slots"]
        assert 0<=j<8 and 0<=k<8 and j!=k and pair["rank_chosen"]==0
        assert pair["protected_chosen"]==int(pair["kind"]=="reversal")
        rawfile=CAND/"raw"/(n+".pt");samplefile=CAND/"samples"/(n+".pt")
        assert SHA(rawfile)==pair["raw_sha256"]==raw_done["files"][n]
        assert SHA(samplefile)==smp_done["files"][n]==score[n]["source"]
        raw=torch.load(rawfile,map_location="cpu",weights_only=True)
        classified=torch.load(samplefile,map_location="cpu",weights_only=True)
        assert classified["raw_sha"]==pair["raw_sha256"] and raw["lock"]==raw_done["lock"]
        assert raw["image"]==n and raw["rgb"]==pair["rgb"]==row["rgb_sha256"] and raw["question"]==full.prior.QUERY==cfg["question"]
        entry=cfg["records"][n];src=full.prior.ARCHIVE/"records"/entry["panel"]/(n+".pt")
        assert SHA(src)==entry["sha256"]==raw["source_sha"]
        original=torch.load(src,map_location="cpu",weights_only=True)
        assert original["adapter"]==cfg["initial"] and original["feedback"]==raw["feedback"]==row["feedback"]
        im=full.prior.pixels(images,{q:row[q] for q in ("image","row","rgb_sha256","split")})
        cap=Capture(proc);template=prompt(cap,raw["question"])
        assert template==original["template"] and hashlib.sha256(template.encode()).hexdigest()==cfg["template"]
        inp=proc(text=[template],images=[im],return_tensors="pt")
        assert torch.equal(inp.input_ids,raw["initial_input"]) and torch.equal(inp.input_ids,original["context_ids"][0])
        assert torch.equal(inp.image_grid_thw,raw["grid"]) and full.prior.tensor_sha(inp.pixel_values)==raw["pixel_sha"]==original["pixel_values"]
        paths=[];metadata=[]
        for slotnr in (j,k):
            source=raw["slots"][slotnr];sc=score[n]["slots"][slotnr]
            assert sc["slot"]==slotnr and sc["category"]==classified["quality"][slotnr]["category"] in CLEAN
            assert not source["historical_first_noise"] and not sc["historical_first_noise"]
            ac=source["actions"];contexts=[raw["initial_input"],*source["extra_prefix"]]
            assert len(ac)==len(contexts)==len(source["tool_dispatch"])<=3
            assert ac[0]["ids"]==original["actions"][slotnr][0]["ids"]
            assert len(source["rendered"])==len(contexts)-1
            history=list(cap.messages);rounds=[];audit=[]
            for t,(action,ctx,dispatch) in enumerate(zip(ac,contexts,source["tool_dispatch"])):
                ids=action["ids"];text=proc.decode(ids,skip_special_tokens=True)
                assert text==action["text"] and 1<=len(ids)<=64 and int(action["context"])>=0
                # The historical batched sampler numbers first contexts differently; the saved
                # initial-input equality identifies the actual first prefix without relabeling it.
                if t>0:assert action["context"]==t
                assert not any(i in EOS for i in ids[:-1]) and (ids[-1] in EOS or len(ids)==64)
                assert bool(dispatch)==(t+1<len(ac)) and bool(dispatch)==(parse_tool_call(text)=="scene_classify" and t<2)
                if t:
                    history.extend([dict(role="assistant",content="<tool_call>scene_classify</tool_call>"),dict(role="user",content="<result>"+raw["feedback"]+"</result>")])
                    rendered=proc.apply_chat_template(history,tokenize=False,add_generation_prompt=True)
                    rebuilt=proc(text=[rendered],images=[im],return_tensors="pt")
                    assert torch.equal(rebuilt.input_ids,ctx) and torch.equal(rebuilt.pixel_values,inp.pixel_values)
                    assert rendered==template+source["rendered"][t-1] and torch.equal(rebuilt.image_grid_thw,inp.image_grid_thw)
                assert all(isinstance(v,int) for v in ids) and ctx.shape[0]==1 and ctx.dtype==torch.long
                length=ctx.shape[1]
                rounds.append((ctx,tuple(ids)))
                audit.append(dict(round=t,source_slot=slotnr,prefix_ids=ctx[0].tolist(),ids=ids,text=text,
                     prefix_sha256=full.prior.tensor_sha(ctx),action_token_interval=[length,length+len(ids)],
                     includes_natural_eos=ids[-1] in EOS,dispatched=dispatch))
            paths.append(rounds);metadata.append(dict(slot=slotnr,score=sc,rounds=audit))
        assert [ids for _,ids in paths[0]]!=[ids for _,ids in paths[1]]
        assert score[n]["clean"]["rank"]==j
        s0,s1=score[n]["slots"][j],score[n]["slots"][k]
        if pair["kind"]=="reversal":
            assert k==score[n]["clean"]["protected"]
            assert s0["delta_mr"]>1e-12 and s0["delta_correct"]<0
            assert s1["delta_mr"]>=-1e-12 and s1["delta_correct"]>=0
        else:
            assert s0["category"] in ("readable_answer","readable_plain") and s0["delta_mr"]>1e-12 and s0["delta_correct"]>=0
            assert k==min(v["slot"] for v in score[n]["slots"] if v["category"]=="direct_eos" and not v["historical_first_noise"])
        cpu.append((inp,paths))
        ledger.append(dict(image=n,kind=pair["kind"],rgb=pair["rgb"],raw_sha256=pair["raw_sha256"],sample_sha=SHA(samplefile),
             initial_pixel_sha=raw["pixel_sha"],image_grid=raw["grid"].tolist(),feedback=raw["feedback"],paths=metadata))
    return cpu,ledger


def per_round(model,inp,ctx,ids):
    """Score action t from prefix+actions[:t], with raw logits over the entire vocabulary."""
    device=next(model.parameters()).device
    prefix=ctx.to(device)
    actions=torch.tensor(ids,device=prefix.device)
    tokens=torch.cat([prefix,actions[None]],dim=1)
    args={k:v.to(device) for k,v in inp.items() if k not in ("input_ids","attention_mask")}
    out=model(**args,input_ids=tokens,attention_mask=torch.ones_like(tokens),use_cache=False,
              return_dict=True,logits_to_keep=len(ids)+1)
    logits=out.logits[0,:-1].float()
    assert logits.shape==(len(ids),model.config.vocab_size if hasattr(model.config,"vocab_size") else model.config.text_config.vocab_size)
    values=-F.cross_entropy(logits,actions,reduction="none")
    assert torch.isfinite(values).all()
    return values.sum(),values.detach().cpu().tolist()


def responses(model,case,chosen=None):
    inp,paths=case
    groups={}
    for side,path in enumerate(paths):
        for ix,(prefix,ids) in enumerate(path):
            key=(full.prior.tensor_sha(prefix),ids)
            groups.setdefault(key,[]).append((side,ix,prefix))
    records=[[None]*len(path) for path in paths]
    for (_,ids),members in groups.items():
        # A shared round conditioned on identical pixels and prefix has zero coefficient
        # in the policy gap, even if its normalized transcript differs from its sampled actions.
        total,per_token=per_round(model,inp,members[0][2],ids)
        weight=sum(1 if side!=chosen else -1 for side,_,_ in members) if chosen is not None else 0
        if weight:(total*weight).backward()
        value=float(total.detach())
        for side,ix,_ in members:records[side][ix]=dict(logp=value,per_token=per_token)
        del total
    return [dict(logp=sum(v["logp"] for v in path),rounds=path) for path in records]


def preference_gap(response,chosen):
    return response[chosen]["logp"]-response[1-chosen]["logp"]


def main(mode):
    pairs,rows,sources=validate_pairs()
    if not pairs:
        print("No distinct clean reversal; no model load or parameter update.")
        return
    model,proc,named,initial=strict_policy(); start_digest=full.prior.param_digest(named)
    frozen=[(p,p._version) for p in model.parameters() if not p.requires_grad]
    cpu,records=prepare(proc,full.prior.table("train"),rows,pairs)
    ref=ROOT/"ref.json";seal=ROOT/"replay.json"
    base=dict(initial_sha=full.INITIAL,initial_digest=start_digest,pairs=SHA(ROOT/"pairs.json"),
              protocol=SHA(ROOT/"事前协议.md"),script=SHA(Path(__file__)),candidate_sources=sources,records=records)
    if not seal.exists():SAVE(seal,base)
    assert READ(seal)==base
    if mode=="ref":
        values=[responses(model,case) for case in cpu]
        SAVE(ref,dict(lock=SHA(seal),responses=values))
        assert full.prior.param_digest(named)==start_digest
        return
    fixed=READ(ref);assert fixed["lock"]==SHA(seal);reference=fixed["responses"]
    arm=mode;dest=ROOT/"models"/arm;dest.mkdir(parents=True,exist_ok=True)
    if (dest/"complete.json").exists():
        done=READ(dest/"complete.json")
        assert done["final"]==SHA(dest/"adapter"/full.WEIGHT) and done["reference"]==SHA(ref)
        return
    optim=torch.optim.AdamW(list(named.values()),lr=LR)
    history=[];checkpoint=dest/"resume.pt"
    if checkpoint.exists():
        ck=torch.load(checkpoint,map_location="cpu",weights_only=True,mmap=True)
        assert ck["ref"]==SHA(ref) and ck["arm"]==arm
        for n,p in named.items():p.data.copy_(ck["weights"][n])
        optim.load_state_dict(ck["optimizer"]);history=ck["history"];del ck
    for i,(pair,case) in enumerate(zip(pairs,cpu,strict=True)):
        if i<len(history):continue
        chosen=pair[arm+"_chosen"];before_weights=full.prior.param_digest(named)
        optim.zero_grad(set_to_none=True)
        before=responses(model,case,chosen=chosen)
        if i==0:assert before==reference[i]
        ref_gap=preference_gap(reference[i],chosen);gap=preference_gap(before,chosen)
        u=torch.tensor(BETA*(gap-ref_gap),dtype=torch.float64)
        factor=(BETA*torch.sigmoid(-u)).item()
        for param in named.values():
            if param.grad is not None:param.grad.mul_(factor)
        norm=float(torch.nn.utils.clip_grad_norm_(named.values(),1.,error_if_nonfinite=True))
        if norm!=0:optim.step()
        optim.zero_grad(set_to_none=True)
        after=responses(model,case)
        history.append(dict(step=i+1,kind=pair["kind"],image=pair["image"],slots=pair["slots"],chosen=chosen,
                            before_digest=before_weights,after_digest=full.prior.param_digest(named),before=before,after=after,
                            reference_gap=ref_gap,before_gap=gap,after_gap=preference_gap(after,chosen),beta=BETA,
                            loss=F.softplus(-u).item(),coefficient=factor,preclip_norm=norm))
        full.tensor_save(checkpoint,dict(arm=arm,ref=SHA(ref),weights={n:p.detach().cpu() for n,p in named.items()},
                         history=history,optimizer=optim.state_dict()))
        SAVE(dest/"steps.json",history)
    assert all(p.grad is None and p._version==v for p,v in frozen)
    matrix=[]
    for pair,case,refrow in zip(pairs,cpu,reference,strict=True):
        snapshots=responses(model,case)
        ch=pair[arm+"_chosen"]
        matrix.append(dict(image=pair["image"],kind=pair["kind"],chosen=ch,final=snapshots,
                      chosen_gap_shift=preference_gap(snapshots,ch)-preference_gap(refrow,ch)))
    SAVE(dest/"final_gaps.json",matrix)
    norm2=0.;changed_tensors=0
    for n,p in named.items():
        d=p.detach().cpu().double()-initial[n.replace(".default.",".")].double()
        norm2+=d.square().sum().item();changed_tensors+=bool(torch.count_nonzero(d))
    model.save_pretrained(dest/"adapter")
    SAVE(dest/"complete.json",dict(arm=arm,final=SHA(dest/"adapter"/full.WEIGHT),initial=full.INITIAL,reference=SHA(ref),
         steps=len(history),optimizer_updates=sum(h["preclip_norm"]>0 for h in history),step_sha=SHA(dest/"steps.json"),
         final_gaps=SHA(dest/"final_gaps.json"),changed_tensors=changed_tensors,step_l2=norm2**.5,final_digest=full.prior.param_digest(named)))


if __name__=="__main__":
    parser=argparse.ArgumentParser();parser.add_argument("mode",choices=("ref","rank","protected"))
    main(parser.parse_args().mode)
