"""Use a fixed historical tool call on round one, with an otherwise natural strict40 continuation."""
import sys
from pathlib import Path
import hashlib
import torch
from transformers import LogitsProcessor,LogitsProcessorList

ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT.parent
UNIQUE=BASE/"strict_full40_20261201"
sys.path.insert(0,str(UNIQUE/"training"))
import full
from margin import TRANS,reader
from rollout import parse_tool_call
from safetensors.torch import load_file

EOS=151645
CALL=[151657,22483,4790,1437,151645]


class FixedFirstRound(LogitsProcessor):
    def __init__(self):
        self.scores=[]
    def __call__(self,input_ids,scores):
        token=CALL[len(self.scores)]
        self.scores.append(dict(
            processed_eos=float(scores[0,EOS]),processed_tool=float(scores[0,CALL[0]]),
            natural_argmax=int(scores[0].argmax()),forced_token=token,processed_forced=float(scores[0,token])))
        out=torch.full_like(scores,-torch.inf)
        out[:,token]=0.
        return out


def main():
    pre=full.prior.read(ROOT/"preregistered.json")
    assert all(full.sha(ROOT/f)==digest for f,digest in pre["files"].items())
    full.prior.setup()
    torch.use_deterministic_algorithms(True);torch.backends.cudnn.benchmark=False
    rows=full.prior.read(full.SOURCE/"inputs/roster.json")["rows"]
    archived=UNIQUE/"evidence/start/greedy.pt"
    assert full.sha(archived)==full.prior.read(UNIQUE/"evidence/start/metrics.json")["greedy_sha256"]
    eos=torch.load(archived,map_location="cpu",weights_only=True)
    assert len(rows)==len(eos)==40 and all(o["actions"]==[[EOS]] and not o["calls"] for o in eos)
    cfg=full.prior.seal()
    model,proc=full.prior.policy("R0")
    strict=load_file(str(full.MODEL/"adapter"/full.WEIGHT))
    named={n:p for n,p in model.named_parameters() if ".lora_" in n}
    for n,p in named.items():p.data.copy_(strict[n.replace(".default.",".")])
    assert not any(p.requires_grad for p in model.parameters())
    assert full.sha(full.MODEL/"adapter"/full.WEIGHT)==full.INITIAL
    before=full.prior.param_digest(named)
    assert before==full.prior.read(full.MODEL/"steps.json")[-1]["after_weights"]
    fine=full.FineReadout()
    hot=fine.cup
    cold=reader().eval()
    for p in cold.parameters():p.requires_grad_(False)
    images=full.prior.table("train")
    inputs=[];natural_refs={}
    for row,o in zip(rows,eos):
        name=row["image"]
        assert row["split"]=="train" and (name,row["rgb_sha256"],full.prior.QUERY)==(o["image"],o["rgb"],o["query"])
        record=full.prior.ARCHIVE/"records"/row["panel"]/(name+".pt")
        assert full.sha(record)==row["source_record_sha256"]==full.prior.read(record.parent/"complete.json")["files"][name]
        raw=torch.load(record,map_location="cpu",weights_only=True)
        assert raw["adapter"]==cfg["adapter"] and raw["rgb"]==o["rgb"]
        action=[[a["ids"] for a in path] for path in raw["actions"]]
        assert [[EOS]] in action
        candidates=[i for i,v in enumerate(action) if v==[CALL,[EOS]]]
        if candidates:
            canonical=raw["actions"][candidates[0]][0]
            assert canonical["text"]==proc.decode(CALL,skip_special_tokens=True) and parse_tool_call(canonical["text"])=="scene_classify"
            natural_refs[name]=dict(slots=candidates,record=str(record),sha256=full.sha(record))
        fb=full.prior.read(full.prior.PANELS[row["panel"]]/"feedback_verified.json")
        f=fb["images"][name]
        assert raw["feedback"]==row["feedback"]==f["feedback"] and f["rgb"]==row["rgb_sha256"]
        im=full.prior.pixels(images,{k:row[k] for k in ("image","row","rgb_sha256","split")})
        sample=proc(text=[raw["template"]],images=[im],return_tensors="pt")
        assert torch.equal(sample.input_ids,raw["context_ids"][0])
        assert full.prior.tensor_sha(sample.pixel_values)==raw["pixel_values"]
        assert sample.input_ids.tolist()==o["prefix_ids"][0]
        inputs.append((row,im,sample,f,dict(record=str(record),record_sha256=full.sha(record),feedback_manifest=str(full.prior.PANELS[row["panel"]]/"feedback_verified.json"),
                   feedback_manifest_sha256=full.sha(full.prior.PANELS[row["panel"]]/"feedback_verified.json"),
                   classifier=fb["classifier"],clip=fb["clip"],pixel_values_sha256=raw["pixel_values"])))
    assert len(natural_refs)==34
    full.save(ROOT/"sources.json",dict(adapter=full.INITIAL,starting_observations=full.sha(archived),canonical=CALL,
              historical_adapter=cfg["adapter"],matched_raw_r0=natural_refs,roster_sha256=full.sha(full.SOURCE/"inputs/roster.json"),
              rollout=full.sha(Path(sys.modules["rollout"].__file__)),source_code=full.sha(Path(__file__))))
    with torch.no_grad():
        for _ in range(5):
            hot(TRANS(inputs[5][1])[None].cuda(),eos[5]["hidden"][None].cuda())
    summary=[];outputs=[]
    for i,((r,im,sample,feedback,src),o) in enumerate(zip(inputs,eos)):
        name=r["image"]
        fine.cup=hot if i else cold
        generate=model.generate
        rounds=[]
        logits={}
        fixed=FixedFirstRound()
        def tracked(**kw):
            first=not rounds
            if first:
                assert not kw.get("do_sample") and "logits_processor" not in kw
                response=generate(**kw,logits_processor=LogitsProcessorList([fixed]),output_logits=True)
                ids=response.sequences[0,kw["input_ids"].shape[1]:].tolist()
                assert ids==CALL and len(fixed.scores)==len(CALL)
                assert fixed.scores[0]["natural_argmax"]==EOS
                first_hidden=response.hidden_states[0][-1][0,-1].detach().float().cpu()
                assert torch.equal(first_hidden,o["hidden"])
                logit=response.logits[0][0].float()
                logits.update(raw_eos=float(logit[EOS]),raw_tool=float(logit[CALL[0]]),raw_argmax=int(logit.argmax()),
                              processed_eos=fixed.scores[0]["processed_eos"],processed_tool=fixed.scores[0]["processed_tool"],
                              processed_argmax=fixed.scores[0]["natural_argmax"])
                logits["raw_eos_minus_tool"]=logits["raw_eos"]-logits["raw_tool"]
                logits["processed_eos_minus_tool"]=logits["processed_eos"]-logits["processed_tool"]
            else:
                assert not kw.get("do_sample") and "logits_processor" not in kw
                response=generate(**kw)
                ids=response.sequences[0,kw["input_ids"].shape[1]:].tolist()
            rounds.append(ids)
            return response
        model.generate=tracked
        try:
            with torch.jit.optimized_execution(i!=0),torch.no_grad():
                base_visual=fine.cup(TRANS(im)[None].cuda(),o["hidden"][None].cuda())[0].cpu()
                assert torch.equal(base_visual,o["visual"])
                new=fine.generate(model,proc,r,im,sample)
        finally:
            model.generate=generate
        assert rounds==new["actions"] and rounds[0]==CALL and 2<=len(rounds)<=3
        assert new["calls"] and all(c==feedback["feedback"] for c in new["calls"])
        assert new["prefix_ids"][0]==o["prefix_ids"][0]
        for j in range(1,len(rounds)):
            text=proc.decode(rounds[j-1],skip_special_tokens=True)
            assert parse_tool_call(text)=="scene_classify"
            append=proc(text=[text+"\n<result>"+feedback["feedback"]+"</result>\n"],return_tensors="pt").input_ids[0].tolist()
            assert new["prefix_ids"][j][0]==new["prefix_ids"][j-1][0]+append
        new.update(round_one_unforced=logits,forced_steps=fixed.scores,source=src,adapter=full.INITIAL,confidence=feedback["confidence"])
        outputs.append(new)
        summary.append(dict(image=name,rounds=rounds,text=[proc.decode(ids,skip_special_tokens=True) for ids in rounds],logits=logits,
                            feedback=new["calls"],confidence=feedback["confidence"],hidden_max_change=float((new["hidden"]-o["hidden"]).abs().max()),
                            visual_l2_change=float((new["visual"]-o["visual"]).norm()),historical_route_present=name in natural_refs))
        if (i+1)%5==0:print("scored",i+1,flush=True)
    assert full.prior.param_digest(named)==before
    full.tensor_save(ROOT/"records/tool.pt",outputs)
    full.tensor_save(ROOT/"records/visuals.pt",dict(images=[r["image"] for r in rows],tool=torch.stack([r["visual"] for r in outputs]),
                direct=torch.stack([r["visual"] for r in eos]),gallery_indices=[r["gallery_index"] for r in rows]))
    full.save(ROOT/"records/routes.json",summary)
    full.save(ROOT/"records/complete.json",dict(preregistration=full.sha(ROOT/"preregistered.json"),sources=full.sha(ROOT/"sources.json"),
              tool=full.sha(ROOT/"records/tool.pt"),visuals=full.sha(ROOT/"records/visuals.pt"),routes=full.sha(ROOT/"records/routes.json"),
              static_parameter_digest=before,terminal_hidden_checks=40,baseline_visual_checks=40))


if __name__=="__main__":
    main()
