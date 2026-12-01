"""Single-pass strict40 routing at the input to the LM head on the first generated token."""
import os
import hashlib
from collections import Counter
from importlib.util import module_from_spec,spec_from_file_location
from pathlib import Path
import inspect
import sys

import torch
from transformers import LogitsProcessor,LogitsProcessorList

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
BASE=ROOT.parent
UNIQUE=BASE/"strict_full40_20261201"
FROZEN=UNIQUE/"feasibility/strict_centroids/holdout"
STRICT=BASE/"joint_extended40_20261130/models/strict"
START="9a9fbe8faf472d0091b14da48357daeebde07409a810b427eddf092a992fb266"
PANELS={"110":110,"66":66,"24":24}
SOURCE=UNIQUE/"decode/runs/rank"
ARCHIVE=BASE/"joint_extended40_20261130/decode/run.py"
FITTED=BASE/"strict_full40_action_20261201"


def module(name,path):
    spec=spec_from_file_location(name,path);m=module_from_spec(spec);spec.loader.exec_module(m)
    return m

A=module("archives",ARCHIVE)
D=module("canonical_deployment",A.CANONICAL)
read,sha,record=A.read,A.sha,A.record
load=lambda p:torch.load(p,map_location="cpu",weights_only=True)


def bytes_digest(t):
    return hashlib.sha256(t.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()


class FirstToken(LogitsProcessor):
    def __init__(self,fit,arm):
        self.mean=fit["mean"];self.direction=fit[arm]["direction"]
        self.tag=arm;self.prefill=None;self.audit=None
        assert self.mean.dtype==self.direction.dtype==torch.float64 and self.direction.shape==self.mean.shape==(3584,)
    def capture(self,module,args):
        if self.prefill is None:
            self.prefill=args[0][0,-1].detach().to(device="cpu",dtype=torch.float32,copy=True)
            assert self.prefill.shape==(3584,) and torch.isfinite(self.prefill).all()
    def __call__(self,input_ids,scores):
        if self.audit is not None:return scores
        assert self.prefill is not None
        margin=float(torch.dot(self.prefill.double()-self.mean,self.direction))
        tool=margin>0.
        self.audit=dict(route_tool=tool,margin=margin,natural_first=int(scores[0].argmax()),processed_eos=float(scores[0,151645]),
                        processed_tool=float(scores[0,151657]),altered_first=bool(tool and int(scores[0].argmax())!=151657))
        if not tool:return scores
        result=torch.full_like(scores,-torch.inf);result[:,151657]=0.
        return result


def run_image(model,proc,im,row,fit,arm):
    first=FirstToken(fit,arm)
    original=model.generate
    query=A.QUERY
    checked=D.PromptCheck(proc,query)
    prefixes=[];steps=[];pix=[]
    def hooked(**kw):
        assert not kw["do_sample"] and "logits_processor" not in kw
        prefixes.append(kw["input_ids"].cpu().clone())
        pix.append(bytes_digest(kw["pixel_values"]))
        if len(prefixes)==1:
            assert torch.equal(kw["input_ids"].cpu(),checked.first_ids)
            handle=model.get_output_embeddings().register_forward_pre_hook(first.capture)
            try:
                output=original(**kw,logits_processor=LogitsProcessorList([first]))
            finally:
                handle.remove()
            assert first.audit is not None
            assert torch.equal(first.prefill,output.hidden_states[0][-1][0,-1].detach().cpu().float())
            actual=int(output.sequences[0,kw["input_ids"].shape[1]])
            assert actual==(151657 if first.audit["route_tool"] else first.audit["natural_first"])
            first.audit["actual_first"]=actual
        else:
            output=original(**kw)
        steps.append(output.sequences[0,kw["input_ids"].shape[1]:].tolist())
        return output
    model.generate=hooked
    try:h,actions,calls,_=D.greedy(model,checked,im,query,row["feedback"])
    finally:model.generate=original
    assert actions==steps and len(set(pix))==1 and 1<=len(actions)<=3 and len(pix)==len(actions)
    assert all(f==row["feedback"] for f in calls)
    assert checked.actual_query==query and checked.template==A.TEMPLATE
    assert bytes_digest(prefixes[0])==A.TOKEN
    if len(steps)>1:
        for j in range(1,len(steps)):
            surface=proc.decode(steps[j-1],skip_special_tokens=True)
            append=proc(text=[surface+"\n<result>"+row["feedback"]+"</result>\n"],return_tensors="pt").input_ids
            assert torch.equal(prefixes[j],torch.cat([prefixes[j-1],append],1))
    return dict(actual_query=query,template=checked.template,first_input_ids_sha256=A.TOKEN,prior=h,prefix_ids=prefixes,
                actions=actions,calls=calls,first_hidden=first.prefill,route=first.audit,pixel_values_sha256=pix[0],greedy_episodes=1)


def validate_training(model,proc,fit,arm,table):
    rows=read(BASE/"paired_rank20_20261201/inputs/roster.json")["rows"]
    initial=UNIQUE/"evidence/start/greedy.pt"
    assert sha(initial)==read(UNIQUE/"evidence/start/metrics.json")["greedy_sha256"]
    start=load(initial)
    assert sha(FITTED/"records/tool.pt")==read(FITTED/"records/complete.json")["tool"]
    used=load(FITTED/"records/tool.pt")
    assert len(start)==len(used)==len(rows)==40
    flags=[float(torch.dot(o["hidden"].double()-fit["mean"],fit[arm]["direction"]))>0 for o in start]
    assert any(flags) and not all(flags)
    tests=[]
    for i in [flags.index(False),flags.index(True)]:
        r=rows[i];o=start[i];f=used[i]
        row=dict(image=r["image"],rgb=r["rgb_sha256"],row=r["row"],feedback=r["feedback"],split="train")
        got=run_image(model,proc,D.pixels(table,row),row,fit,arm)
        expected=f if flags[i] else o
        assert torch.equal(got["first_hidden"],o["hidden"])
        assert got["route"]["route_tool"]==flags[i] and got["route"]["natural_first"]==151645
        assert got["actions"]==expected["actions"] and got["calls"]==expected["calls"] and torch.equal(got["prior"].float(),expected["hidden"])
        tests.append(dict(image=r["image"],route=got["route"],exact_prompt_hidden=True,actions=got["actions"],exact_prior=True))
    return dict(arm=arm,tensor_decisions_for_all_training=flags,matched_real_episodes=tests)


def audit_strict(run,arm,rows):
    # These archives enter only after the entire arm is saved. They never enter the route.
    strictdir=BASE/"joint_extended40_20261130/decode/runs/strict/records/strict"
    natural=0;eos_equal=0
    for r in rows:
        p=r["panel"];name=r["image"];folder=run/"records"/arm/p
        new=load(folder/(name+".pt"));oldfile=strictdir/p/(name+".pt")
        assert sha(oldfile)==read(strictdir/p/"complete.json")["images"][name]
        old=load(oldfile)
        assert old["rgb"]==new["rgb"] and old["adapter"]==new["adapter"]==START
        if old["actions"]==[[151645]]:
            assert torch.equal(old["prior"].float(),new["first_hidden"])
            eos_equal+=1
        if not new["route"]["route_tool"]:
            assert new["actions"]==old["actions"] and new["calls"]==old["calls"] and torch.equal(new["prior"],old["prior"])
            natural+=1
    return dict(verified_natural_paths=natural,exact_eos_first_hiddens=eos_equal,compared_after_all_images=200)


@torch.inference_mode()
def main(arm):
    assert arm in ("rank","joint")
    assert sha(ARCHIVE)=="5102a99d95a3a15fd91665ad2dd37a566ddad5bb60140c8ab4b0015a701554d6"
    proof=read(SOURCE/"inputs/server_lock.json")
    manifest=read(SOURCE/"inputs/manifest.json",proof["manifest"])
    rows=read(SOURCE/"roster.json",manifest["roster"])
    fb=read(SOURCE/"feedback_verified.json",proof["feedback"])
    assert len(rows)==len({r["rgb"] for r in rows})==len({r["image"] for r in rows})==200 and Counter(r["panel"] for r in rows)==PANELS
    assert all(r["split"]=="train" and fb["checks"][r["rgb"]]["feedback"]==r["feedback"] for r in rows)
    assert sha(STRICT/"adapter/adapter_model.safetensors")==START==read(STRICT/"complete.json")["final"]
    assert sha(A.CANONICAL)==manifest["decoder"]
    assert sha(D.ASSETS/"ucm/ucm_caption_karpathy_label_train.arrow")==proof["arrows"]["train"]
    assert all(sha(Path(inspect.getfile(func)))==proof["functions"][func.__name__] for func in (D.greedy,D.policy,D.reader,D.setup))
    assert sha(BASE/"source_transfer_2h_20261125/scratch/export/cup_native_trace.pt")==proof["reader"]
    freeze=read(FROZEN/"frozen.json");fit=load(FROZEN/"frozen.pt")
    digest=sha(FROZEN/"frozen.pt");assert digest in str(freeze)
    run=HERE/"runs"/arm
    record(run/"roster.json",rows)
    record(run/"feedback_verified.json",fb)
    entries=dict(arm=arm,adapter=START,center_pt=digest,center_lock=sha(FROZEN/"frozen.json"),protocol=sha(FROZEN/"事前协议.md"),
                 producer=sha(Path(__file__)),query=A.QUERY,roster=sha(run/"roster.json"),panels=PANELS,decoder=sha(A.CANONICAL))
    record(run/"inputs/manifest.json",entries)
    lock=dict(proof,manifest=sha(run/"inputs/manifest.json"),holdout_roster=manifest["roster"],route_dtype="float64",center_pt=digest,arm=arm)
    record(run/"inputs/server_lock.json",lock)
    ls=sha(run/"inputs/server_lock.json")
    assert os.environ["CUBLAS_WORKSPACE_CONFIG"]==":4096:8"
    D.setup();torch.use_deterministic_algorithms(True);torch.backends.cudnn.benchmark=False;torch.set_num_threads(2)
    model,proc=D.policy(STRICT);table=D.table("train")
    tested=validate_training(model,proc,fit,arm,table)
    record(run/"training_check.json",tested)
    native=D.reader()
    for panel,count in PANELS.items():
        output=run/"records"/arm/panel;output.mkdir(parents=True,exist_ok=True)
        vectors=[];files={};selected=[r for r in rows if r["panel"]==panel]
        for j,r in enumerate(selected):
            name=r["image"];f=output/(name+".pt")
            key=dict(rgb=r["rgb"],image=name,query=A.QUERY,feedback=r["feedback"],adapter=START,lock=ls,
                     center_pt=digest,arm=arm,row=r["row"],panel=panel,split="train")
            if f.exists():
                z=load(f);assert all(z[k]==v for k,v in key.items())
            else:
                im=D.pixels(table,r)
                episode=run_image(model,proc,im,r,fit,arm)
                visual=native(D.TRANS(im)[None].cuda(),episode["prior"].float()[None].cuda())[0].cpu()
                z=dict(**key,**episode,v=visual)
                D.savept(f,z)
            files[name]=sha(f);vectors.append(z["v"])
            if (j+1)%25==0:print(arm,panel,j+1,flush=True)
        fp=output/"features.pt";D.savept(fp,dict(adapter=START,images=[r["image"] for r in selected],features=torch.stack(vectors)))
        cp=dict(adapter=START,images=files,features=sha(fp),template=A.TEMPLATE,query=A.QUERY,lock=ls,
                torch=str(torch.__version__),device=torch.cuda.get_device_name(),cuda=torch.version.cuda)
        record(output/"complete.json",cp)
    A.ROOT=run;A.PANELS=PANELS
    summary={}
    for p in PANELS:
        rr=[r for r in rows if r["panel"]==p]
        summary[p]=A.verify_and_archive(run,arm,p,rr,START,ls)
        record(run/"records"/arm/p/"archive_index.json",summary[p])
    record(run/"strict_reuse_check.json",audit_strict(run,arm,rows))
    record(run/"complete.json",summary)
    print(arm,"complete",flush=True)


if __name__=="__main__":
    main(sys.argv[1])
