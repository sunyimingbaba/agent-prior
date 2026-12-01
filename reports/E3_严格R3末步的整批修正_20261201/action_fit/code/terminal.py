"""Independently audit one terminal with a forward pass on the real final prefix and archived forced trajectory."""
import sys,torch
from pathlib import Path
from safetensors.torch import load_file
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT.parent/"strict_full40_20261201/training"))
import full
from rollout import parse_tool_call
from margin import TRANS,reader

@torch.inference_mode()
def main():
    full.prior.setup();torch.use_deterministic_algorithms(True);torch.backends.cudnn.benchmark=False
    obs=torch.load(ROOT/"records/tool.pt",weights_only=True,map_location="cpu")[0]
    r=full.prior.read(full.SOURCE/"inputs/roster.json")["rows"][0]
    assert obs["image"]==r["image"]
    src=torch.load(full.prior.ARCHIVE/"records"/r["panel"]/(r["image"]+".pt"),weights_only=True,map_location="cpu")
    model,proc=full.prior.policy("R0")
    saved=load_file(str(full.MODEL/"adapter"/full.WEIGHT))
    for n,p in model.named_parameters():
        if ".lora_" in n:p.copy_(saved[n.replace(".default.",".")])
    im=full.prior.pixels(full.prior.table("train"),{k:r[k] for k in ("image","row","rgb_sha256","split")})
    sample=proc(text=[src["template"]],images=[im],return_tensors="pt").to("cuda")
    prefix=obs["prefix_ids"][-1][0]
    ids=obs["actions"][-1]
    tokens=torch.tensor([prefix+ids[:-1]],device="cuda")
    sample.update(input_ids=tokens,attention_mask=torch.ones_like(tokens))
    forwarded=model(**sample,output_hidden_states=True,use_cache=False,logits_to_keep=1,return_dict=True)
    hidden=forwarded.hidden_states[-1][0,-1].float().cpu()
    assert torch.equal(hidden,obs["hidden"])
    with torch.jit.optimized_execution(False):
        visual=reader().eval()(TRANS(im)[None].cuda(),hidden[None].cuda())[0].cpu()
    assert torch.equal(visual,obs["visual"])
    text=proc.decode(obs["actions"][0],skip_special_tokens=True)
    assert parse_tool_call(text)=="scene_classify" and parse_tool_call(proc.decode(ids,skip_special_tokens=True)) is None
    full.save(ROOT/"evaluation/terminal_audit.json",dict(image=r["image"],first_surface=text,parsed=parse_tool_call(text),
              feedback=obs["calls"],final_tokens=ids,final_surface=proc.decode(ids,skip_special_tokens=True),
              hidden_equal=True,cup_equal=True,prefix_tokens=len(prefix),terminal_dimension=len(hidden),additional_generation=0))
if __name__=="__main__":main()
