from pathlib import Path
import sys
import torch
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"training"))
import full
from margin import reader, TRANS
full.prior.setup()
torch.use_deterministic_algorithms(True)
torch.backends.cudnn.benchmark=False
images=full.prior.table("train")
ev=torch.load(ROOT/"evidence/start/greedy.pt",map_location="cpu",weights_only=True)
rows=full.prior.read(full.SOURCE/"inputs/roster.json")["rows"]
pix=[TRANS(full.prior.pixels(images,{k:r[k] for k in ("image","row","rgb_sha256","split")}))[None].cuda() for r in rows]
def value(cup,i,grad):
    with torch.set_grad_enabled(grad):
        x=cup(pix[i],ev[i]["hidden"][None].cuda().requires_grad_(grad))[0].detach().cpu()
    return (x-ev[i]["visual"]).abs().max().item()
for optimize in [True,False]:
    cup=reader().eval()
    for p in cup.parameters():p.requires_grad_(False)
    with torch.jit.optimized_execution(optimize):
        for grad in [False,True,False,True]:
            print(optimize,grad,[value(cup,i,grad) for i in range(9)],flush=True)
