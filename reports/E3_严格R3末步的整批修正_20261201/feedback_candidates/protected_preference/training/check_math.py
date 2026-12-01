"""CPU regression check of multi-round raw-token DPO against a literal all-graph loss."""
from pathlib import Path
import ast,hashlib
from types import SimpleNamespace
import torch
from torch.nn import functional as F

mod=ast.parse(Path(__file__).with_name("dpo.py").read_text())
funcs={"responses","per_round","preference_gap"}
scope=dict(torch=torch,F=F,full=SimpleNamespace(prior=SimpleNamespace(tensor_sha=lambda t:hashlib.sha256(t.numpy().tobytes()).hexdigest())))
exec(compile(ast.Module(body=[f for f in mod.body if isinstance(f,ast.FunctionDef) and f.name in funcs],type_ignores=[]),"<dpo>","exec"),scope)
class Toy(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.theta=torch.nn.Parameter(torch.randn(19,19))
        self.config=SimpleNamespace(vocab_size=19)
    def forward(self,input_ids,logits_to_keep,**kwargs):
        return SimpleNamespace(logits=self.theta[input_ids][:,-logits_to_keep:])
torch.manual_seed(317)
m=Toy()
common=(torch.tensor([[1,2,5]]),(6,3))
later=torch.tensor([[1,2,5,6,3,7,9]])
paths=[[common,(later,(11,12,13))],[common,(later,(10,13))]]
inp=dict(input_ids=common[0],attention_mask=torch.ones_like(common[0]))
case=(inp,paths);refgap=.2
for ch in (0,1):
    m.zero_grad(set_to_none=True)
    r=scope["responses"](m,case,ch)
    gap=scope["preference_gap"](r,ch)
    raw_grad=m.theta.grad.clone()*.1*torch.sigmoid(torch.tensor(-.1*(gap-refgap)))
    m.zero_grad(set_to_none=True)
    prob=[sum(F.log_softmax(m.theta[torch.cat([c.flatten(),torch.tensor(a[:-1])])[-len(a):]],dim=-1)[torch.arange(len(a)),torch.tensor(a)].sum() for c,a in path) for path in paths]
    expected=F.softplus(-.1*(prob[ch]-prob[1-ch]-refgap));expected.backward()
    assert torch.allclose(raw_grad,m.theta.grad,atol=2e-8,rtol=1e-5)
    assert torch.count_nonzero(raw_grad[5])==0
    print("chosen",ch,"max gradient discrepancy",(raw_grad-m.theta.grad).abs().max().item())
