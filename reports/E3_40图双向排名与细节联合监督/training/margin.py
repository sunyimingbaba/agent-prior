"""Differentiate the frozen retrieval readout on the actual greedy terminal hidden state."""
import sys
from pathlib import Path

import torch
from torch.nn import functional as F
from rank_directions import RankDirections
from bind import BASE, PANELS, read, sha
from common import QUERY, PromptCheck, tensor_sha

sys.path.insert(0,str(BASE/'dual_input_rfpo_20261126/code'))
from model_run import TRANS, greedy, reader


def grad_norm(grads):
    parts=[v.detach().float().norm() for v in grads if v is not None]
    return float(torch.linalg.vector_norm(torch.stack(parts))) if parts else 0.


class FineReadout:
    def __init__(self):
        self.cup=reader().eval()
        for p in self.cup.parameters():
            p.requires_grad_(False)
        self.directions=RankDirections()
        self.targets={}
        for tag,folder in PANELS.items():
            path=folder/'inputs/vectors.pt'
            assert sha(path)==read(folder/'inputs/manifest.json')['compiled']['vectors.pt']
            self.targets[tag]=torch.load(path,weights_only=True,map_location='cpu')

    def measure(self,model,proc,row,image,sample,params,arm):
        prefixes=[]
        generate=model.generate
        def capture(**kw):
            ids=kw['input_ids'].detach().cpu()
            if not prefixes:
                assert torch.equal(ids,sample.input_ids)
                assert torch.equal(kw['pixel_values'].cpu(),sample.pixel_values)
            prefixes.append(ids.tolist())
            return generate(**kw)
        model.generate=capture
        try:
            actual,actions,calls,_=greedy(model,PromptCheck(proc),image,QUERY,row['feedback'])
        finally:
            model.generate=generate
        assert len(prefixes)==len(actions) and all(x==row['feedback'] for x in calls)
        # At the last sampling step the query ends immediately before the last emitted token.
        inp=sample.to('cuda')
        full=torch.tensor([prefixes[-1][0]+actions[-1][:-1]],device='cuda',dtype=inp.input_ids.dtype)
        args=dict(inp,input_ids=full,attention_mask=torch.ones_like(full))
        replay=model(**args,output_hidden_states=True,use_cache=False,logits_to_keep=1,return_dict=True).hidden_states[-1][0,-1].float()
        actual=actual.detach().clone().float().cuda()
        delta=(actual-replay.detach()).norm()/actual.norm()
        cos=F.cosine_similarity(actual,replay.detach(),dim=0)
        assert cos>.97 and torch.isfinite(delta),(row['image'],cos,delta)
        prior=actual+(replay-replay.detach())
        pix=TRANS(image)[None].cuda()
        visual=self.cup(pix,prior[None])[0]
        hard=self.targets[str(row['panel'])][row['image']][:4].double()
        descent,stats=self.directions.measure(visual,hard,row,arm)
        # Minimizing this stopped linear objective moves the CUP feature along descent.
        loss=-(visual.double()*descent.to(visual.device)).sum()
        grads=torch.autograd.grad(loss,[replay,*params],allow_unused=True)
        assert grads[0] is not None and torch.isfinite(grads[0]).all()
        assert all(p.grad is None and not p.requires_grad for p in self.cup.parameters())
        evidence=dict(hidden=actual.cpu(),replay=replay.detach().cpu(),visual=visual.detach().cpu(),
                      rgb=row['rgb_sha256'],image=row['image'],query=QUERY,actions=actions,calls=calls,
                      prefix_ids=prefixes,tokens_before_terminal=full.detach().cpu(),descent=descent,
                      hidden_gradient=grads[0].detach().cpu())
        stats.update(hidden_grad_norm=float(grads[0].norm()),grad_norm=grad_norm(grads[1:]),
                     relative_hidden_error=float(delta),replay_cosine=float(cos),
                     tokens=sum(map(len,actions)),tool_calls=len(calls))
        return grads[1:],stats,evidence
