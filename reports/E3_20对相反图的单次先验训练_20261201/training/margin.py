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

    @torch.no_grad()
    def generate(self,model,proc,row,image,sample):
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
        hidden=actual.detach().clone().float().cpu()
        # End inference tensors before composing a differentiable model replay.
        visual=self.cup(TRANS(image)[None].cuda(),hidden[None].cuda())[0].detach().cpu()
        return dict(image=row['image'],rgb=row['rgb_sha256'],query=QUERY,actions=actions,calls=calls,
                    prefix_ids=prefixes,hidden=hidden,visual=visual)

    def backward(self,model,row,image,sample,evidence,direction):
        full_ids=evidence['prefix_ids'][-1][0]+evidence['actions'][-1][:-1]
        inp=sample.to('cuda')
        full=torch.tensor([full_ids],device='cuda',dtype=inp.input_ids.dtype)
        args=dict(inp,input_ids=full,attention_mask=torch.ones_like(full))
        replay=model(**args,output_hidden_states=True,use_cache=False,logits_to_keep=1,return_dict=True).hidden_states[-1][0,-1].float()
        replay.retain_grad()
        actual=evidence['hidden'].cuda()
        delta=float((actual-replay.detach()).norm()/actual.norm())
        cosine=float(F.cosine_similarity(actual,replay.detach(),dim=0))
        assert cosine>.97
        visual=self.cup(TRANS(image)[None].cuda(),(actual+(replay-replay.detach()))[None])[0]
        assert torch.equal(visual.detach().cpu(),evidence['visual'])
        loss=-(visual.double()*direction.to(visual.device)).sum()
        loss.backward()
        grad=replay.grad
        assert grad is not None and torch.isfinite(grad).all() and all(p.grad is None for p in self.cup.parameters())
        evidence.update(replay=replay.detach().cpu(),tokens_before_terminal=full.detach().cpu(),hidden_gradient=grad.detach().cpu(),descent=direction)
        return dict(relative_hidden_error=delta,replay_cosine=cosine,tokens=sum(map(len,evidence['actions'])),
                    tool_calls=len(evidence['calls']),hidden_grad_norm=float(grad.norm()))
