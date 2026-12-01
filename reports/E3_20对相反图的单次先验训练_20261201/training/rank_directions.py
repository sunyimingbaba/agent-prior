"""Compute matched unit descent directions on one deployed native CUP image vector."""
import numpy as np
import torch
from torch.nn import functional as F
from bind import BANK, HOME, BANK_HASH, sha


def tangent_direction(position, gradient):
    tangent = gradient - (gradient * position).sum(1, keepdim=True) * position
    norm = tangent.norm()
    return -tangent / norm if norm > 0 else torch.zeros_like(tangent), float(norm)


def cutoff_loss(scores, positives):
    best = scores.masked_fill(~positives, -torch.inf).amax(dim=1)
    ranked = scores.masked_fill(positives, -torch.inf).sort(dim=1, descending=True, stable=True).values
    negative = ranked[:, [0, 4, 9]]
    assert torch.isfinite(negative).all() and torch.isfinite(best).all()
    return F.softplus((negative - best[:, None]) / .02).mean()


class RankDirections:
    def __init__(self):
        assert sha(BANK) == BANK_HASH
        bank = torch.load(BANK, weights_only=True, map_location="cpu")["features"]
        with np.load(HOME / "inputs/gallery.npz") as g:
            self.texts = bank[g["visible_ids"]].double().contiguous()
            self.frozen = torch.from_numpy(g["sim"].copy()).double()
            self.positive = torch.from_numpy(g["gold"].copy())
            self.images = g["images"].tolist()
            baseline = torch.from_numpy(g["strict_visual"].copy()).double() @ self.texts.T
        assert self.frozen.shape == self.positive.shape == (216, 260)
        assert self.texts.shape == (260, 768) and self.positive.dtype == torch.bool
        assert torch.allclose(baseline, self.frozen, atol=1e-12, rtol=0)

    def measure(self, visuals, features, rows, arm):
        indices = [r["gallery_index"] for r in rows]
        assert self.images[indices[0]] == rows[0]["image"] and self.images[indices[1]] == rows[1]["image"]
        assert [r["side"] for r in rows] == [0, 1] and rows[0]["pair"] == rows[1]["pair"]
        assert all(rows[0][k] == rows[1][k][::-1] for k in ("A", "B"))
        hard = torch.stack(features).double().view(2,2,2,-1)
        assert torch.equal(hard[0], hard[1].flip(1))
        x = torch.stack(visuals).detach().cpu().double()
        norms = x.norm(dim=1,keepdim=True)
        assert torch.all((norms-1).abs()<1e-5)
        x = (x / norms).requires_grad_()
        scores = self.frozen.index_copy(0,torch.tensor(indices),x @ self.texts.T)
        i2t = cutoff_loss(scores,self.positive)
        t2i = cutoff_loss(scores.T,self.positive.T)
        retrieval = (i2t + t2i) / 2
        differences = hard[:,:,0] - hard[:,:,1]
        margins = (differences * x[:,None]).sum(-1)
        separation = margins.mean(0)
        bias = (margins[0] - margins[1]) / 2
        detail = F.softplus((bias.abs().detach() - separation) / .02).mean()
        rg = torch.autograd.grad(retrieval,x)[0]
        dg = torch.autograd.grad(detail,x)[0]
        assert torch.allclose(dg[0],-dg[1],atol=1e-12,rtol=1e-12)
        rank,nr = tangent_direction(x.detach(),rg)
        detach,nd = tangent_direction(x.detach(),dg)
        both = rank+detach
        direction = both/both.norm() if arm=="pair" and both.norm()>1e-12 else rank
        assert torch.all((direction*x.detach()).sum(1).abs()<1e-9)
        assert direction.norm()==0 or abs(float(direction.norm())-1)<1e-10
        stats=dict(rank_loss=float(retrieval.detach()),rank_i2t=float(i2t.detach()),rank_t2i=float(t2i.detach()),
                   pair_loss=float(detail.detach()),margins=margins.detach().tolist(),separation=separation.detach().tolist(),
                   bias=bias.detach().tolist(),ranking_tangent_norm=nr,detail_tangent_norm=nd,
                   opposite_raw_error=float((dg[0]+dg[1]).abs().max()),direction_norm=float(direction.norm()),
                   component_norms=direction.norm(dim=1).tolist(),rank_detail_cosine=float((rank*detach).sum()))
        return direction, stats
