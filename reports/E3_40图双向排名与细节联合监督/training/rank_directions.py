"""Compute matched unit descent directions on one deployed native CUP image vector."""
import numpy as np
import torch
from torch.nn import functional as F
from bind import BANK, HOME, BANK_HASH, sha


def unit_tangent(position, gradient):
    tangent = gradient - torch.dot(gradient, position) * position
    size = torch.linalg.vector_norm(tangent)
    return -tangent / size if size > 0 else torch.zeros_like(tangent), float(size)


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

    def measure(self, visual, hard, row, arm):
        index = row["gallery_index"]
        assert self.images[index] == row["image"] and arm in ("rank", "joint")
        x = visual.detach().cpu().double()
        assert x.shape == (768,) and abs(float(x.norm()) - 1) < 1e-5
        x = (x / x.norm()).requires_grad_()
        scores = self.frozen.index_copy(0, torch.tensor([index]), (self.texts @ x)[None])
        i2t = cutoff_loss(scores, self.positive)
        t2i = cutoff_loss(scores.T, self.positive.T)
        rank_loss = (i2t + t2i) / 2
        margins = (hard[::2] - hard[1::2]).double() @ x
        detail_loss = F.softplus(-margins / .02).mean()
        rank, rank_norm = unit_tangent(x.detach(), torch.autograd.grad(rank_loss, x)[0])
        detail, detail_norm = unit_tangent(x.detach(), torch.autograd.grad(detail_loss, x)[0])
        cosine = float(rank @ detail) if rank_norm > 0 and detail_norm > 0 else None
        direction = rank
        if arm == "joint":
            added = rank + detail
            if added.norm() > 1e-12:
                direction = added / added.norm()
        assert torch.isfinite(direction).all() and abs(float(direction @ x.detach())) < 1e-9
        size = float(direction.norm())
        assert size == 0 or abs(size - 1.) < 1e-10
        stats = dict(rank_loss=float(rank_loss.detach()), rank_i2t=float(i2t.detach()), rank_t2i=float(t2i.detach()),
                     loss=float(detail_loss.detach()), ab=margins.detach().tolist(), rank_tangent_norm=rank_norm,
                     detail_tangent_norm=detail_norm, rank_detail_cosine=cosine, direction_norm=size,
                     rank_alignment=float(direction @ rank), detail_alignment=float(direction @ detail))
        return direction, stats
