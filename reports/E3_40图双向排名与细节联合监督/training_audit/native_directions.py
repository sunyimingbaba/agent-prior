"""Independent NumPy cutoffs, tangent gradients and native CUP finite differences."""
from pathlib import Path
import numpy as np
import torch


def sigmoid(x):
    return np.exp(-np.logaddexp(0, -x))


def cutoff(matrix, gold):
    q = np.arange(len(matrix))[:, None]
    best = np.where(gold, matrix, -np.inf).max(axis=1)
    winners = gold & (matrix == best[:, None])
    ordered = np.argsort(np.where(gold, np.inf, -matrix), axis=1, kind="stable")
    negatives = ordered[:, (0, 4, 9)]
    gaps = (matrix[q, negatives] - best[:, None]) / .02
    slope = sigmoid(gaps) / (.02 * gaps.size)
    grad = -winners.astype(float)
    grad *= (slope.sum(1) / winners.sum(1))[:, None]
    grad[q, negatives] += slope
    return float(np.logaddexp(0, gaps).mean()), grad


def tangent(x, g):
    v = -(g - (x @ g) * x)
    n = np.linalg.norm(v)
    return (v / n if n > 0 else v), float(n)


def independent(x, row, hard, texts, initial, gold, arm):
    index = row["gallery_index"]
    x = x / np.linalg.norm(x)
    matrix = initial.copy()
    matrix[index] = texts @ x
    i2t, g1 = cutoff(matrix, gold)
    t2i, g2 = cutoff(matrix.T, gold.T)
    rg = ((g1[index] + g2[:, index]) / 2) @ texts
    diffs = hard[::2] - hard[1::2]
    ab = diffs @ x
    dg = -(sigmoid(-ab / .02) @ diffs) / (.02 * len(ab))
    r, nr = tangent(x, rg)
    d, nd = tangent(x, dg)
    both = r + d
    chosen = both / np.linalg.norm(both) if arm == "joint" and np.linalg.norm(both) > 0 else r
    return dict(ab=ab, rank_loss=(i2t+t2i)/2, i2t=i2t, t2i=t2i,
                detail_loss=float(np.logaddexp(0, -ab/.02).mean()),
                r=r, d=d, nr=nr, nd=nd, direction=chosen, rank_full=rg, detail_full=dg,
                other_text_negative_gradient_columns=int(np.count_nonzero((g2[:, index] != 0) & ~gold[index])))


def audit_probe(reader, row, probe, step, hard, text, initial, gold, arm, endpoints):
    x=probe["visual"].double().numpy()
    data=independent(x, row, hard, text, initial, gold, arm)
    m=step["margin"]
    np.testing.assert_allclose(m["ab"],data["ab"],atol=1e-14,rtol=1e-12)
    for k,target in (("rank_loss","rank_loss"),("rank_i2t","i2t"),("rank_t2i","t2i"),
                     ("loss","detail_loss"),("rank_tangent_norm","nr"),("detail_tangent_norm","nd")):
        np.testing.assert_allclose(m[k],data[target],atol=1e-12,rtol=1e-9)
    direction=probe["descent"].double().numpy()
    np.testing.assert_allclose(direction, data["direction"],atol=1e-10,rtol=1e-9)
    assert np.isfinite(direction).all() and abs(m["direction_norm"]-np.linalg.norm(direction))<1e-12
    if data["nr"] and data["nd"]:
        assert abs(data["r"] @ data["d"] - m["rank_detail_cosine"]) < 1e-10
    hidden=probe["hidden"].float()
    pixels=reader.native.preprocess(reader.rgb(reader.images,row))[None]
    def embed(h):
        with torch.no_grad():
            return reader.native.img_embeds(pixels,agent_hidden=h[None])["image_feats"][0].double().numpy()
    native=embed(hidden)
    np.testing.assert_allclose(native,x,atol=1e-5,rtol=1e-5)
    assert torch.equal(probe["tokens_before_terminal"],torch.tensor([probe["prefix_ids"][-1][0]+probe["actions"][-1][:-1]]))
    assert torch.allclose(probe["hidden"],probe["replay"],atol=0,rtol=0)
    grad=probe["hidden_gradient"].float()
    assert torch.isfinite(grad).all() and (grad.norm()>0 or not np.any(direction))
    record=dict(step=step["step"], same_ab_sign=bool(np.array_equal(np.array(m["ab"])>0,data["ab"]>0)),
                native_visual_error=float(np.max(abs(x-native))),direction_absolute_error=float(np.max(np.abs(direction-data["direction"]))),
                negative_text_columns=data["other_text_negative_gradient_columns"],tool_calls=len(probe["calls"]),
                tokens=sum(map(len,probe["actions"])), terminal_token=probe["actions"][-1][-1])
    if endpoints:
        if grad.norm()>0:
            h=grad/grad.norm();eps=.05
            fd=( -(embed(hidden+eps*h) @ direction) + embed(hidden-eps*h) @ direction)/(2*eps)
            analytical=float(grad.norm())
            assert abs(fd-analytical)<max(.00004, .04*analytical),(fd,analytical)
            record.update(hidden_derivative_cpu=fd,hidden_derivative_autograd=analytical)
        # Re-evaluate nonlinear losses against an infinitesimal step along the actual update.
        interior=x/np.linalg.norm(x);eps=1e-7
        plus=independent(interior+eps*direction,row,hard,text,initial,gold,arm)
        minus=independent(interior-eps*direction,row,hard,text,initial,gold,arm)
        for task in ("rank","detail"):
            fd=(plus[task+"_loss"]-minus[task+"_loss"])/(2*eps)
            analytical=data[task+"_full"]@direction
            assert abs(fd-analytical)<max(2e-7,.01*abs(analytical)),(task,fd,analytical)
            record[task+"_directional_fd"]=float(fd)
            record[task+"_directional_analytic"]=float(analytical)
    return record
