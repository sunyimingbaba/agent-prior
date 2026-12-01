"""Compare the two ranking gradients on the same archived unit training features."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

import caption_ownership as look


def bidirectional_loss(scores, gold):
    def cutoff_loss(matrix, positives):
        best = matrix.masked_fill(~positives, -torch.inf).amax(1)
        top = matrix.masked_fill(positives, -torch.inf).sort(dim=1, descending=True, stable=True).values
        return F.softplus((top[:, [0, 4, 9]] - best[:, None]) / .02).mean()
    return (cutoff_loss(scores, gold) + cutoff_loss(scores.T, gold.T)) / 2


def analyze(bank):
    source = look.PREV / 'inputs'
    gallery = source / 'gallery.npz'
    manifest = look.read(source / 'manifest.json')['files']
    assert look.sha(gallery) == manifest[gallery.name]
    roster = look.read(source / 'roster.json')['rows']
    assert look.sha(source/'roster.json') == manifest['roster.json']
    spec = look.ROOT / 'ownership/inputs/visible_occurrences.json'
    assignments = look.read(spec)
    assert assignments['gallery'] == look.sha(gallery)
    bank_lock = look.REPORTS / 'E3_先验选答的双向召回对照_20261130/training_signal/replay.json'
    assert look.sha(bank) == look.read(bank_lock)['bank_npz_sha256']
    with np.load(gallery) as raw, np.load(bank) as features:
        original = torch.from_numpy(raw['strict_visual']).double()
        visible = torch.from_numpy(features['features'][raw['visible_ids']]).double()
        gold = torch.from_numpy(raw['gold'])
    ids = torch.tensor([r['gallery_index'] for r in roster])
    train = original[ids].requires_grad_()
    scores = (original @ visible.T).index_copy(0, ids, train @ visible.T)
    cols = torch.tensor(assignments['columns'])
    owners = torch.tensor(assignments['owners'])
    own_gold = torch.arange(len(scores))[:, None] == owners[None, :]
    gradients = []
    for matrix, mask in [(scores, gold), (scores[:, cols], own_gold)]:
        gradient = torch.autograd.grad(bidirectional_loss(matrix, mask), train, retain_graph=True)[0]
        gradient -= (gradient * train.detach()).sum(1, keepdim=True) * train.detach()
        gradients.append(gradient)
    cosines = F.cosine_similarity(*gradients, dim=1)
    return {'gallery':look.sha(gallery), 'bank':look.sha(bank), 'assignments':look.sha(spec),
            'rows':dict(zip([r['image'] for r in roster], cosines.tolist(),strict=True)),
            'lower_median':cosines.median().item(), 'midpoint_median':float(np.median(cosines.numpy())),
            'negative':(cosines<0).sum().item(),
            'combined':F.cosine_similarity(gradients[0].flatten(),gradients[1].flatten(),dim=0).item()}


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('bank', type=Path)
    torch.set_num_threads(1)
    result=analyze(parser.parse_args().bank)
    Path(__file__).with_suffix('.json').write_text(json.dumps(result, indent=2)+'\n')
    print({k:result[k] for k in ('lower_median','midpoint_median','negative','combined')})
