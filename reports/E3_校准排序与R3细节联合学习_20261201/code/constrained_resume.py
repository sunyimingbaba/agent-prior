"""Recover the frozen trial after adding the progress field required by the shared exporter."""
from pathlib import Path

import torch
from torch.nn import functional as F

import constrained as sealed
import full

OriginalRunner=sealed.Runner


class Runner(OriginalRunner):
    def __init__(self):
        super().__init__()
        evaluate=self.metrics
        members=torch.tensor([[m['index'] for m in p['members']] for p in self.pairs])
        def metrics(visual):
            stats,signals=evaluate(visual)
            worst=torch.tensor(stats['margins'],dtype=torch.float64)[members].amin(1)
            stats['detail_loss']=F.softplus(-worst/.02).mean().item()
            return stats,signals
        self.metrics=metrics

    def generate(self, tag):
        folder=full.OUT/tag
        if not (folder/'metrics.json').is_file():
            return super().generate(tag)
        fp,vp=folder/'greedy.pt',folder/'visuals.pt'
        stats=full.prior.read(folder/'metrics.json')
        assert full.sha(fp)==stats['greedy_sha256'] and full.sha(vp)==stats['visuals_sha256']
        obs=torch.load(fp,map_location='cpu',weights_only=True)
        saved=torch.load(vp,map_location='cpu',weights_only=True)
        x=torch.stack([z['visual'] for z in obs])
        assert torch.equal(x,saved['visual']) and saved['weights_digest']==full.prior.param_digest(self.named)
        now,signals=self.metrics(x)
        assert all(stats[k]==v for k,v in now.items() if k in stats)
        if 'detail_loss' not in stats:
            full.save(folder/'metrics_resume.json',dict(**stats,detail_loss=now['detail_loss']))
        return obs,dict(stats,detail_loss=now['detail_loss']),signals


if __name__=='__main__':
    sealed.Runner=Runner
    sealed.run()
