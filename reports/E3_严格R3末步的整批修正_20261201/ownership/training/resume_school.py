"""Reuse the exact strict endpoint and verified differentiable readout for the occurrence protocol."""
import os
from pathlib import Path
import sys

import torch

ROOT=Path(__file__).resolve().parents[1]
UNIQUE=ROOT.parent/"strict_full40_20261201"
assert (UNIQUE/"replay_fix/resume_two_heads.py").is_file()
sys.path.insert(0,str(UNIQUE/'replay_fix'))
import resume_two_heads as fixed
import full
import occurrence

full.ROOT=ROOT
full.OUT=ROOT/'evidence'
full.metric_vectors=occurrence.metric_vectors


class Runner(fixed.Runner):
    def __init__(self):
        saved=full.OUT
        full.OUT=UNIQUE/'evidence'
        try:
            super().__init__()
        finally:
            full.OUT=saved
        full.save(ROOT/'reuse_lock.json',dict(original_start=full.sha(UNIQUE/'evidence/start/greedy.pt'),
                  original_runner=full.sha(UNIQUE/'training/full.py'),matched_runner=full.sha(UNIQUE/'replay_fix/resume_two_heads.py'),
                  runner=full.sha(Path(__file__)),target=full.sha(ROOT/'training/occurrence.py'),
                  occurrence=full.sha(ROOT/'inputs/visible_occurrences.json'),fixed_start=full.INITIAL))

    def generate(self,tag):
        if tag!='start':
            return super().generate(tag)
        folder=full.OUT/tag
        folder.mkdir(parents=True,exist_ok=True)
        archive=UNIQUE/'evidence/start/greedy.pt'
        pointer=folder/'greedy.pt'
        if not pointer.exists():
            os.link(archive,pointer)
        assert full.sha(pointer)==full.sha(archive)
        visual=torch.stack([o['visual'] for o in self.start_obs])
        full.tensor_save(folder/'visuals.pt',dict(images=[r['image'] for r in self.rows],visual=visual,
             gallery_indices=[r['gallery_index'] for r in self.rows],weights_digest=self.start_digest))
        stats,signals=full.metric_vectors(visual,self.fine,self.rows,self.pairs)
        stats.update(visuals_sha256=full.sha(folder/'visuals.pt'),greedy_sha256=full.sha(pointer),
                     prior_archive=str(archive))
        full.save(folder/'metrics.json',stats)
        return self.start_obs,stats,signals


if __name__=='__main__':
    lock=full.prior.read(ROOT/'preregistered.json')
    assert full.sha(UNIQUE/'training/full.py')==lock['base_implementation']
    assert full.sha(ROOT/'training/occurrence.py')==lock['method']
    assert full.sha(ROOT/'inputs/visible_occurrences.json')==lock['visible_occurrences']
    full.Runner=Runner
    full.main()
