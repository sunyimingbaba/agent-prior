"""Match TorchScript's cold first CUP readout and warm subsequent reads on both VJP passes."""
from pathlib import Path
import sys
import torch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"training"))
import full
from margin import TRANS,reader

class Runner(full.Runner):
    def __init__(self):
        super().__init__()
        obs=torch.load(full.OUT/"start/greedy.pt",map_location="cpu",weights_only=True)
        assert [o["image"] for o in obs]==[r["image"] for r in self.rows]
        first=self.rows[0]["image"]
        hot=self.fine.cup
        cold=reader().eval()
        for p in cold.parameters():p.requires_grad_(False)
        self.frozen.extend([(p,p._version) for p in cold.parameters()])
        original_generate=self.fine.generate
        original_backward=self.fine.backward
        def matched_generate(model,proc,row,image,sample):
            self.fine.cup=cold if row["image"]==first else hot
            with torch.jit.optimized_execution(row["image"]!=first):
                return original_generate(model,proc,row,image,sample)
        def matched_backward(model,row,image,sample,evidence,direction):
            self.fine.cup=cold if row["image"]==first else hot
            with torch.jit.optimized_execution(row["image"]!=first):
                return original_backward(model,row,image,sample,evidence,direction)
        self.fine.generate=matched_generate
        self.fine.backward=matched_backward
        # Trigger the hot differentiable and inference executor on archived pixels/hidden.
        # Only CUP is called here; the language model generates zero additional priors.
        image,_=self.examples[5]
        x=TRANS(image)[None].cuda()
        h=obs[5]["hidden"][None].cuda()
        for grad in [False, True]:
            with torch.set_grad_enabled(grad):
                for _ in range(4):
                    self.fine.cup(x,h.detach().requires_grad_(grad))
        # Confirm deployed and grad-enabled CUP are exactly the same on the archived vector of every row.
        for row,obs_one,(im,_) in zip(self.rows,obs,self.examples):
            self.fine.cup=cold if row["image"]==first else hot
            with torch.jit.optimized_execution(row["image"]!=first):
                xx=TRANS(im)[None].cuda()
                hh=obs_one["hidden"][None].cuda()
                for grad in (False,True):
                    with torch.set_grad_enabled(grad):
                        visual=self.fine.cup(xx,hh.detach().requires_grad_(grad))[0].detach().cpu()
                    assert torch.equal(visual,obs_one["visual"]),(row["image"],grad)
        self.start_obs=obs

    def generate(self,tag):
        if tag!="start":
            return super().generate(tag)
        metrics=full.prior.read(full.OUT/tag/"metrics.json")
        assert full.sha(full.OUT/tag/"greedy.pt")==metrics["greedy_sha256"]
        visual=torch.stack([o["visual"] for o in self.start_obs])
        stats,signals=full.metric_vectors(visual,self.fine,self.rows,self.pairs)
        assert all(v==metrics[k] for k,v in stats.items())
        return self.start_obs,metrics,signals

if __name__=="__main__":
    full.Runner=Runner
    full.main()
