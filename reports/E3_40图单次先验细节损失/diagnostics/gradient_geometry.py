"""Recover unpreconditioned gradient geometry from the logged pre-clipping norms."""
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT=Path(__file__).resolve().parents[1]


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def quantiles(a):
    q=np.quantile(a,[0,.25,.5,.75,1])
    return dict(zip(('min','q25','median','q75','max'),map(float,q)))


def describe(steps):
    g=np.array([s['rf_norm'] for s in steps])
    w=np.array([s['coefficient']*s['margin']['grad_norm'] for s in steps])
    combined=np.array([s['norm'] for s in steps])
    assert np.all(np.isfinite([g,w,combined])) and np.all(w>0)
    assert np.allclose([np.mean(np.logaddexp(0,-np.array(s['margin']['ab'])/.02)) for s in steps],
                       [s['margin']['loss'] for s in steps],rtol=1e-7,atol=1e-8)
    active=g>0
    assert np.allclose(combined[~active],w[~active],rtol=1e-4,atol=1e-5)
    dot=(combined[active]**2-g[active]**2-w[active]**2)/2
    cos=dot/(g[active]*w[active])
    assert np.all(abs(cos)<=1.002)
    return dict(steps=len(steps), rfpo_nonzero=int(active.sum()), only_aux_nonzero=int((~active).sum()),
                aux_to_rfpo_norm=quantiles(w[active]/g[active]), cosine_before_clipping=quantiles(cos),
                opposed_cosine_below_minus_0_0001=int((cos < -1e-4).sum()),
                first_order_rfpo_opposed_to_combined=int((dot+g[active]**2<0).sum()),
                first_order_aux_opposed_to_combined=int((dot+w[active]**2<0).sum()),
                cosine_of_terminal_replay=quantiles([s['margin']['replay_cosine'] for s in steps]),
                terminal_relative_error=quantiles([s['margin']['relative_hidden_error'] for s in steps]),
                gradient_at_prior=quantiles([s['margin']['hidden_grad_norm'] for s in steps]),
                weighted_aux_gradient=quantiles(w),combined_gradient=quantiles(combined))


def main():
    scale=read(ROOT/'calibration.json')
    lam=scale['coefficient']
    np.testing.assert_allclose(lam*scale['fine_norm']/scale['rf_norm'],.25,rtol=1e-12)
    batches={}
    all_steps=[]
    for b in 'abc':
        path=ROOT/'batches'/b/'models/margin'
        file=path/'steps.json'
        completion=read(path/'complete.json')
        assert digest(file)==completion['scores'] and completion['steps']==40
        steps=read(file)
        assert len(steps)==40 and all(s['coefficient']==lam for s in steps)
        assert steps[0]['zero']['after_weights']
        batches[b]=dict(sha256=digest(file),stats=describe(steps))
        all_steps+=steps
    out={'scale':scale,'batches':batches,'pooled':describe(all_steps),
         'method':'Before clipping, 2 times the dot product equals the squared combined norm minus the two squared component norms. RFPO-zero steps are analyzed separately.'}
    (Path(__file__).parent/'gradient_geometry.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    main()
