"""Rebuild the training support cache from a matched strict B or C policy."""
from pathlib import Path
import sys

import export as e

BASE=e.BASE
TOP=e.ROOT


def main(seed):
    assert seed in ('b','c')
    cfg=e.read(TOP/'训练图对缓存折外.json')
    assert cfg['alpha']==.2 and cfg['beta']==.1
    assert e.read(TOP/'训练图对缓存留出.json')['pass_gate']
    folder=TOP/'replication'/seed
    old=e.PREVIOUS/'replication'/seed
    strict=BASE/f'joint_extended40_{seed}_20261130/models/strict'
    info=e.read(strict/'complete.json')
    assert e.sha(strict/'adapter/adapter_model.safetensors')==info['final']
    assert e.read(old/'training_decision.json')['initial_sha256']==info['final']
    assert (old/'evidence/start/greedy.pt').is_file()
    folder.mkdir(parents=True,exist_ok=True)
    for name,source in [('scale.json',old/'scale.json'),('实验口径.md',TOP/'独立缓存复验口径.md'),
                        ('preregistered.json',TOP/'collection_lock.json')]:
        p=folder/name
        raw=source.read_bytes()
        assert not p.exists() or p.read_bytes()==raw
        p.write_bytes(raw)
    e.ROOT,e.UNIQUE,e.OUT=folder,old,folder/'baseline'
    e.full.ROOT,e.full.OUT,e.full.MODEL,e.full.INITIAL=folder,e.OUT,strict,info['final']
    e.Data().observe('baseline',reuse40=True)


if __name__=='__main__':
    main(sys.argv[1])
