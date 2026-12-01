"""Use final AdamW state to recover the last nonzero update when trailing groups were skipped."""
import inspect
import sys

import replicate_inputs as r


def main():
    assert sys.argv[1]=='c'
    s=r.scale
    # The previous exact float64 inverse keeps the same state, names and arithmetic.
    # Only the historical row used for provenance is now the last nonzero update.
    body=inspect.getsource(s.main)
    rule='    assert state["history"][-1]["before_weights"] != state["history"][-1]["after_weights"]'
    replacement='''    history_rows=state["history"]
    last=next(k for k in reversed(history_rows) if k["before_weights"]!=k["after_weights"])
    assert last["step"]==35 and history_rows[-1]["step"]==40
    after=last["after_weights"]
    assert all(k["before_weights"]==k["after_weights"]==after for k in history_rows[last["step"]:])
'''
    assert body.count(rule)==1
    body=body.replace(rule,replacement).replace('step=40, optimizer_step=t','step=last["step"], optimizer_step=t')
    body=body.replace('before_hash=state["history"][-1]["before_weights"], after_hash=state["history"][-1]["after_weights"]',
                      'before_hash=last["before_weights"], after_hash=last["after_weights"]')
    exec(compile(body, str(__file__),'exec'),s.__dict__)
    r.main('c')


if __name__=='__main__':
    main()
