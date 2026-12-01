"""Use the Qwen tokenizer's ID-to-token interface when annotating the completed continuation."""
from pathlib import Path
import hashlib
from importlib.util import module_from_spec,spec_from_file_location
spec=spec_from_file_location("feedback_boundary_main",Path(__file__).with_name("run.py"))
run=module_from_spec(spec)
spec.loader.exec_module(run)

assert hashlib.sha256((Path(__file__).parent/"run.py").read_bytes()).hexdigest()==run.full.prior.read(run.ROOT/"preregistered.json")["files"]["code/run.py"]
original=run.analyze
def analyze(proc,actions):
    return original(proc.tokenizer,actions)
run.analyze=analyze
run.main()
