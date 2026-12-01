"""Use the Qwen tokenizer's ID-to-token interface when annotating the completed continuation."""
from pathlib import Path
import hashlib
import run

assert hashlib.sha256((Path(__file__).parent/"run.py").read_bytes()).hexdigest()==run.full.prior.read(run.ROOT/"preregistered.json")["files"]["code/run.py"]
original=run.analyze
def analyze(proc,actions):
    return original(proc.tokenizer,actions)
run.analyze=analyze
run.main()
