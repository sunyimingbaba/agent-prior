"""Reconstruct a frozen LoRA adapter from the GitHub archive."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile

HERE = Path(__file__).resolve().parent
INDEX = json.loads((HERE / "归档索引.json").read_text())
ORIGIN = "git@github.com:sunyimingbaba/agent-prior.git"

def main():
    models = {m["arm"]:m for m in INDEX["models"]}
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm", choices=models)
    parser.add_argument("--repo", type=Path, default=Path.cwd())
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    model = models[args.arm]
    args.output.mkdir(parents=True, exist_ok=True)
    weight = args.output / "adapter_model.safetensors"
    config = args.output / "adapter_config.json"
    git = ["git","-C",str(args.repo)]
    branch = INDEX["branch"]
    ref = "refs/remotes/e3-weight-archive/"+branch
    subprocess.run(git+["fetch","--no-tags",ORIGIN,"refs/heads/"+branch+":"+ref],check=True)
    cfg = subprocess.check_output(git+["show",ref+":"+model["config"]])
    if weight.exists() or (config.exists() and config.read_bytes()!=cfg):
        raise FileExistsError(args.output)
    digest = hashlib.sha256()
    with tempfile.TemporaryDirectory(prefix=".restore-",dir=args.output) as temp:
        staging=Path(temp)/weight.name
        with staging.open("wb") as stream:
            for part in model["parts"]:
                with subprocess.Popen(git+["show",ref+":"+part["path"]],stdout=subprocess.PIPE) as out:
                    while data:=out.stdout.read(1024**2):
                        digest.update(data)
                        stream.write(data)
                    if out.wait():
                        raise RuntimeError(part["path"])
        if digest.hexdigest()!=model["sha256"] or staging.stat().st_size!=model["size"]:
            raise RuntimeError("Adapter checksum or size mismatch")
        if not config.exists():
            with config.open("xb") as stream:
                stream.write(cfg)
        os.link(staging,weight)
    print(weight)

if __name__=="__main__":
    main()
