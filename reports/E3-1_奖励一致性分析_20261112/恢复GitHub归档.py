"""Restore one complete archive from its pinned GitHub Git objects."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile

HERE = Path(__file__).resolve().parent
INDEX = json.loads((HERE / "GitHub归档索引.json").read_text())

def main():
    by_name = {Path(r["path"]).name: r for r in INDEX["archives"]}
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", choices=by_name)
    parser.add_argument("--repository", type=Path, default=HERE.parents[1])
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    record = by_name[args.archive]
    output = args.output or args.repository / record["path"]
    output.parent.mkdir(parents=True, exist_ok=True)
    git = ["git", "-C", str(args.repository)]
    commit = INDEX["commit"]
    if subprocess.run(git+["cat-file","-e",commit+"^{commit}"],capture_output=True).returncode:
        subprocess.run(git+["fetch","--no-tags","origin",INDEX["ref"]],check=True)
    digest = hashlib.sha256()
    bytes_written = 0
    with tempfile.TemporaryDirectory(prefix=".restore-",dir=output.parent) as tmp:
        staging = Path(tmp)/"archive"
        with staging.open("wb") as target:
            for path in record["parts"]:
                with subprocess.Popen(git+["show",f"{commit}:{path}"],stdout=subprocess.PIPE) as part:
                    while data := part.stdout.read(1024**2):
                        digest.update(data)
                        bytes_written += target.write(data)
                    if part.wait():
                        raise RuntimeError(f"Git archive part unavailable: {path}")
        if digest.hexdigest() != record["digest"] or bytes_written != record["size"]:
            raise RuntimeError("Archive checksum or size mismatch")
        os.link(staging,output)
    print(output)

if __name__ == "__main__":
    main()
