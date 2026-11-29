"""Restore one E3 resume checkpoint from the verified GitHub archive."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile

HERE = Path(__file__).resolve().parent
INDEX = json.loads((HERE/'续训归档索引.json').read_text())
REMOTE = 'git@github.com:sunyimingbaba/agent-prior.git'
BASE = 'ff8ce1f5d48e13dc3d1aca1a8fa801e8f4afb818'

def cmd(*args):
    return subprocess.check_output(['git',*map(str,args)], text=True).strip()

def main():
    models = {r['arm']:r for r in INDEX}
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('arm', choices=sorted(models))
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--repository', type=Path, default=Path.cwd(),
                   help='Existing CUP-code checkout used to avoid re-downloading shared Git history')
    opts = p.parse_args()
    output = opts.output.resolve()
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True,exist_ok=True)
    record = models[opts.arm]
    ref = 'refs/heads/'+record['branch']
    with tempfile.TemporaryDirectory(prefix='e3-resume-restore-') as repo_name:
        repo = Path(repo_name)
        cmd('-C',repo,'init','--bare','--quiet')
        has_base = subprocess.run(['git','-C',str(opts.repository),'cat-file','-e',BASE+'^{commit}'],capture_output=True)
        if has_base.returncode == 0:
            gitdir = cmd('-C',opts.repository,'rev-parse','--path-format=absolute','--git-common-dir')
            (repo/'objects/info/alternates').write_text(str(Path(gitdir)/'objects')+'\n')
            cmd('-C',repo,'update-ref','refs/heads/archive-parent',BASE)
            cmd('-C',repo,'fetch','--no-tags',REMOTE,ref+':'+ref)
        else:
            cmd('-C',repo,'fetch','--no-tags','--depth=1',REMOTE,ref+':'+ref)
        if cmd('-C',repo,'rev-parse',ref) != record['commit']:
            raise RuntimeError('The archive branch no longer points to the indexed commit')
        digest=hashlib.sha256()
        with tempfile.TemporaryDirectory(prefix='.e3-resume-',dir=output.parent) as tmp_name:
            staged=Path(tmp_name)/'resume.pt'
            with staged.open('wb') as target:
                for part in record['parts']:
                    part_size=0
                    with subprocess.Popen(['git','-C',str(repo),'show',ref+':'+part['path']],stdout=subprocess.PIPE) as stream:
                        while data:=stream.stdout.read(1024**2):
                            digest.update(data)
                            part_size+=target.write(data)
                        if stream.wait()!=0 or part_size != part['bytes']:
                            raise RuntimeError(part['path'])
            if digest.hexdigest() != record['sha256'] or staged.stat().st_size != record['size']:
                raise RuntimeError('Checkpoint SHA-256 or size mismatch')
            os.link(staged,output)
    print(output)

if __name__=='__main__':
    main()
