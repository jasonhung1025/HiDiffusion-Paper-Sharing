"""Bundle results and code without model weights, caches or unrelated source."""
import subprocess
import zipfile
from pathlib import Path
from config import HERE, ROOT, OUT

def main():
    if not (OUT/'metrics'/'raw_results.csv').is_file(): raise RuntimeError('Run experiment summary before export')
    # New-file patches also include untracked source, no git add or commit needed.
    sources=sorted(p for p in HERE.iterdir() if p.is_file() and p.suffix in {'.py','.json','.sh','.md'})
    diff=OUT/'environment'/'paper_sharing_code_diff.patch'; diff.parent.mkdir(parents=True,exist_ok=True)
    with diff.open('wb') as f:
        for p in sources:
            r=subprocess.run(['git','diff','--no-index','--','/dev/null',str(p.relative_to(ROOT))],cwd=ROOT,stdout=subprocess.PIPE,stderr=subprocess.PIPE)
            if r.returncode not in (0,1): raise RuntimeError(r.stderr.decode(errors='replace'))
            f.write(r.stdout)
    archive=ROOT/'hidiffusion_paper_sharing_results.zip'; tmp=archive.with_suffix('.tmp.zip')
    with zipfile.ZipFile(tmp,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=5) as z:
        for p in sources: z.write(p,p.relative_to(ROOT))
        for p in sorted(OUT.rglob('*')):
            if p.is_file() and p.name != '.run.lock' and not p.name.endswith('.tmp') and '.tmp.' not in p.name:
                z.write(p,p.relative_to(ROOT))
    tmp.replace(archive); print(f'Export: {archive}')

if __name__=='__main__': main()
