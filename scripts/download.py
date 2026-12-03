import hashlib,json,shutil,subprocess,sys
from pathlib import Path
meta=json.loads(Path(sys.argv[1]).read_text())
dest=Path(sys.argv[2])
dest.mkdir(parents=True,exist_ok=True)
for obj in meta['siblings']:
    name=obj['rfilename']
    if len(sys.argv)>3 and name != sys.argv[3]: continue
    if '/' in name or name.startswith('.') or name.endswith('.py'): continue
    path=dest/name
    if path.exists() and path.stat().st_size==obj['size']: continue
    tmp=path.with_suffix(path.suffix+'.partial')
    if shutil.disk_usage(dest).free < obj['size']-(tmp.stat().st_size if tmp.exists() else 0)+2**30: raise RuntimeError('insufficient free storage')
    print(name,flush=True)
    url=f"https://huggingface.co/{meta['id']}/resolve/{meta['sha']}/{name}?download=true"
    subprocess.run(['curl','-fsSL','--retry','4','-C','-','-o',str(tmp),url],check=True)
    assert tmp.stat().st_size==obj['size']
    if 'lfs' in obj:
        with tmp.open('rb') as f: assert hashlib.file_digest(f,'sha256').hexdigest()==obj['lfs']['sha256']
    tmp.replace(path)
