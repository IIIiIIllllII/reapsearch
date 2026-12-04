import json,os,shutil
from pathlib import Path

root=Path('results/stage2')
source=Path('results/calibration-packed')
scratch=Path('/dev/shm/reap-stage2')
model=Path(os.environ['HF_HOME'])/'original'
def save(path,value):
    path.parent.mkdir(exist_ok=True,parents=True)
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value,indent=2))
    tmp.replace(path)

def download(repo,rev,name,size):
    import requests,hashlib
    scratch.mkdir(exist_ok=True,parents=True)
    path=scratch/name.split('/')[-1]
    if path.exists() and path.stat().st_size==size:return path
    if shutil.disk_usage(scratch).free<size+512*1024**2: raise RuntimeError('insufficient scratch space')
    url=f'https://huggingface.co/datasets/{repo}/resolve/{rev}/{name}'
    with requests.get(url,stream=True,timeout=(20,120)) as response:
        response.raise_for_status()
        temp=path.with_suffix('.download')
        with temp.open('wb') as f:
            for chunk in response.iter_content(4*2**20): f.write(chunk)
        if temp.stat().st_size!=size: raise ValueError('incomplete file')
        temp.replace(path)
    return path
