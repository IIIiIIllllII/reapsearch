"""Run the fixed-budget, six-component pilot and save its overlap."""
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import torch

root=Path('results')
tokens=root/'calibration-packed'
stats=root/'observer'
reference_dir=Path('/dev/shm/moe-compress/cerebras')
download=subprocess.Popen([sys.executable,'scripts/download.py','results/Qwen3-Coder-REAP-25B-A3B.json',str(reference_dir)])
paths=[]
for group in range(6):
    count=len(json.loads((tokens/f'component-{group}.json').read_text())['rows'])
    component=[f'{group:02}-{i:04}.pt' for i in range(min(448,count))]
    if len(component)!=448 or not all((tokens/p).exists() for p in component): raise ValueError('missing packed inputs')
    paths.extend(component)

def save(path,data):
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data,indent=2))
    tmp.replace(path)

name='pilot-448'
run=root/'adaptive'/name
run.mkdir(parents=True,exist_ok=True)
schedule=run/'schedule.json'
save(schedule,paths)
result=run/'comparison.json'
if not result.exists():
    subprocess.run([sys.executable,'scripts/log_step.py','original',name+'-observer',sys.executable,'compress/observe.py',str(Path(os.environ['HF_HOME'])/'original'),str(tokens),str(stats),'--keep-shared-experts','--schedule',str(schedule)],check=True)
    if download.wait()!=0: raise RuntimeError('reference download failed')
    subprocess.run([sys.executable,'compress/recover.py',str(Path(os.environ['HF_HOME'])/'original'),str(reference_dir)],check=True)
    base=json.loads((root/'cerebras_kept_experts.json').read_text())
    if set(base)!=set(map(str,range(48))): raise ValueError('reference mapping incomplete')
    intersections=unions=0
    layers={}
    for k,reference in base.items():
        src=stats/f'layer-{k}.json'
        d=json.loads(src.read_text())
        if d['completed']!=len(paths): raise ValueError('incomplete layer')
        shutil.copyfile(src,run/src.name)
        scores=torch.tensor(d['saliency'],dtype=torch.float64)
        drop=set(scores.topk(len(scores)-len(reference),largest=False).indices.tolist())
        kept=[i for i in range(len(scores)) if i not in drop]
        a,b=set(kept),set(reference)
        intersections+=len(a&b)
        unions+=len(a|b)
        layers[k]=dict(kept=kept,jaccard=len(a&b)/len(a|b))
    save(result,dict(micro=intersections/unions,layers=layers))
overlap=json.loads(result.read_text())['micro']
save(root/'adaptive'/'selected.json',dict(run=name,samples=len(paths),micro=overlap))
