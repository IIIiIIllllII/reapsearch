import os
"""Time an external stage command and append its outcome even on failure."""
import csv
import datetime
import json
import subprocess
import sys
import time
from pathlib import Path

model,step,*command=sys.argv[1:]
start=time.monotonic()
proc=subprocess.Popen(command)
peak=0
while proc.poll() is None:
    raw=subprocess.check_output(['nvidia-smi','--query-gpu=memory.used','--format=csv,noheader,nounits'],text=True)
    peak=max(peak,int(raw.strip())*2**20)
    try: proc.wait(timeout=1)
    except subprocess.TimeoutExpired: pass
metrics={'exit_code':proc.returncode}
if step.endswith('-score') and proc.returncode==0:
    for suite in ('humaneval','mbpp'):
        results=Path('results')/model/f'{suite}_eval_results.json'
        if not results.exists(): continue
        rows=json.loads(results.read_text())['eval']
        passes=sum(r[0]['base_status']=='pass' and r[0]['plus_status']=='pass' for r in rows.values())
        metrics[suite+'+']={'passed':passes,'total':len(rows),'pass@1':passes/len(rows)}
path=Path('results/results.csv')
with path.open('a') as f:
    writer=csv.writer(f)
    if f.tell()==0: writer.writerow(['timestamp','model','stage','config','metrics','wall_time_s','peak_vram_bytes'])
    writer.writerow([datetime.datetime.now(datetime.timezone.utc).isoformat(),model,int(os.getenv('EXPERIMENT_STAGE','1')),json.dumps({'step':step,'command':command}),json.dumps(metrics),time.monotonic()-start,peak])
sys.exit(proc.returncode)
