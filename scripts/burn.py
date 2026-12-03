import csv, datetime, json, os, time
from pathlib import Path
import torch

out = Path('results')
checkpoint = out / 'burn.json'
if checkpoint.exists() and json.loads(checkpoint.read_text()).get('passed'):
    raise SystemExit()
start = time.monotonic()
iterations = 0
errors = 0
try:
    a = torch.randn(8192,8192,device='cuda',dtype=torch.bfloat16)
    ref = a @ a.T
    assert ref.isfinite().all() and (ref.diag()>0).all()
    chunks = [torch.empty(256*1024**2, device='cuda',dtype=torch.uint8) for _ in range(int(torch.cuda.mem_get_info()[0]*0.88)//(256*1024**2))]
    while time.monotonic()-start < 300:
        for i, c in enumerate(chunks):
            c.fill_((i+iterations*127)%256)
        for _ in range(25):
            assert torch.equal(a @ a.T, ref)
        for i, c in enumerate(chunks):
            assert (c == (i+iterations*127)%256).all()
        iterations += 1
        checkpoint.with_suffix('.tmp').write_text(json.dumps(dict(iterations=iterations,elapsed=time.monotonic()-start)))
        checkpoint.with_suffix('.tmp').replace(checkpoint)
except BaseException:
    errors += 1
    raise
finally:
    elapsed = time.monotonic()-start
    metrics = dict(passed=not errors,iterations=iterations,errors=errors)
    csvfile = out/'results.csv'
    with csvfile.open('a') as f:
        w = csv.writer(f)
        if f.tell()==0: w.writerow(['timestamp','model','stage','config','metrics','wall_time_s','peak_vram_bytes'])
        w.writerow([datetime.datetime.now(datetime.timezone.utc).isoformat(),'hardware',0,'8192 BF16 matmul + 88% free VRAM byte patterns',json.dumps(metrics),elapsed,torch.cuda.max_memory_allocated()])
    checkpoint.write_text(json.dumps(dict(**metrics,elapsed=elapsed)))
