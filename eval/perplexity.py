import os
"""Fixed-seed, token-weighted held-out perplexity using a teacher-forced BF16 forward."""
import csv,datetime,json,math,sys,time
from pathlib import Path
import torch
from transformers import AutoModelForCausalLM,AutoTokenizer

@torch.inference_mode()
def run(path,label):
    out=Path('results')/label
    out.mkdir(exist_ok=True)
    tok=AutoTokenizer.from_pretrained(path)
    model=AutoModelForCausalLM.from_pretrained(path,device_map={'':'cuda'},torch_dtype=torch.bfloat16,attn_implementation='sdpa').eval()
    for name in ('python','english'):
        dst=out/f'{name}.json'
        rows=json.loads((Path('results/fixtures')/f'{name}.json').read_text())
        done=json.loads(dst.read_text()) if dst.exists() else []
        if len(done)==len(rows): continue
        start=time.monotonic()
        torch.cuda.reset_peak_memory_stats()
        for r in rows[len(done):]:
            ids=tok(r['text'],add_special_tokens=False,return_tensors='pt').input_ids[:,:1024].cuda()
            logits=model(ids,use_cache=False).logits[0,:-1].float()
            loss=torch.nn.functional.cross_entropy(logits,ids[0,1:],reduction='sum').item()
            done.append(dict(row=r['row'],tokens=ids.numel()-1,nll=loss))
            tmp=dst.with_suffix('.tmp')
            tmp.write_text(json.dumps(done))
            tmp.replace(dst)
        n=sum(r['tokens'] for r in done)
        metrics=dict(samples=len(done),tokens=n,ppl=math.exp(sum(r['nll'] for r in done)/n))
        with Path('results/results.csv').open('a') as f:
            csv.writer(f).writerow([datetime.datetime.now(datetime.timezone.utc).isoformat(),label,int(os.getenv('EXPERIMENT_STAGE','1')),json.dumps(dict(step=name,seed=42,cap=1024,backend='transformers-sdpa-bf16')),json.dumps(metrics),time.monotonic()-start,torch.cuda.max_memory_allocated()])
        print(name,metrics,flush=True)
if __name__=='__main__': run(*sys.argv[1:])
