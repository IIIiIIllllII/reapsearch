"""Sample the release README mix with upstream processors, batch size 1, seed 42."""
import json
import os
import random
import shutil
import sys
from pathlib import Path
import pyarrow as pa
import pyarrow.parquet as pq
import torch
from huggingface_hub import HfApi,hf_hub_download
from transformers import AutoTokenizer

sys.path.insert(0,str(Path('vendor/reap/src').resolve()))
from reap.data import DATASET_REGISTRY, _normalize_messages_for_chat_template, _maybe_json_load

components=[
 ('theblackcat102/evol-codealpaca-v1','c75242318519b5470635e84064baed7c78594020','train.jsonl'),
 ('Salesforce/xlam-function-calling-60k','26d14ebfe18b1f7b524bd39b404b50af5dc97866','xlam_function_calling_60k.json'),
 *[('open-r1/Mixture-of-Thoughts','e55fa28006c0d0ec60fb3547520f775dd42d02cd',name+'/train-') for name in ('code','math','science')],
 ('SWE-bench/SWE-smith-trajectories','08e109b4a59eaeebf80e4675cd125d42e7ac99a4','data/tool-')
]
def data(repo,rev,prefix):
    info=HfApi().dataset_info(repo,revision=rev,files_metadata=True)
    files=[]
    for f in sorted(info.siblings,key=lambda x:x.rfilename):
        if not f.rfilename.startswith(prefix): continue
        assert shutil.disk_usage(os.environ['HF_HOME']).free>f.size+2**30
        files.append(hf_hub_download(repo,f.rfilename,repo_type='dataset',revision=rev))
    if prefix.endswith('.jsonl'):
        with open(files[0]) as f: return [json.loads(s) for s in f]
    if prefix.endswith('.json'):
        with open(files[0]) as f: return json.load(f)
    return pa.concat_tables([pq.read_table(f) for f in files])

def restore(x):
    return tuple(map(restore,x)) if isinstance(x,list) else x

def run():
    rng=random.Random(42)
    tok=AutoTokenizer.from_pretrained(Path(os.environ['HF_HOME'])/'original')
    root=Path('results/calibration-packed')
    root.mkdir(exist_ok=True)
    for group,(repo,rev,prefix) in enumerate(components):
        done=root/f'component-{group}.json'
        if done.exists():
            rng.setstate(restore(json.loads(done.read_text())['rng']))
            continue
        ds=data(repo,rev,prefix)
        processor=DATASET_REGISTRY[repo]
        seen=set()
        accepted=[]
        while len(accepted)<4096 and len(seen)<len(ds):
            seq=torch.zeros((1,16384),dtype=torch.long)
            mask=torch.zeros_like(seq)
            pos=0
            indices=[]
            while pos<16384 and len(seen)<len(ds):
                idx=rng.randint(0,len(ds)-1)
                if idx in seen: continue
                seen.add(idx)
                row=ds.slice(idx,1).to_pylist()[0] if isinstance(ds,pa.Table) else ds[idx]
                row=processor._map_fn(row)
                msgs=_normalize_messages_for_chat_template(row['messages'])
                kwargs={'tools':_maybe_json_load(row['tools'])} if 'tools' in row else {}
                rendered=tok.apply_chat_template(msgs,tokenize=False,add_generation_prompt=False,**kwargs)
                ids=tok(rendered,return_tensors='pt').input_ids
                end=min(16384,pos+ids.shape[-1])
                seq[:,pos:end]=ids[:,:end-pos]
                mask[:,pos:end]=1
                indices.append(idx)
                pos=end+1
            path=root/f'{group:02}-{len(accepted):04}.pt'
            if not path.exists():
                tmp=path.with_suffix('.tmp')
                torch.save(dict(input_ids=seq.int(),attention_mask=mask.bool()),tmp)
                tmp.replace(path)
            accepted.append(indices)
        tmp=done.with_suffix('.tmp')
        tmp.write_text(json.dumps(dict(repo=repo,revision=rev,rows=accepted,rng=rng.getstate())))
        tmp.replace(done)
        del ds

if __name__=='__main__': run()
