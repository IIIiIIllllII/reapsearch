"""Write independent layer shards and preserve all shared-expert tensors verbatim."""
import argparse
import hashlib
import json
import re
import shutil
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file
from recover import save


def run(args):
    src,dst,stats=map(Path,(args.model,args.output,args.stats))
    dst.mkdir(exist_ok=True,parents=True)
    config=json.loads((src/'config.json').read_text())
    index=json.loads((src/'model.safetensors.index.json').read_text())
    identity=dict(model=str(src.resolve()),index_hash=hashlib.sha256((src/'model.safetensors.index.json').read_bytes()).hexdigest(),keep=args.keep,samples=args.samples,
                  scores={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(stats.glob('layer-*.json'))})
    manifest=dst/'pruning-manifest.json'
    if manifest.exists() and json.loads(manifest.read_text())!=identity:
        raise ValueError('checkpoint directory belongs to another pruning configuration')
    save(manifest,identity)
    groups={}
    for key,shard in index['weight_map'].items():
        layer=re.match(r'model\.layers\.(\d+)\.',key)
        groups.setdefault(int(layer[1]) if layer else -1,[]).append((key,shard))
    new_map={}
    total=0
    for layer,entries in groups.items():
        name=f'group-{layer}.safetensors'
        path=dst/name
        stat=stats/f'layer-{layer}.json'
        routed=any('.mlp.experts.' in key for key,_ in entries)
        keep=None
        if routed:
            record=json.loads(stat.read_text())
            if record['completed']!=args.samples: raise ValueError('incomplete calibration')
            scores=torch.tensor(record['saliency'],dtype=torch.float64)
            drop=set(scores.topk(len(scores)-args.keep,largest=False).indices.tolist())
            keep=[i for i in range(len(scores)) if i not in drop]
            save(dst/f'kept-{layer}.json',keep)
        if not path.exists():
            tensors={}
            for key,shard in entries:
                expert=re.search(r'\.mlp\.experts\.(\d+)\.',key)
                if expert and int(expert[1]) not in keep: continue
                with safe_open(src/shard,framework='pt') as f: tensor=f.get_tensor(key)
                if expert:
                    key=key[:expert.start(1)]+str(keep.index(int(expert[1])))+key[expert.end(1):]
                if keep and '.mlp.gate.' in key and tensor.shape[0]==len(scores): tensor=tensor[keep]
                tensors[key]=tensor
            target=path.resolve()
            tmp=target.with_suffix('.tmp')
            save_file(tensors,tmp,metadata={'format':'pt'})
            tmp.replace(target)
        with safe_open(path,framework='pt') as f:
            for key in f.keys():
                new_map[key]=name
                t=f.get_tensor(key)
                total+=t.numel()*t.element_size()
    for key in ('num_experts','n_routed_experts'):
        if key in config: config[key]=args.keep
    for path in src.iterdir():
        if path.is_file() and path.suffix in {'.json','.txt','.jinja','.model'} and path.name not in {'config.json','model.safetensors.index.json'}: shutil.copyfile(path,dst/path.name)
    save(dst/'config.json',config)
    save(dst/'model.safetensors.index.json',dict(metadata={'total_size':total},weight_map=new_map))

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for arg in ('model','stats','output'): p.add_argument(arg)
    p.add_argument('--keep',type=int,required=True)
    p.add_argument('--samples',type=int,required=True)
    p.add_argument('--keep-shared-experts',action='store_true',required=True)
    run(p.parse_args())
