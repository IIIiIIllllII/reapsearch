"""Collect routed-expert output norms and top-k weights for unpadded single sequences."""
import argparse
import hashlib
import json
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM


class LayerObserver:
    def __init__(self, block):
        self.block = block
        self.stats = torch.zeros((4,len(block.experts)),device=block.gate.weight.device,dtype=torch.float64)
        self.hooks = [block.gate.register_forward_hook(self.route)]
        for i,expert in enumerate(block.experts):
            self.hooks.append(expert.register_forward_hook(self.expert_hook(i)))

    def route(self, module, inputs, output):
        if isinstance(output, tuple):
            ids, weights = output[:2]
            self.slot_first = False  # HF DeepSeek-V3 visits tokens in token-major order.
        else:
            weights, ids = output.float().softmax(-1).topk(self.block.top_k)
            self.slot_first = True  # HF Qwen3 MoE dispatches in top-k-slot-major order.
        self.ids = ids
        self.weights = weights.float()/weights.float().sum(-1,keepdim=True)

    def expert_hook(self, i):
        def collect(module, inputs, output):
            if self.slot_first:
                slot,token = torch.where(self.ids.T==i)
            else:
                token,slot = torch.where(self.ids==i)
            valid = self.mask[token]
            weights = self.weights[token,slot][valid]
            norms = output.norm(dim=-1)[valid]
            self.stats[0,i] += norms.numel()
            self.stats[1,i] += weights.sum(dtype=torch.float64)
            self.stats[2,i] += norms.sum(dtype=torch.float64)
            self.stats[3,i] += (weights*norms).sum(dtype=torch.float64)
        return collect


@torch.inference_mode()
def run(args):
    from recover import save
    source = Path(args.tokens)
    files = sorted(source.glob('*.pt'))
    if args.schedule:
        names=json.loads(Path(args.schedule).read_text())
        files=[source/name for name in names]
        if len(files)!=len(set(files)) or not all(f.is_file() for f in files):
            raise ValueError('invalid calibration schedule')
    if not files: raise ValueError('expected one tensor of unpadded token IDs per sample')
    checkpoint = Path(args.output)
    checkpoint.mkdir(exist_ok=True,parents=True)
    metadata = {
        'model_path':str(Path(args.model).resolve()),
        'config_sha256':hashlib.sha256((Path(args.model)/'config.json').read_bytes()).hexdigest(),
        'weight_index_sha256':hashlib.sha256((Path(args.model)/'model.safetensors.index.json').read_bytes()).hexdigest(),
        'input_directory':str(source.resolve()),'renormalize_topk':True,
        'keep_shared_experts':args.keep_shared_experts,
    }
    manifest=checkpoint/'manifest.json'
    if manifest.exists() and json.loads(manifest.read_text())!=metadata:
        raise ValueError('existing observer output belongs to a different run')
    save(manifest,metadata)
    if args.schedule:
        saved=checkpoint/'schedule.json'
        schedule=[f.name for f in files]
        if saved.exists():
            previous=json.loads(saved.read_text())
            if schedule[:len(previous)]!=previous:
                raise ValueError('resume schedule changed')
        else:
            previous=sorted(f.name for f in source.glob('*.pt'))
            for path in checkpoint.glob('layer-*.json'):
                count=json.loads(path.read_text())['completed']
                if schedule[:count]!=previous[:count]: raise ValueError('existing statistics use different samples')
        save(saved,schedule)
        if len(list(checkpoint.glob('layer-*.json')))==48 and all(json.loads(p.read_text())['completed']==len(schedule) for p in checkpoint.glob('layer-*.json')):
            return
    model = AutoModelForCausalLM.from_pretrained(args.model,torch_dtype=torch.bfloat16,device_map={'':'cuda'}).eval()
    observers = {i:LayerObserver(layer.mlp) for i,layer in enumerate(model.model.layers) if hasattr(layer.mlp,'experts')}
    starts = {}
    for i,observer in observers.items():
        path = checkpoint/f'layer-{i}.json'
        d = json.loads(path.read_text()) if path.exists() else {}
        starts[i] = d.get('completed',0)
        if d: observer.stats.copy_(torch.tensor(d['stats'],dtype=torch.float64))
    first=min(starts.values())
    begin=time.monotonic()
    for n in range(first,len(files)):
        # A crash between per-layer writes can leave some layers one step ahead.
        ahead = {i:o.stats.clone() for i,o in observers.items() if starts[i]>n}
        batch=torch.load(files[n],weights_only=True)
        ids=batch['input_ids'].cuda().long()
        mask=batch['attention_mask'].cuda()
        for observer in observers.values(): observer.mask=mask.flatten()
        model.model(input_ids=ids,attention_mask=mask,use_cache=False)
        for i,o in observers.items():
            if i in ahead:
                o.stats.copy_(ahead[i])
                continue
            saliency = o.stats[3]/o.stats[0].clamp_min(1)
            save(checkpoint/f'layer-{i}.json',dict(completed=n+1,stats=o.stats.tolist(),saliency=saliency.tolist()))

        if n==first or (n+1)%10==0:
            elapsed=time.monotonic()-begin
            print(f'Completed {n+1}/{len(files)} packed sequences; {elapsed/(n+1-first):.2f} seconds per sequence',flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for arg in ('model','tokens','output'): p.add_argument(arg)
    p.add_argument('--schedule')
    p.add_argument('--keep-shared-experts',action='store_true',required=True)
    run(p.parse_args())
