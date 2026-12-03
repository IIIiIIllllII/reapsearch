"""Run the same HF perplexity and vLLM generation for each checkpoint in sequence."""
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

root=Path('results')
original=Path(os.environ['HF_HOME'])/'original'
release=Path('/dev/shm/moe-compress/cerebras')
ours=root/'ours-checkpoint'
inference='.venv-inference/bin/python'

def run(*cmd):
    subprocess.run(list(map(str,cmd)),check=True)

def evaluate(label,model):
    out=root/label
    for_ppl=[out/f'{ds}.json' for ds in ('python','english')]
    if not all(p.exists() and len(json.loads(p.read_text()))==64 for p in for_ppl):
        run(sys.executable,'scripts/log_step.py',label,'ppl',sys.executable,'eval/perplexity.py',model,label)
    generated=root/(label+'-vllm')
    sizes={'samples':25,'humaneval':164,'mbpp':378}
    if not all((generated/f'{ds}.json').exists() and len(json.loads((generated/f'{ds}.json').read_text()))==n for ds,n in sizes.items()):
        run(inference,'eval/generate.py',model,label)
    if not all((generated/f'{ds}_eval_results.json').exists() for ds in ('humaneval','mbpp')):
        run(sys.executable,'scripts/log_step.py',label+'-vllm','evalplus-score',sys.executable,'eval/score.py',generated)

# One vLLM engine per checkpoint serves all three generation suites.
for label,model in [('original',original),('cerebras',release)]:
    evaluate(label,model)

decision=json.loads((root/'adaptive'/'selected.json').read_text())
index=ours/'model.safetensors.index.json'
if not index.exists() or any(not (ours/shard).is_file() for shard in set(json.loads(index.read_text())['weight_map'].values())):
    metadata=json.loads((root/'Qwen3-Coder-REAP-25B-A3B.json').read_text())
    weight_size=sum(f['size'] for f in metadata['siblings'] if f['rfilename'].endswith('.safetensors'))
    free=shutil.disk_usage(root).free+shutil.disk_usage(release).free
    if free<weight_size+2**30:
        # Evict only re-downloadable, verified temporary reference shards after evaluation.
        for obj in metadata['siblings']:
            if not obj['rfilename'].endswith('.safetensors'):continue
            shard=release/obj['rfilename']
            if shard.exists() and shard.stat().st_size==obj['size']:
                alias=Path(str(shard)+'.partial')
                if alias.exists() and alias.samefile(shard): alias.unlink()
                shard.unlink()
            if shutil.disk_usage(root).free+shutil.disk_usage(release).free>=weight_size+3*2**30: break
    run(sys.executable,'scripts/pruned_storage.py')
    run(sys.executable,'scripts/log_step.py','ours','prune',sys.executable,'compress/prune_experts.py',original,root/'observer',ours,'--keep',103,'--samples',decision['samples'],'--keep-shared-experts')
kept=root/'our_kept'
kept.mkdir(exist_ok=True)
for p in ours.glob('kept-*.json'):shutil.copyfile(p,kept/p.name)
run(sys.executable,'scripts/compare.py')
evaluate('ours',ours)
run(sys.executable,'scripts/report_metrics.py')
