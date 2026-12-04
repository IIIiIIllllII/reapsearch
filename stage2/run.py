"""Make the mix comparison first, lock selection and reuse scores for every ratio."""
import json
import math
import os
import shutil
import subprocess
import sys
from pathlib import Path
import numpy as np
from common import root,scratch,source,model,save

os.environ['EXPERIMENT_STAGE']='2'
py=sys.executable
base=Path('results/observer')
def run(label,step,*cmd):
    with (root/f'{label.replace("/","-")}-{step}.log').open('a') as log:
        env=dict(os.environ)
        if step.endswith('score'):env['TMPDIR']=str(scratch/'tmp')
        if step=='generation':
            cache=root/'.runtime-cache'
            cache.mkdir(exist_ok=True)
            for variable,folder in [('VLLM_CACHE_ROOT','vllm'),('TORCHINDUCTOR_CACHE_DIR','inductor'),('TRITON_CACHE_DIR','triton')]:
                env[variable]=str((cache/folder).resolve())
        proc=subprocess.run([py,'scripts/log_step.py',label,step,*map(str,cmd)],stdout=log,stderr=subprocess.STDOUT,env=env)
    if proc.returncode: raise RuntimeError(f'{label} {step} failed: see {log.name}')

def stats(dir,layer):
    return np.array(json.loads((dir/f'layer-{layer}.json').read_text())['stats'],dtype=np.float64)

def observe(kind,sign):
    schedule=root/f'{kind}-schedule.json'
    files=json.loads(schedule.read_text())
    dest=root/f'{sign}-{kind}'
    layers=[dest/f'layer-{i}.json' for i in range(48)]
    if all(p.exists() and json.loads(p.read_text())['completed']==len(files) for p in layers): return
    inputs=source if sign=='minus' else scratch/'tokens'/kind
    run('M1' if kind=='english' else 'M2',f'{sign}-{kind}',py,'compress/observe.py',model,inputs,dest,'--keep-shared-experts','--schedule',schedule)

def combine(original,dest,kind):
    tokens=sum(r['valid_tokens'] for r in json.loads((root/f'{kind}-manifest.json').read_text())['packs'])
    for i in range(48):
        before=stats(original,i)
        minus=stats(root/f'minus-{kind}',i)
        plus=stats(root/f'plus-{kind}',i)
        assert minus[0].sum()==plus[0].sum()==tokens*8
        combined=before-minus+plus
        if np.any(combined<0) or combined[0].sum()!=before[0].sum():raise ValueError('invalid combined statistics')
        score=combined[3]/np.maximum(1,combined[0])
        save(dest/f'layer-{i}.json',dict(completed=2688,stats=combined.tolist(),saliency=score.tolist()))
    return int(combined[0].sum()/8),tokens

def scorecounts(label,suite):
    path=Path('results')/(label+'-vllm')/f'{suite}_eval_results.json'
    data=json.loads(path.read_text())
    if suite=='lcb':
        assert len(data)==256
        return [sum(v['passed'] for v in data.values()),len(data)]
    scores=data['eval']; assert len(scores)=={'humaneval':164,'mbpp':378}[suite]
    return [sum(r[0]['base_status']==r[0]['plus_status']=='pass' for r in scores.values()),len(scores)]

def ppl(label,suite):
    data=json.loads((Path('results')/label/f'{suite}.json').read_text())
    assert len(data)==64
    return math.exp(sum(x['nll'] for x in data)/sum(x['tokens'] for x in data))

def evaluate(mix,keep,statsdir,existing=None):
    label=f'stage2/{mix}-{keep}'
    marker=root/f'{mix}-{keep}-metrics.json'
    if marker.exists():return json.loads(marker.read_text())
    checkpoint=model if keep==128 else scratch/'checkpoints'/f'{mix}-{keep}'
    if keep!=128:
        # This directory is owned by this single sweep. Kept IDs and stats are persistent.
        needed=int(2e9+59e9*keep/128)
        resident=sum(p.stat().st_size for p in checkpoint.glob('*.safetensors'))
        if shutil.disk_usage(scratch).free+resident<needed:raise RuntimeError('insufficient checkpoint scratch')
        run(label,'prune',py,'compress/prune_experts.py',model,statsdir,checkpoint,'--keep',keep,'--samples',2688,'--keep-shared-experts')
        kept={str(i):json.loads((checkpoint/f'kept-{i}.json').read_text()) for i in range(48)}
        if any(len(ids)!=keep or len(set(ids))!=keep for ids in kept.values()):
            raise ValueError('invalid kept-expert set')
        if existing=='ours':
            for layer,ids in kept.items():
                reference=json.loads((Path('results/our_kept')/f'kept-{layer}.json').read_text())
                if reference!=ids:
                    raise ValueError(f'Stage 1 metric reuse requires identical experts at layer {layer}')
        save(root/f'{mix}-{keep}-kept.json',kept)
    if not existing:run(label,'ppl',py,'eval/perplexity.py',checkpoint,label)
    out=Path('results')/(label+'-vllm')
    suites={'lcb':256}
    if not existing:suites.update(samples=25,humaneval=164,mbpp=378)
    if not all((out/f'{k}.json').exists() and len(json.loads((out/f'{k}.json').read_text()))==v for k,v in suites.items()):
        run(label,'generation','.venv-inference/bin/python','eval/generate.py',checkpoint,label,'--lcb',scratch/'lcb-prompts.json',*(['--lcb-only'] if existing else []))
    if not existing:run(label+'-vllm','evalplus-score',py,'eval/score.py',out)
    run(label,'lcb-score',py,'stage2/lcb_score.py',out)
    metrics=dict(mix=mix,keep=keep,pruned=(128-keep)/128)
    ev=existing or label
    for suite in ('english','python'):metrics[suite]=ppl(ev,suite)
    for suite in ('mbpp','humaneval'):metrics[suite]=scorecounts(ev,suite)
    metrics['lcb']=scorecounts(label,'lcb')
    save(marker,metrics)
    import csv,datetime
    with Path('results/results.csv').open('a') as f:
        csv.writer(f).writerow([datetime.datetime.now(datetime.timezone.utc).isoformat(),label,2,json.dumps(dict(step='completed-config',mix=mix,keep=keep,evalplus_backend='vllm',lcb_seed=42)),json.dumps(metrics),0,0])
    subprocess.run([py,'stage2/report.py'],check=True)
    if checkpoint!=model:shutil.rmtree(checkpoint)
    return metrics

def main():
    (scratch/'tmp').mkdir(exist_ok=True,parents=True)
    for kind,mix,prior in [('english','M1',base),('chat','M2',root/'M1')]:
        for sign in ('minus','plus'):observe(kind,sign)
        total,n=combine(prior,root/mix,kind)
        save(root/f'{mix}-budget.json',dict(valid_tokens=total,replaced_tokens=n,replaced_fraction=n/total))
    original=evaluate('base',128,base,'original')
    candidates=[evaluate('M0',103,base,'ours')]
    candidates.extend(evaluate(m,103,root/m) for m in ['M1','M2'])
    loss=lambda x:.5*(math.log(x['english']/original['english'])+math.log(x['python']/original['python']))
    best=min(candidates,key=loss)
    # Values within 1% in geometric mean PPL are tied. Break ties on the two Stage 1 coding suites.
    tied=[x for x in candidates if loss(x)-loss(best)<=math.log(1.01)]
    ranked=sorted(tied,key=lambda x:(-sum(x[k][0]/x[k][1] for k in ('humaneval','mbpp')),loss(x),x['mix']))
    winner=ranked[0]['mix']
    save(root/'selection.json',dict(best=winner,balanced_log_loss={x['mix']:loss(x) for x in candidates},tied=[x['mix'] for x in tied]))
    for mix in dict.fromkeys(['M0',winner]):
        for keep in (96,64,48,32):
            evaluate(mix,keep,base if mix=='M0' else root/mix)

if __name__=='__main__':main()
