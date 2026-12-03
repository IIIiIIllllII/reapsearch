import csv,json,math
from pathlib import Path

root=Path('results')
report=root/'stage1_report.md'
s=report.read_text()
start=s.index('| Checkpoint |')
end=s.index('\n\n',start)
lines=s[start:end].splitlines()[:2]
for label,name in [('original','Original'),('cerebras','Cerebras'),('ours','Local REAP')]:
    cells=[]
    for ds in ['python','english']:
        path=root/label/f'{ds}.json'
        rows=json.loads(path.read_text()) if path.exists() else []
        cells.append(f"{math.exp(sum(r['nll'] for r in rows)/sum(r['tokens'] for r in rows)):.4f}" if len(rows)==64 else 'pending')
    for ds in ['humaneval','mbpp']:
        path=root/(label+'-vllm')/f'{ds}_eval_results.json'
        if not path.exists():
            cells.append('pending');continue
        values=json.loads(path.read_text())['eval']
        expected=json.loads((root/'fixtures'/f'{ds}.json').read_text())
        assert set(values)=={r['task_id'] for r in expected}
        hits=sum(x[0]['base_status']=='pass' and x[0]['plus_status']=='pass' for x in values.values())
        cells.append(f'{100*hits/len(values):.2f}% ({hits}/{len(values)})')
    lines.append('| '+' | '.join([name,*cells])+' |')
s=s[:start]+'\n'.join(lines)+s[end:]
header='\n## Recorded experiment times\n'
s=s.split(header)[0]+header+'\n| Model | Step | Wall seconds | Peak GiB |\n|---|---|---:|---:|\n'
for row in csv.DictReader((root/'results.csv').open()):
    try: step=json.loads(row['config']).get('step',row['config'])
    except ValueError: step=row['config']
    wall=f"{float(row['wall_time_s']):.2f}" if row['wall_time_s'] else 'unmeasured'
    s+=f"| {row['model']} | {step} | {wall} | {int(row['peak_vram_bytes'])/2**30:.2f} |\n"
pilot=root/'adaptive'/'pilot-448'
if (pilot/'start-epoch').exists():
    s+='\n## Fixed-budget pilot\n\nThe revised run uses 448 packed samples from each of six components (2,688 total), full-model BF16 observation, and vLLM for all generation. The earlier Hugging Face generation results are archived separately. The eight-hour deadline applies to the whole pilot. Only one pilot is scheduled.\n'
    result=pilot/'comparison.json'
    if result.exists():
        d=json.loads(result.read_text())
        s+=f"\nOverall pooled Jaccard is **{d['micro']:.6f}**.\n\n| Layer | Jaccard |\n|---:|---:|\n"
        for k,v in sorted(d['layers'].items(),key=lambda row:int(row[0])):
            s+=f"| {k} | {v['jaccard']:.6f} |\n"
    if (pilot/'stop-reason.txt').exists():
        s+='\nInstance stop trigger: '+(pilot/'stop-reason.txt').read_text().strip()+'.\n'
p=report.with_suffix('.tmp')
p.write_text(s);p.replace(report)
