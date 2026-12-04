import csv,json,math,statistics
from collections import defaultdict
from pathlib import Path
from common import root,save

def read(p):return json.loads(p.read_text())
def pct(pair):return f'{100*pair[0]/pair[1]:.2f}% ({pair[0]}/{pair[1]})'
original=read(root/'base-128-metrics.json') if (root/'base-128-metrics.json').exists() else None
def metricrow(mix,keep):
    path=root/f'{mix}-{keep}-metrics.json'
    if not path.exists():
        previous={('M0',103):'ours',('base',128):'original'}.get((mix,keep))
        if previous:
            cells=[]
            for ds in ('english','python'):
                items=read(Path('results')/previous/(ds+'.json'))
                n=sum(x['tokens'] for x in items)
                cells.append(f"{math.exp(sum(x['nll'] for x in items)/n):.4f}")
            for ds in ('humaneval','mbpp'):
                items=read(Path('results')/(previous+'-vllm')/(ds+'_eval_results.json'))['eval']
                cells.append(pct((sum(x[0]['base_status']==x[0]['plus_status']=='pass' for x in items.values()),len(items))))
            return '| '+' | '.join([mix,f'{(128-keep)/128:.2%}',*cells,'pending'])+' |'
        return f'| {mix} | {(128-keep)/128:.2%} | pending | pending | pending | pending | pending |'
    d=read(path)
    return f"| {mix} | {d['pruned']:.2%} | {d['english']:.4f} | {d['python']:.4f} | {pct(d['humaneval'])} | {pct(d['mbpp'])} | {pct(d['lcb'])} |"

def allmetrics():
    return [read(p) for p in root.glob('*-metrics.json')]

header='| Mix | Pruned | English PPL ↓ | Python PPL ↓ | HumanEval+ | MBPP+ | LCB subset |\n|---|---:|---:|---:|---:|---:|---:|'
s=['# Stage 2 · Qwen3-Coder-30B-A3B-Instruct','## Calibration mix ablation',header,metricrow('base',128)]
s.extend(metricrow(m,103) for m in ['M0','M1','M2'])
s+=['','M0 reuses Stage 1 pilot statistics and its existing perplexity, HumanEval+, MBPP+ and chat outputs. M1 replaces 112 of 448 packs in each component with FineWeb-Edu text. M2 retains this English content and replaces another 269 M0 packs with UltraChat SFT conversations rendered using the Qwen template. Selection is seeded at 42 and stratified by original component. Each replacement keeps its original valid-token mask. The complete context of every retained pack is unchanged. All models retain eight active experts per token.']
if (root/'token-budget.json').exists():
    budget=read(root/'token-budget.json')
    s.append(f"All mixes contain {budget['valid_tokens']:,} non-padding tokens. English supplies {budget['english']['valid_tokens']:,} and chat supplies {budget['chat']['valid_tokens']:,} tokens in their respective replacements.")
for mix in ['M1','M2']:
    path=root/f'{mix}-budget.json'
    if path.exists():
        d=read(path);s.append(f"{mix} has {d['valid_tokens']:,} valid tokens. Its replacement adds {d['replaced_tokens']:,} tokens ({d['replaced_fraction']:.3%} of M0).")
s+=['','Observation accumulates routed counts, gate sums, activation norm sums and weighted norm sums. For each complete pack replaced, subtract its original contribution and add the replacement contribution before dividing by routed counts. Assert equal valid-token and routing totals in each of 48 layers. Each pruning ratio uses the same saved score vector for its mix. Source revisions, row IDs, token spans and pack assignments are recorded in the [English manifest](stage2/english-manifest.json) and [chat manifest](stage2/chat-manifest.json).',
'## Ratio sweep',header]
winner=read(root/'selection.json')['best'] if (root/'selection.json').exists() else None
for m in dict.fromkeys(['M0',winner]):
    if m:
        for k in [96,64,48,32]:s.append(metricrow(m,k))
s+=['','The predeclared mix criterion minimizes the equal-weight mean of English and code log perplexities relative to the original. Mixes within 1% of the lowest geometric mean are tied; the mean of HumanEval+ and MBPP+ pass@1 breaks that tie. This is selection on these fixtures. LCB is held out of the mix decision. If M0 wins, one sweep serves as baseline and winner.',
'Perplexity uses the same 64 English rows and 64 Python rows as Stage 1. All generation is greedy. HumanEval+ and MBPP+ each use the full Stage 1 suite. The added benchmark is a single fixed sample of 256 LiveCodeBench Lite v1 problems (seed 42, sorted eligible task IDs before sampling). Eligibility requires that prompt plus 1,536 generation tokens fit the 8,192-token context. Inputs include the problem and provided starter code. The scorer runs public and private tests using upstream run_test, six seconds per test and a 100-second outer process limit. The metric is subset pass@1 under these settings. [Task IDs and dataset revision](stage2/lcb-manifest.json).',
'## Cutoff mismatches',
'The 310 substitutions yield two sets of 310 expert IDs. The [expert-level CSV](stage2/mismatch.csv) reports all 620 IDs without imposing a pairing. Rank 1 is most salient. Signed score gap uses the midpoint between scores at ranks 103 and 104. Rank distance is measured from 103.5.']
with (root/'mismatch.csv').open() as f:rows=list(csv.DictReader(f))
s+=['','| Kept only by | Experts | Median rank distance | Median absolute relative gap | Within 5 ranks | Within 10% of cutoff |','|---|---:|---:|---:|---:|---:|']
for name in ('M0','Cerebras'):
    a=[r for r in rows if r['kept_by']==name];rank=[float(r['rank_distance']) for r in a];gap=[abs(float(r['relative_gap'])) for r in a]
    s.append(f'| {name} | {len(a)} | {statistics.median(rank):g} | {statistics.median(gap):.2%} | {sum(v<=5 for v in rank)} | {sum(v<=.1 for v in gap)} |')
s+=['','Disagreements cluster around the boundary more strongly on the Cerebras-only side. Layer 6 expert 49 ranked 22nd locally, 92.3% above the cutoff, yet Cerebras omitted it. The first and last 12 layers contributed 91 and 64 substitutions. The kept side spans 103 possible ranks and the dropped side spans 25, so their raw rank distances have different ranges. These are genuine ranking differences; the released checkpoint alone cannot distinguish calibration composition, sampling variability or implementation differences.','## Recommendation']
if winner:
    s.append(f'The mix-selection rule chose {winner}.')
    full=[read(root/f'{winner}-{k}-metrics.json') for k in [103,96,64,48,32] if (root/f'{winner}-{k}-metrics.json').exists()]
    if len(full)==5:
        prev=full[0]
        for d in full[1:]:
            falls=[k for k in ['english','python'] if d[k]/prev[k]-1>=.15]
            falls += [k for k in ['lcb','humaneval','mbpp'] if prev[k][0]/prev[k][1]-d[k][0]/d[k][1]>=.05]
            if falls:
                s.append(f"Use at most {prev['pruned']:.2%} routed-expert pruning on these fixtures. The next tested ratio, {d['pruned']:.2%}, crosses the predeclared step-change threshold on {', '.join(falls)}.")
                break
            prev=d
        else:s.append('75% is the highest tested ratio, with no single adjacent step meeting the threshold. Cumulative losses still matter.')
else:s.append('Pending ablation and sweep results.')
s.append('The descriptive step-change rule flags an adjacent increase of at least 15% in either perplexity or a decline of at least 5 percentage points in any code pass rate. It assesses additional pruning beyond the 19.53% anchor. Inspect the original row for the cost already incurred at the anchor.')
s+=['## Timings','Per-step wall time is logged in seconds. Wrapper timings include any child steps; overlapping entries must not be added together. GPU memory for wrapper steps is device-wide.','','| Model/mix | Step | Seconds | Peak GiB |','|---|---|---:|---:|']
with Path('results/results.csv').open() as f:
    for row in csv.DictReader(f):
        if row['stage']=='2':
            cfg=json.loads(row['config'])
            s.append(f"| {row['model']} | {cfg['step']} | {float(row['wall_time_s']):.1f} | {int(row['peak_vram_bytes'])/2**30:.2f} |")
path=Path('results/stage2_report.md')
tmp=path.with_suffix('.tmp');tmp.write_text('\n\n'.join(s).replace('|\n\n|','|\n|')+'\n');tmp.replace(path)
