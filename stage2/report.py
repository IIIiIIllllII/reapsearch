import csv,json,math,statistics
from collections import defaultdict
from pathlib import Path
from datetime import datetime, timedelta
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
s=['# Stage 2 · Qwen3-Coder-30B-A3B-Instruct','One NVIDIA RTX PRO 6000 Blackwell Max-Q (96 GB) ran the full BF16 observer. Transformers computes perplexity and vLLM runs generation. The original model revision, upstream REAP revision and fixed Stage 1 fixtures are documented in the [reproduction report](stage1_report.md).','## Calibration mix ablation',header,metricrow('base',128)]
s.extend(metricrow(m,103) for m in ['M0','M1','M2'])
s+=['','M0 reuses Stage 1 pilot statistics and its existing perplexity, HumanEval+, MBPP+ and chat outputs. M1 replaces 112 of 448 packs in each component with FineWeb-Edu text. M2 retains this English content and replaces another 269 M0 packs with UltraChat SFT conversations rendered using the Qwen template. Selection is seeded at 42 and stratified by original component. Each replacement keeps its original valid-token mask. The complete context of every retained pack is unchanged. All models retain eight active experts per token.']
if (root/'token-budget.json').exists():
    budget=read(root/'token-budget.json')
    s.append(f"All mixes contain {budget['valid_tokens']:,} non-padding tokens. English supplies {budget['english']['valid_tokens']:,} and chat supplies {budget['chat']['valid_tokens']:,} tokens in their respective replacements.")
for mix in ['M1','M2']:
    path=root/f'{mix}-budget.json'
    if path.exists():
        d=read(path);s.append(f"{mix} has {d['valid_tokens']:,} valid tokens. Its replacement adds {d['replaced_tokens']:,} tokens ({d['replaced_fraction']:.3%} of M0).")
baseline_kept=root/'M0-103-kept.json'
if baseline_kept.exists():
    base_ids=read(baseline_kept)
    for mix in ('M1','M2'):
        path=root/f'{mix}-103-kept.json'
        if path.exists():
            ids=read(path)
            swaps=[len(set(base_ids[i])-set(ids[i])) for i in base_ids]
            s.append(f"At the fixed ratio, {mix} changes {sum(swaps):,} of 4,944 kept positions versus M0, across {sum(x>0 for x in swaps)} of 48 layers.")
s+=['','Observation accumulates routed counts, gate sums, activation norm sums and weighted norm sums. For each complete pack replaced, subtract its original contribution and add the replacement contribution before dividing by routed counts. Assert equal valid-token and routing totals in each of 48 layers. Each pruning ratio uses the same saved score vector for its mix. Source revisions, row IDs, token spans and pack assignments are recorded in the [English manifest](stage2/english-manifest.json) and [chat manifest](stage2/chat-manifest.json).',
'## Ratio sweep',header]
winner=read(root/'selection.json')['best'] if (root/'selection.json').exists() else None
for m in dict.fromkeys(['M0',winner]):
    if m:
        for k in [96,64,48,32]:s.append(metricrow(m,k))
s+=['','The predeclared mix criterion minimizes the equal-weight mean of English and code log perplexities relative to the original. Mixes within 1% of the lowest geometric mean are tied; the mean of HumanEval+ and MBPP+ pass@1 breaks that tie. This is selection on these fixtures. LCB is held out of the mix decision. If M0 wins, one sweep serves as baseline and winner.',
'Perplexity uses the same 64 English rows and 64 Python rows as Stage 1. All generation is greedy. HumanEval+ and MBPP+ each use the full Stage 1 suite. The added benchmark is a single fixed sample of 256 LiveCodeBench Lite v1 problems (seed 42, sorted eligible task IDs before sampling). Eligibility requires that prompt plus 1,536 generation tokens fit the 8,192-token context. The fixed set has 92 easy, 108 medium and 56 hard tasks. Contest dates precede the model release, so training-data exclusion is unverified. Inputs include the problem and provided starter code. The scorer runs public and private tests using upstream run_test, six seconds per test, a 3 GiB worker address-space limit and a 100-second outer process limit. Worker resource failures count as failed tasks. A replay of M1 at 19.53% on atcoder-abc304_d confirmed a worker MemoryError while serializing its verdict. The metric is subset pass@1 under these settings. [Task IDs and dataset revision](stage2/lcb-manifest.json).',
'## Cutoff mismatches',
'The 310 substitutions yield two sets of 310 expert IDs. The [expert-level CSV](stage2/mismatch.csv) reports all 620 IDs without imposing a pairing. Rank 1 is most salient. Signed score gap uses the midpoint between scores at ranks 103 and 104. Rank distance is measured from 103.5.']
with (root/'mismatch.csv').open() as f:rows=list(csv.DictReader(f))
s+=['','| Kept only by | Experts | Median rank distance | Median absolute relative gap | Within 5 ranks | Within 10% of cutoff |','|---|---:|---:|---:|---:|---:|']
for name in ('M0','Cerebras'):
    a=[r for r in rows if r['kept_by']==name];rank=[float(r['rank_distance']) for r in a];gap=[abs(float(r['relative_gap'])) for r in a]
    s.append(f'| {name} | {len(a)} | {statistics.median(rank):g} | {statistics.median(gap):.2%} | {sum(v<=5 for v in rank)} | {sum(v<=.1 for v in gap)} |')
s+=['','Disagreements cluster around the boundary more strongly on the Cerebras-only side. Layer 6 expert 49 ranked 22nd locally, 92.3% above the cutoff, yet Cerebras omitted it. Cerebras omitted 46 experts in the top half of the local ranking across 22 layers, including four top-quartile experts in four distinct layers. The four successive 12-layer groups contributed 91, 81, 74 and 64 substitutions. The kept side spans 103 possible ranks and the dropped side spans 25, so their raw rank distances have different ranges. These are genuine ranking differences; the released checkpoint alone cannot distinguish calibration composition, sampling variability or implementation differences.','## Recommendation']
if winner:
    s.append(f'The mix-selection rule chose {winner}.')
    full=[read(root/f'{winner}-{k}-metrics.json') for k in [103,96,64,48,32] if (root/f'{winner}-{k}-metrics.json').exists()]
    if len(full)==5:
        anchor=full[0]
        baseline=read(root/'M0-103-metrics.json')
        s.append(f"At 19.53% pruning, {winner} changes English PPL by {anchor['english']/baseline['english']-1:+.2%} and Python PPL by {anchor['python']/baseline['python']-1:+.2%} versus M0. Relative to the unpruned model the differences are {anchor['english']/original['english']-1:+.2%} and {anchor['python']/original['python']-1:+.2%}, respectively.")
        if winner!='M0':
            lcb0=read(root/'M0-103-vllm/lcb_eval_results.json')
            lcb1=read(root/f'{winner}-103-vllm/lcb_eval_results.json')
            assert lcb0.keys()==lcb1.keys()
            gains=sum(lcb1[k]['passed'] and not lcb0[k]['passed'] for k in lcb0)
            losses=sum(lcb0[k]['passed'] and not lcb1[k]['passed'] for k in lcb0)
            closed=(baseline['english']-anchor['english'])/(baseline['english']-original['english'])
            s.append(f"{winner} closes {closed:.1%} of M0's absolute English PPL gap to the original. At the same pruning ratio, moving from M0 to {winner} gains {gains} LiveCodeBench passes and loses {losses} on the same 256 problems ({(gains-losses)*100/len(lcb0):+.2f} percentage points).")
        def declines(a,b):
            flags=[k for k in ('english','python') if b[k]/a[k]-1>=.15]
            flags.extend(k for k in ('humaneval','mbpp','lcb') if a[k][0]/a[k][1]-b[k][0]/b[k][1]>=.05)
            return flags
        first=declines(original,anchor)
        if first:
            s.append(f"The first tested pruning ratio (19.53%) already crosses the quality threshold relative to the original on {', '.join(first)}. For a deployment constrained by that threshold, 0% is the highest tested ratio before the first sharp decline. The interval between 0% and 19.53% remains unmeasured.")
        prev=anchor
        for d in full[1:]:
            falls=declines(prev,d)
            if falls:
                s.append(f"Among the pruned models, the first additional sharp decline occurs from {prev['pruned']:.2%} to {d['pruned']:.2%} on {', '.join(falls)}. The lower of those two ratios is the operating point if the initial pruning loss is acceptable.")
                break
            prev=d
        else:s.append('Among pruned models, 75% is the highest tested ratio and no single adjacent step crosses the threshold. See the original row for cumulative losses.')
else:s.append('Pending ablation and sweep results.')
s.append('The descriptive step-change rule flags an adjacent increase of at least 15% in either perplexity or a decline of at least 5 percentage points in any code pass rate. It assesses additional pruning beyond the 19.53% anchor. Inspect the original row for the cost already incurred at the anchor.')
s+=['## Timings','Per-step wall time is logged in seconds. Wrapper timings include any child steps; overlapping entries must not be added together. GPU memory for wrapper steps is device-wide.','','| Model/mix | Step | Seconds | Peak GiB |','|---|---|---:|---:|']
with Path('results/results.csv').open() as f:
    for row in csv.DictReader(f):
        if row['stage']=='2':
            cfg=json.loads(row['config'])
            s.append(f"| {row['model']} | {cfg['step']} | {float(row['wall_time_s']):.1f} | {int(row['peak_vram_bytes'])/2**30:.2f} |")
if winner and (root/f'{winner}-32-metrics.json').exists():
    with Path('results/results.csv').open() as f:
        events=[(datetime.fromisoformat(r['timestamp']),float(r['wall_time_s']),json.loads(r['config'])['step']) for r in csv.DictReader(f) if r['stage']=='2']
    start=min(end-timedelta(seconds=secs) for end,secs,_ in events)
    end=max(t for t,_,_ in events)
    observation=sum(secs for _,secs,step in events if step in ('removed-english','plus-english','minus-chat','plus-chat'))
    first_eval=min(t-timedelta(seconds=secs) for t,secs,step in events if step=='generation')
    s.insert(s.index('## Timings')+1,f"Elapsed from the first logged job through the last evaluation: {(end-start).total_seconds()/3600:.2f} hours. The four observation passes took {observation/3600:.2f} hours in total. Evaluating the models and materializing checkpoints took {(end-first_eval).total_seconds()/3600:.2f} hours from the first baseline generation job. CPU fixture preparation overlapped with observation.")
path=Path('results/stage2_report.md')
tmp=path.with_suffix('.tmp');tmp.write_text('\n\n'.join(s).replace('|\n\n|','|\n|')+'\n');tmp.replace(path)
