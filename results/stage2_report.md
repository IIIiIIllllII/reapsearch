# Stage 2 · Qwen3-Coder-30B-A3B-Instruct

One NVIDIA RTX PRO 6000 Blackwell Max-Q (96 GB) ran the full BF16 observer. Transformers computes perplexity and vLLM runs generation. The original model revision, upstream REAP revision and fixed Stage 1 fixtures are documented in the [reproduction report](stage1_report.md).

## Calibration mix ablation

| Mix | Pruned | English PPL ↓ | Python PPL ↓ | HumanEval+ | MBPP+ | LCB subset |
|---|---:|---:|---:|---:|---:|---:|
| base | 0.00% | 14.2958 | 3.3996 | 89.02% (146/164) | 74.07% (280/378) | 64.45% (165/256) |
| M0 | 19.53% | 19.9547 | 3.6436 | 87.20% (143/164) | 74.34% (281/378) | 61.72% (158/256) |
| M1 | 19.53% | 16.0867 | 3.7044 | 85.98% (141/164) | 75.13% (284/378) | 54.30% (139/256) |
| M2 | 19.53% | 16.2590 | 3.7188 | 85.98% (141/164) | 73.81% (279/378) | 53.91% (138/256) |



M0 reuses Stage 1 pilot statistics and its existing perplexity, HumanEval+, MBPP+ and chat outputs. M1 replaces 112 of 448 packs in each component with FineWeb-Edu text. M2 retains this English content and replaces another 269 M0 packs with UltraChat SFT conversations rendered using the Qwen template. Selection is seeded at 42 and stratified by original component. Each replacement keeps its original valid-token mask. The complete context of every retained pack is unchanged. All models retain eight active experts per token.

All mixes contain 44,011,583 non-padding tokens. English supplies 11,002,823 and chat supplies 4,404,467 tokens in their respective replacements.

M1 has 44,011,583 valid tokens. Its replacement adds 11,002,823 tokens (25.000% of M0).

M2 has 44,011,583 valid tokens. Its replacement adds 4,404,467 tokens (10.008% of M0).

At the fixed ratio, M1 changes 332 of 4,944 kept positions versus M0, across 48 of 48 layers.

At the fixed ratio, M2 changes 360 of 4,944 kept positions versus M0, across 48 of 48 layers.



Observation accumulates routed counts, gate sums, activation norm sums and weighted norm sums. For each complete pack replaced, subtract its original contribution and add the replacement contribution before dividing by routed counts. Assert equal valid-token and routing totals in each of 48 layers. Each pruning ratio uses the same saved score vector for its mix. Source revisions, row IDs, token spans and pack assignments are recorded in the [English manifest](stage2/english-manifest.json) and [chat manifest](stage2/chat-manifest.json).

## Ratio sweep

| Mix | Pruned | English PPL ↓ | Python PPL ↓ | HumanEval+ | MBPP+ | LCB subset |
|---|---:|---:|---:|---:|---:|---:|
| M0 | 25.00% | 22.3956 | 3.7207 | 87.80% (144/164) | 74.87% (283/378) | 58.59% (150/256) |
| M0 | 50.00% | 53.1936 | 4.4413 | 85.98% (141/164) | 72.49% (274/378) | 49.61% (127/256) |
| M0 | 62.50% | 96.1903 | 5.2454 | 74.39% (122/164) | 65.61% (248/378) | 32.03% (82/256) |
| M0 | 75.00% | 604.9661 | 35.4545 | 62.80% (103/164) | 55.29% (209/378) | 11.72% (30/256) |
| M1 | 25.00% | 17.2706 | 3.8788 | 86.59% (142/164) | 75.13% (284/378) | 52.34% (134/256) |
| M1 | 50.00% | 30.4725 | 4.6699 | 83.54% (137/164) | 68.52% (259/378) | 48.05% (123/256) |
| M1 | 62.50% | 51.1780 | 5.4251 | 77.44% (127/164) | 64.81% (245/378) | 32.42% (83/256) |
| M1 | 75.00% | 428.5285 | 29.1548 | 59.76% (98/164) | 50.79% (192/378) | 13.67% (35/256) |



The predeclared mix criterion minimizes the equal-weight mean of English and code log perplexities relative to the original. Mixes within 1% of the lowest geometric mean are tied; the mean of HumanEval+ and MBPP+ pass@1 breaks that tie. This is selection on these fixtures. LCB is held out of the mix decision. If M0 wins, one sweep serves as baseline and winner.

Perplexity uses the same 64 English rows and 64 Python rows as Stage 1. All generation is greedy. HumanEval+ and MBPP+ each use the full Stage 1 suite. The added benchmark is a single fixed sample of 256 LiveCodeBench Lite v1 problems (seed 42, sorted eligible task IDs before sampling). Eligibility requires that prompt plus 1,536 generation tokens fit the 8,192-token context. The fixed set has 92 easy, 108 medium and 56 hard tasks. Contest dates precede the model release, so training-data exclusion is unverified. Inputs include the problem and provided starter code. The scorer runs public and private tests using upstream run_test, six seconds per test, a 3 GiB worker address-space limit and a 100-second outer process limit. Worker resource failures count as failed tasks. A replay of M1 at 19.53% on atcoder-abc304_d confirmed a worker MemoryError while serializing its verdict. The metric is subset pass@1 under these settings. [Task IDs and dataset revision](stage2/lcb-manifest.json).

## Cutoff mismatches

The 310 substitutions yield two sets of 310 expert IDs. The [expert-level CSV](stage2/mismatch.csv) reports all 620 IDs without imposing a pairing. Rank 1 is most salient. Signed score gap uses the midpoint between scores at ranks 103 and 104. Rank distance is measured from 103.5.



| Kept only by | Experts | Median rank distance | Median absolute relative gap | Within 5 ranks | Within 10% of cutoff |
|---|---:|---:|---:|---:|---:|
| M0 | 310 | 13.5 | 13.29% | 77 | 118 |
| Cerebras | 310 | 5.5 | 6.65% | 144 | 227 |



Disagreements cluster around the boundary more strongly on the Cerebras-only side. Layer 6 expert 49 ranked 22nd locally, 92.3% above the cutoff, yet Cerebras omitted it. Cerebras omitted 46 experts in the top half of the local ranking across 22 layers, including four top-quartile experts in four distinct layers. The four successive 12-layer groups contributed 91, 81, 74 and 64 substitutions. The kept side spans 103 possible ranks and the dropped side spans 25, so their raw rank distances have different ranges. These are genuine ranking differences; the released checkpoint alone cannot distinguish calibration composition, sampling variability or implementation differences.

## Recommendation

The mix-selection rule chose M1.

At 19.53% pruning, M1 changes English PPL by -19.38% and Python PPL by +1.67% versus M0. Relative to the unpruned model the differences are +12.53% and +8.96%, respectively.

M1 closes 68.4% of M0's absolute English PPL gap to the original. At the same pruning ratio, moving from M0 to M1 gains 11 LiveCodeBench passes and loses 30 on the same 256 problems (-7.42 percentage points).

The first tested pruning ratio (19.53%) already crosses the quality threshold relative to the original on lcb. For a deployment constrained by that threshold, 0% is the highest tested ratio before the first sharp decline. The interval between 0% and 19.53% remains unmeasured.

Among the pruned models, the first additional sharp decline occurs from 25.00% to 50.00% on english, python, mbpp. The lower of those two ratios is the operating point if the initial pruning loss is acceptable.

The descriptive step-change rule flags an adjacent increase of at least 15% in either perplexity or a decline of at least 5 percentage points in any code pass rate. It assesses additional pruning beyond the 19.53% anchor. Inspect the original row for the cost already incurred at the anchor.

## Timings

Elapsed from the first logged job through the last evaluation: 5.95 hours. The four observation passes took 3.67 hours in total. Evaluating the models and materializing checkpoints took 2.28 hours from the first baseline generation job. CPU fixture preparation overlapped with observation.

Per-step wall time is logged in seconds. Wrapper timings include any child steps; overlapping entries must not be added together. GPU memory for wrapper steps is device-wide.



| Model/mix | Step | Seconds | Peak GiB |
|---|---|---:|---:|
| all | lcb-fixture | 116.3 | 59.84 |
| M0 | mismatch | 0.1 | 59.84 |
| all | pack-mixes | 153.2 | 59.84 |
| M1 | removed-english | 4759.0 | 59.84 |
| M1 | plus-english | 4647.3 | 59.84 |
| M2 | minus-chat | 1895.4 | 59.84 |
| M2 | plus-chat | 1901.6 | 59.84 |
| stage2/base-128-vllm | load | 112.0 | 85.06 |
| stage2/base-128-vllm | lcb | 166.9 | 85.06 |
| stage2/base-128 | generation | 285.9 | 85.06 |
| stage2/base-128 | lcb-score | 64.6 | 0.00 |
| stage2/base-128 | completed-config | 0.0 | 0.00 |
| stage2/M0-103 | prune | 69.0 | 0.00 |
| stage2/M0-103-vllm | load | 110.2 | 79.46 |
| stage2/M0-103-vllm | lcb | 156.0 | 85.08 |
| stage2/M0-103 | generation | 275.5 | 85.08 |
| stage2/M0-103 | lcb-score | 49.4 | 0.00 |
| stage2/M0-103 | completed-config | 0.0 | 0.00 |
| stage2/M1-103 | prune | 93.6 | 0.00 |
| stage2/M1-103 | python | 89.7 | 47.49 |
| stage2/M1-103 | english | 72.2 | 46.73 |
| stage2/M1-103 | ppl | 186.0 | 49.56 |
| stage2/M1-103-vllm | load | 51.3 | 85.07 |
| stage2/M1-103-vllm | samples | 5.9 | 85.07 |
| stage2/M1-103-vllm | humaneval | 72.2 | 85.07 |
| stage2/M1-103-vllm | mbpp | 93.1 | 85.07 |
| stage2/M1-103-vllm | lcb | 166.1 | 85.08 |
| stage2/M1-103 | generation | 395.1 | 85.08 |
| stage2/M1-103-vllm | evalplus-score | 108.9 | 0.00 |
| stage2/M1-103 | lcb-score | 46.1 | 0.00 |
| stage2/M1-103 | completed-config | 0.0 | 0.00 |
| stage2/M2-103 | prune | 56.1 | 0.00 |
| stage2/M2-103 | python | 87.2 | 47.49 |
| stage2/M2-103 | english | 70.2 | 46.73 |
| stage2/M2-103 | ppl | 179.9 | 49.56 |
| stage2/M2-103-vllm | load | 51.4 | 85.07 |
| stage2/M2-103-vllm | samples | 5.8 | 85.07 |
| stage2/M2-103-vllm | humaneval | 65.4 | 85.07 |
| stage2/M2-103-vllm | mbpp | 93.8 | 85.07 |
| stage2/M2-103-vllm | lcb | 167.7 | 85.08 |
| stage2/M2-103 | generation | 390.7 | 85.08 |
| stage2/M2-103-vllm | evalplus-score | 110.4 | 0.00 |
| stage2/M2-103 | lcb-score | 46.7 | 0.00 |
| stage2/M2-103 | completed-config | 0.0 | 0.00 |
| stage2/M0-96 | prune | 52.2 | 0.00 |
| stage2/M0-96 | python | 90.6 | 44.53 |
| stage2/M0-96 | english | 73.1 | 43.77 |
| stage2/M0-96 | ppl | 185.2 | 46.60 |
| stage2/M0-96-vllm | load | 98.5 | 85.06 |
| stage2/M0-96-vllm | samples | 5.6 | 85.06 |
| stage2/M0-96-vllm | humaneval | 66.1 | 85.06 |
| stage2/M0-96-vllm | mbpp | 107.5 | 85.06 |
| stage2/M0-96-vllm | lcb | 156.1 | 85.06 |
| stage2/M0-96 | generation | 440.4 | 85.06 |
| stage2/M0-96-vllm | evalplus-score | 107.5 | 0.00 |
| stage2/M0-96 | lcb-score | 50.2 | 0.00 |
| stage2/M0-96 | completed-config | 0.0 | 0.00 |
| stage2/M0-64 | prune | 35.4 | 0.00 |
| stage2/M0-64 | python | 65.3 | 31.03 |
| stage2/M0-64 | english | 59.6 | 30.27 |
| stage2/M0-64 | ppl | 141.7 | 33.09 |
| stage2/M0-64-vllm | load | 93.6 | 85.04 |
| stage2/M0-64-vllm | samples | 5.2 | 85.05 |
| stage2/M0-64-vllm | humaneval | 50.3 | 85.05 |
| stage2/M0-64-vllm | mbpp | 69.5 | 85.05 |
| stage2/M0-64-vllm | lcb | 139.4 | 85.05 |
| stage2/M0-64 | generation | 364.5 | 85.05 |
| stage2/M0-64-vllm | evalplus-score | 105.6 | 0.00 |
| stage2/M0-64 | lcb-score | 56.3 | 0.00 |
| stage2/M0-64 | completed-config | 0.0 | 0.00 |
| stage2/M0-48 | prune | 27.5 | 0.00 |
| stage2/M0-48 | python | 52.7 | 24.27 |
| stage2/M0-48 | english | 48.1 | 23.51 |
| stage2/M0-48 | ppl | 115.2 | 26.32 |
| stage2/M0-48-vllm | load | 93.3 | 85.05 |
| stage2/M0-48-vllm | samples | 3.1 | 85.05 |
| stage2/M0-48-vllm | humaneval | 70.5 | 85.05 |
| stage2/M0-48-vllm | mbpp | 99.5 | 85.05 |
| stage2/M0-48-vllm | lcb | 133.9 | 85.05 |
| stage2/M0-48 | generation | 406.9 | 85.05 |
| stage2/M0-48-vllm | evalplus-score | 108.3 | 0.00 |
| stage2/M0-48 | lcb-score | 54.5 | 0.00 |
| stage2/M0-48 | completed-config | 0.0 | 0.00 |
| stage2/M0-32 | prune | 19.9 | 0.00 |
| stage2/M0-32 | python | 38.0 | 17.52 |
| stage2/M0-32 | english | 35.4 | 16.76 |
| stage2/M0-32 | ppl | 85.6 | 19.59 |
| stage2/M0-32-vllm | load | 91.7 | 85.03 |
| stage2/M0-32-vllm | samples | 3.9 | 85.03 |
| stage2/M0-32-vllm | humaneval | 75.3 | 85.03 |
| stage2/M0-32-vllm | mbpp | 145.7 | 85.03 |
| stage2/M0-32-vllm | lcb | 150.3 | 85.03 |
| stage2/M0-32 | generation | 473.6 | 85.03 |
| stage2/M0-32-vllm | evalplus-score | 126.8 | 0.00 |
| stage2/M0-32 | lcb-score | 23.2 | 0.00 |
| stage2/M0-32 | completed-config | 0.0 | 0.00 |
| stage2/M1-96 | prune | 50.6 | 0.00 |
| stage2/M1-96 | python | 86.2 | 44.53 |
| stage2/M1-96 | english | 69.7 | 43.77 |
| stage2/M1-96 | ppl | 177.3 | 46.60 |
| stage2/M1-96-vllm | load | 51.1 | 85.06 |
| stage2/M1-96-vllm | samples | 5.5 | 85.06 |
| stage2/M1-96-vllm | humaneval | 68.6 | 85.06 |
| stage2/M1-96-vllm | mbpp | 86.7 | 85.06 |
| stage2/M1-96-vllm | lcb | 160.9 | 85.06 |
| stage2/M1-96 | generation | 379.5 | 85.06 |
| stage2/M1-96-vllm | evalplus-score | 106.5 | 0.00 |
| stage2/M1-96 | lcb-score | 44.9 | 0.00 |
| stage2/M1-96 | completed-config | 0.0 | 0.00 |
| stage2/M1-64 | prune | 35.6 | 0.00 |
| stage2/M1-64 | python | 61.1 | 31.03 |
| stage2/M1-64 | english | 52.0 | 30.27 |
| stage2/M1-64 | ppl | 130.0 | 33.09 |
| stage2/M1-64-vllm | load | 47.4 | 85.04 |
| stage2/M1-64-vllm | samples | 4.6 | 85.05 |
| stage2/M1-64-vllm | humaneval | 47.9 | 85.05 |
| stage2/M1-64-vllm | mbpp | 87.4 | 85.05 |
| stage2/M1-64-vllm | lcb | 141.4 | 85.05 |
| stage2/M1-64 | generation | 335.4 | 85.05 |
| stage2/M1-64-vllm | evalplus-score | 107.5 | 0.00 |
| stage2/M1-64 | lcb-score | 43.5 | 0.00 |
| stage2/M1-64 | completed-config | 0.0 | 0.00 |
| stage2/M1-48 | prune | 27.5 | 0.00 |
| stage2/M1-48 | python | 52.9 | 24.27 |
| stage2/M1-48 | english | 46.3 | 23.51 |
| stage2/M1-48 | ppl | 113.8 | 26.32 |
| stage2/M1-48-vllm | load | 46.4 | 85.05 |
| stage2/M1-48-vllm | samples | 2.7 | 85.05 |
| stage2/M1-48-vllm | humaneval | 71.0 | 85.05 |
| stage2/M1-48-vllm | mbpp | 139.4 | 85.05 |
| stage2/M1-48-vllm | lcb | 135.2 | 85.05 |
| stage2/M1-48 | generation | 401.4 | 85.05 |
| stage2/M1-48-vllm | evalplus-score | 114.3 | 0.00 |
| stage2/M1-48 | lcb-score | 40.7 | 0.00 |
| stage2/M1-48 | completed-config | 0.0 | 0.00 |
| stage2/M1-32 | prune | 19.8 | 0.00 |
| stage2/M1-32 | python | 38.5 | 17.52 |
| stage2/M1-32 | english | 35.9 | 16.76 |
| stage2/M1-32 | ppl | 86.7 | 19.59 |
| stage2/M1-32-vllm | load | 45.0 | 85.03 |
| stage2/M1-32-vllm | samples | 3.6 | 85.03 |
| stage2/M1-32-vllm | humaneval | 71.7 | 85.03 |
| stage2/M1-32-vllm | mbpp | 132.8 | 85.03 |
| stage2/M1-32-vllm | lcb | 130.1 | 85.03 |
| stage2/M1-32 | generation | 389.9 | 85.03 |
| stage2/M1-32-vllm | evalplus-score | 159.4 | 0.00 |
| stage2/M1-32 | lcb-score | 25.1 | 0.00 |
| stage2/M1-32 | completed-config | 0.0 | 0.00 |
