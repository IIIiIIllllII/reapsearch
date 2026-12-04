# reapsearch

Can a single GPU reproduce the expert choices in Cerebras’ pruned Qwen3-Coder checkpoint? This repository tests that question on **Qwen3-Coder-30B-A3B-Instruct**. It recovers the original identity of every expert in the released 25B checkpoint, runs an independent pruning pass, and compares both expert selection and model quality. [Original model](https://huggingface.co/Qwen/Qwen3-Coder-30B-A3B-Instruct) · [Cerebras checkpoint](https://huggingface.co/cerebras/Qwen3-Coder-REAP-25B-A3B) · [Upstream REAP implementation](https://github.com/CerebrasResearch/reap)

## Results so far

**Cerebras retained 103 of 128 routed experts in every one of the 48 layers.** We matched all 4,944 retained experts by hashing their BF16 gate, up, and down projection weights. That gives an exact pruning rate of **19.53125%** and a reference set against which to test our own selection. [Recovered expert IDs by layer](results/cerebras_kept_experts.json)

| Checkpoint | Python PPL ↓ | English PPL ↓ | HumanEval+ pass@1 | MBPP+ pass@1 |
|---|---:|---:|---:|---:|
| Original | 3.3996 | 14.2958 | 89.02% (146/164) | 74.07% (280/378) |
| Cerebras | 3.6489 | 20.0204 | 88.41% (145/164) | 74.60% (282/378) |
| Local REAP | 3.6436 | 19.9547 | 87.20% (143/164) | 74.34% (281/378) |

The independent pilot matched **4,634 of 4,944 retained positions** across 48 layers. Pooled Jaccard was **0.8820**, above the 0.85 target. Both pruned checkpoints produced higher English perplexity than the original on this fixture. [Results and limitations](results/stage1_report.md)

## English and code calibration

Stage 2 tests whether replacing part of the pilot calibration budget with general English and instruction data recovers English quality. It compares the selected calibration mix and the original mix at four additional expert pruning ratios, using the Stage 1 fixtures and 256 fixed LiveCodeBench tasks. [Stage 2 results](results/stage2_report.md) · [Stage 2 reproduction guide](stage2/README.md)

## How the pilot works

1. **Observe.** Run the full BF16 model over 448 packed sequences from each of six calibration components, up to 16,384 tokens per pack. For each routed expert, average its output norm weighted by its renormalized top-k router weight over the valid tokens sent to it.
2. **Prune and compare.** Keep the 103 highest-scoring routed experts in each layer and preserve shared experts. Measure Jaccard overlap as the number of expert IDs both selections kept divided by the number either kept. The overall score pools intersections and unions across layers.
3. **Evaluate.** Compare the original, Cerebras, and locally pruned checkpoints using fixed Python and English perplexity fixtures, greedy HumanEval+ and MBPP+, and 20 chat prompts plus five tool-call prompts. Transformers computes perplexity. vLLM generates responses.

## Run it

The recorded setup used Linux, Python 3.12, and **one 96 GB NVIDIA RTX PRO 6000 Blackwell Max-Q**. Plan storage for roughly 61 GB of original weights and 50 GB of released weights, plus the locally pruned checkpoint, datasets, and environments. The scripts stage the released weights in shared memory. Calibration requires Hugging Face access to the [Salesforce xLAM dataset](https://huggingface.co/datasets/Salesforce/xlam-function-calling-60k).

Follow the [reproduction guide](STAGE1.md) for the pinned upstream revision, environment layout, commands, and storage details. The pilot schedules 2,688 packs. Early full-model observation on the recorded GPU took about 7.6 seconds per pack, or **roughly 5 hours 40 minutes for observation alone** at that rate. Downloads, data preparation, and evaluation take additional time.

| Where to look | What you’ll find |
|---|---|
| [compress/](compress/) | Expert matching, router and activation observation, and checkpoint rewriting |
| [scripts/adaptive.py](scripts/adaptive.py) | Fixed 448-pack pilot schedule and overlap calculation |
| [scripts/evaluate_three.py](scripts/evaluate_three.py) | Shared evaluation workflow for all three checkpoints |
| [eval/](eval/) | Fixed fixtures, perplexity, generation, and EvalPlus scoring |
| [results/](results/) | Public measurements, checkpoint revisions, fixture row IDs, and the reference expert mapping |
