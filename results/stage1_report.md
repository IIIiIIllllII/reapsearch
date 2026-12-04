# Stage 0 and Stage 1

The NVIDIA RTX PRO 6000 Blackwell Max-Q passed a 900.15-second BF16 matrix multiplication and memory-fill test. The test completed 2,666 iterations with zero detected errors and 82.76 GiB peak PyTorch allocation. The host denied the ECC enable request. Fresh runs default to a five-minute test.

Exact hashes of gate, up and down BF16 projection weights identify all 4,944 retained experts across 48 layers. The released checkpoint removes 25 of 128 experts per layer (19.53125%). The reference mapping lists original IDs in released-checkpoint order.

## Pilot comparison

| Checkpoint | Python PPL ↓ | English PPL ↓ | HumanEval+ pass@1 | MBPP+ pass@1 |
|---|---:|---:|---:|---:|
| Original | 3.3996 | 14.2958 | 89.02% (146/164) | 74.07% (280/378) |
| Cerebras | 3.6489 | 20.0204 | 88.41% (145/164) | 74.60% (282/378) |
| Local REAP | 3.6436 | 19.9547 | 87.20% (143/164) | 74.34% (281/378) |

All three models used the same fixed fixtures. Transformers scored 16,008 Python and 10,602 English next-token predictions. vLLM generated one greedy completion per coding task. The local checkpoint passed two fewer HumanEval+ tasks and one fewer MBPP+ task than the released checkpoint.

The observer processed 448 packed sequences from each of six calibration components, 2,688 in total, with a 16,384-token limit and seed 42. It reused the initial saved prefix. At 103 retained experts per layer, the intersection was 4,634 and the union was 5,254 across all 48 layers. Pooled Jaccard was 0.881995. Mean per-layer Jaccard was 0.882702, with a range of 0.775862–0.943396. This clears the 0.85 pilot target. The full calibration recipe was not run.

## Runtime and recovery

The budgeted run began December 3 at 16:24 UTC and exited at 21:55 UTC, about 5 h 31 min. Observation and comparison finished at 21:29. Writing the local BF16 checkpoint took 54 seconds. The remaining time covered model loading and evaluation. At the recorded rental rate of $1.13/hour, this interval corresponds to about $6.24 before transfer fees and charges outside the pilot.

All model outputs had been saved when the local MBPP+ scorer ran out of temporary disk space. The stop request was accepted. After the instance was running again, a CPU-only scoring retry used shared memory for its temporary files and scored all 378 saved answers. Twenty-five BF16 shards had been staged in volatile shared memory and need rebuilding after restart. The retained expert IDs and statistics survived.

[Per-layer overlap and cutoff differences](pilot-448/overlap.json) · [Scores, routing statistics and kept flags for all 6,144 experts](pilot-448/experts.csv) · [25 paired chat and tool prompts](pilot-448/samples.json) · [Logged timings](pilot-448/timings.csv)
