# Stage 0 and Stage 1

The NVIDIA RTX PRO 6000 Blackwell Max-Q passed a 900.15-second BF16 matrix multiplication and memory-fill test. The test completed 2,666 iterations with zero detected errors and 82.76 GiB peak PyTorch allocation. The host denied the ECC enable request. Fresh runs default to a five-minute test.

Exact hashes of gate, up and down BF16 projection weights identify all 4,944 retained experts across 48 layers. The released checkpoint removes 25 of 128 experts per layer (19.53125%). The reference mapping lists original IDs in released-checkpoint order.

## Pilot comparison

| Checkpoint | Code PPL | English PPL | HumanEval+ pass@1 (vLLM) | MBPP+ pass@1 (vLLM) |
|---|---:|---:|---:|---:|
| Original | 3.3996 | 14.2958 | pending | pending |
| Cerebras | 3.6489 | 20.0204 | pending | pending |
| Local REAP | pending | pending | pending | pending |

A preliminary greedy Transformers run passed 146/164 and 277/378 tasks for the original and 147/164 and 281/378 for Cerebras on HumanEval+ and MBPP+, respectively. The pilot uses vLLM for its generation comparison. Perplexities use 16,008 scored Python tokens and 10,602 scored English tokens.

The 448-pack-per-component observation run was in progress at submission. Its selected experts, overlap and local-model evaluation remain pending.
