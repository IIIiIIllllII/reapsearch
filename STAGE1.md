# Reproducing the Qwen3 REAP pilot

The pilot observes 448 packed sequences from each of six calibration components, up to 16,384 tokens per pack. It keeps 103 routed experts per layer. The observer collects router weights and routed activation norms during a full-model BF16 forward. It renormalizes selected top-k weights and excludes shared experts. Selection runs once for the pilot.

Use Linux with a Blackwell-compatible GPU. The recorded environment used Python 3.12 in /venv/main and a separate .venv-inference for vLLM. requirements.txt and requirements-inference.txt are the two environment snapshots. The scoring launcher uses Linux Landlock, seccomp and privilege dropping, and expects the main interpreter under /venv/main. Set HF_HOME to a writable disk with room for model and dataset downloads. Authenticate to Hugging Face with an account approved for Salesforce/xlam-function-calling-60k.

From the repository root, prepare the pinned upstream processors:

```bash
git clone https://github.com/CerebrasResearch/reap vendor/reap
git -C vendor/reap checkout 1970473c51ca3caeb98c10392f15b3a08a672974
git -C vendor/reap apply ../../patches/reap-data-import.patch
```

With the main environment active and HF_HOME set, the normal execution order is:

```bash
python scripts/burn.py
python scripts/download.py results/Qwen3-Coder-30B-A3B-Instruct.json "$HF_HOME/original"
python eval/fixtures.py
python scripts/calibration_data.py
python scripts/adaptive.py
python scripts/evaluate_three.py
```

The data preparer packs upstream records using seed 42 and saves row IDs and RNG state. The pilot then takes the first 448 packs from each component. adaptive.py downloads the released checkpoint in the background to /dev/shm/moe-compress/cerebras and checkpoints observer state per layer. evaluate_three.py reuses fixed inputs, measures token-weighted perplexity with Transformers and generates the two EvalPlus suites and 25 samples using vLLM. Under space pressure it can evict re-downloadable reference shards from shared memory after their evaluation and store some output shards there. Copy any required shared-memory shards to persistent storage before shutdown.

The recorded measurements and exact expert mapping are in [the report](results/stage1_report.md) and [the reference mapping](results/cerebras_kept_experts.json).
