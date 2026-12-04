#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
if [ -f env.sh ]; then source env.sh; fi
: "${HF_HOME:?Set HF_HOME to the Stage 1 model cache}"
export EXPERIMENT_STAGE=2
python stage2/mixes.py
python stage2/lcb_fixture.py
# Serialize writes to the same observer checkpoint.
flock /tmp/moe-stage2-gpu.lock python stage2/run.py
python stage2/report.py
