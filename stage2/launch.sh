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
# Generated compiler caches are disposable after the final report.
python - <<'PY'
import os,shutil
from pathlib import Path
cache=Path('results/stage2/.runtime-cache')
if cache.exists():shutil.rmtree(cache)
offloaded=Path('/dev/shm/reap-stage2/offloaded-cache/datasets--open-r1--Mixture-of-Thoughts')
target=Path(os.environ['HF_HOME'])/'hub'/offloaded.name
if offloaded.exists() and not target.exists():
    size=sum(f.stat().st_size for f in offloaded.rglob('*') if f.is_file() and not f.is_symlink())
    if shutil.disk_usage(target.parent).free>=size:shutil.move(str(offloaded),str(target))
PY
