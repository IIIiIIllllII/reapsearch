"""Place the minimum number of output shards in shared memory when disk is tight."""
import json
import os
import re
import shutil
import struct
from collections import Counter
from pathlib import Path

src=Path(os.environ['HF_HOME'])/'original'
dst=Path('results/ours-checkpoint')
dst.mkdir(parents=True,exist_ok=True)
extra=Path('/dev/shm/moe-compress/pruned-layers')
extra.mkdir(parents=True,exist_ok=True)
num_experts=json.loads((src/'config.json').read_text())['num_experts']
reference=json.loads(Path('results/cerebras_kept_experts.json').read_text())
sizes=Counter()
for part in src.glob('*.safetensors'):
    with part.open('rb') as stream:
        length,=struct.unpack('<Q',stream.read(8))
        header=json.loads(stream.read(length))
    for key,entry in header.items():
        if key=='__metadata__':continue
        match=re.match(r'model\.layers\.(\d+)\.',key)
        layer=int(match[1]) if match else -1
        n=entry['data_offsets'][1]-entry['data_offsets'][0]
        if '.mlp.experts.' in key or '.mlp.gate.' in key:
            # All routed experts have equal width, so placement is independent of retained IDs.
            n=(n*len(reference[str(layer)])+num_experts-1)//num_experts
        sizes[layer]+=n
free=shutil.disk_usage(dst).free-256*2**20
available=shutil.disk_usage(extra).free-256*2**20
for layer,n in sizes.items():
    path=dst/f'group-{layer}.safetensors'
    if path.exists():continue
    n+=2**20
    if not path.is_symlink() and n<=free:
        free-=n
    elif n<=available:
        if not path.is_symlink():path.symlink_to(extra/path.name)
        available-=n
    else:
        raise RuntimeError(f'Insufficient BF16 shard storage at layer {layer}')
