"""Recover the released checkpoint's expert IDs using exact bytes of all three matrices."""
import hashlib
import json
import struct
import sys
from pathlib import Path


def save(path, obj):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(obj, indent=2))
    temp.replace(path)


class Checkpoint:
    def __init__(self, path):
        self.path = Path(path)
        self.weights = json.loads((self.path/'model.safetensors.index.json').read_text())['weight_map']
        self.headers = {}
        self.config = json.loads((self.path/'config.json').read_text())

    def tensor(self, name):
        shard = self.path / self.weights[name]
        with shard.open('rb') as f:
            if shard not in self.headers:
                length, = struct.unpack('<Q', f.read(8))
                self.headers[shard] = length+8, json.loads(f.read(length))
            offset, header = self.headers[shard]
            entry = header[name]
            a,b = entry['data_offsets']
            f.seek(offset+a)
            data = f.read(b-a)
            assert len(data)==b-a
            return data

    def signatures(self, layer):
        result = []
        for expert in range(self.config['num_experts']):
            digest = hashlib.sha256()
            for proj in ('gate','up','down'):
                digest.update(self.tensor(f'model.layers.{layer}.mlp.experts.{expert}.{proj}_proj.weight'))
            result.append(digest.hexdigest())
        assert len(set(result))==len(result)
        return result


if __name__ == '__main__':
    original, released = map(Checkpoint,sys.argv[1:3])
    out = Path('results/cerebras_kept_experts.json')
    mapping = json.loads(out.read_text()) if out.exists() else {}
    for layer in range(original.config['num_hidden_layers']):
        if str(layer) in mapping: continue
        lookup = {s:i for i,s in enumerate(original.signatures(layer))}
        mapping[str(layer)] = [lookup[s] for s in released.signatures(layer)]
        save(out,mapping)
