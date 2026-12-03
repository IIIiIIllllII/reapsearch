import json
from pathlib import Path

root=Path('results')
base=json.loads((root/'cerebras_kept_experts.json').read_text())
if len(base)!=48: raise ValueError('reference mapping is incomplete')
total_intersection=total_union=0
rows=[]
for layer,ref in sorted(base.items(),key=lambda kv:int(kv[0])):
    stats=json.loads((root/'observer'/f'layer-{layer}.json').read_text())
    scores=stats['saliency']
    keep=json.loads((root/'our_kept'/f'kept-{layer}.json').read_text())
    a,b=set(ref),set(keep)
    if len(a)!=len(b): raise ValueError('different cardinalities')
    mid=(min(scores[i] for i in b)+max(scores[i] for i in set(range(len(scores)))-b))/2
    rows.append(dict(layer=int(layer),intersection=len(a&b),union=len(a|b),jaccard=len(a&b)/len(a|b),cutoff=mid,
                     differences=[dict(expert=i,score=scores[i],relative_to_cutoff=scores[i]-mid,kept_by='ours' if i in b else 'cerebras') for i in sorted(a^b)]))
    total_intersection+=len(a&b)
    total_union+=len(a|b)
(root/'overlap.json').write_text(json.dumps(dict(layers=rows,macro=sum(r['jaccard'] for r in rows)/len(rows),micro=total_intersection/total_union),indent=2))
