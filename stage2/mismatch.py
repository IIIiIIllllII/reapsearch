"""Each row is a contested expert, not an invented pairing of two expert IDs."""
import csv,json,statistics
from pathlib import Path
root=Path('results')
out=root/'stage2'
out.mkdir(exist_ok=True)
refs=json.loads((root/'cerebras_kept_experts.json').read_text())
rows=[]
for layer,ids in refs.items():
    scores=json.loads((root/'observer'/f'layer-{layer}.json').read_text())['saliency']
    ours=set(json.loads((root/'our_kept'/f'kept-{layer}.json').read_text()))
    ref=set(ids)
    order=sorted(range(len(scores)),key=lambda i:(-scores[i],i))
    assert set(order[:103])==ours
    cutoff=(scores[order[102]]+scores[order[103]])/2
    for expert in sorted(ours^ref):
        rank=order.index(expert)+1
        gap=scores[expert]-cutoff
        rows.append(dict(layer=int(layer),expert=expert,kept_by='M0' if expert in ours else 'Cerebras',rank=rank,rank_distance=abs(rank-103.5),saliency=scores[expert],cutoff=cutoff,gap=gap,relative_gap=gap/cutoff))
with (out/'mismatch.csv').open('w') as f:
    writer=csv.DictWriter(f,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)
for group in ('M0','Cerebras'):
    data=[r for r in rows if r['kept_by']==group]
    print(group,len(data),'median rank/gap',statistics.median(r['rank_distance'] for r in data),statistics.median(abs(r['relative_gap']) for r in data),'within5',sum(r['rank_distance']<=5 for r in data),'within10%',sum(abs(r['relative_gap'])<=.10 for r in data),'rank range',min(r['rank'] for r in data),max(r['rank'] for r in data))
print('Layer group counts:',[sum(lo<=r['layer']<lo+12 for r in rows)//2 for lo in range(0,48,12)])
