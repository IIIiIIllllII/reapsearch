import json,random,sys
import pyarrow.parquet as pq
import torch
from transformers import AutoTokenizer
from common import root,source,scratch,model,save,download

specs={
 'english':('HuggingFaceFW/fineweb-edu','87f09149ef4734204d70ed1d046ddc9ca3f2b8f9','sample/10BT/000_00000.parquet',2152819114),
 'chat':('HuggingFaceH4/ultrachat_200k','8049631c405ae6576f93f445c6b8166f76f5505a','data/train_sft-00000-of-00003-a3ecf92756993583.parquet',243999189)
}

def schedule():
    packs=json.loads(Path('results/adaptive/pilot-448/schedule.json').read_text())
    assert len(packs)==2688
    rng=random.Random(42)
    sets={kind:[] for kind in specs}
    for group in range(6):
        pool=[p for p in packs if p.startswith(f'{group:02}-')]
        assert len(pool)==448
        rng.shuffle(pool)
        sets['english'].extend(pool[:112])
        sets['chat'].extend(pool[112:112+44+(group<5)])
    for kind,names in sets.items():
        save(root/f'{kind}-schedule.json',sorted(names))
    return sets

def documents(kind,table,tok,rng):
    order=list(range(table.num_row_groups))
    rng.shuffle(order)
    starts=[0]
    for g in range(table.num_row_groups):starts.append(starts[-1]+table.metadata.row_group(g).num_rows)
    for g in order:
        cols=['text','id'] if kind=='english' else ['messages','prompt_id']
        rows=table.read_row_group(g,columns=cols)
        indices=list(range(len(rows)))
        rng.shuffle(indices)
        for i in indices:
            record=rows.slice(i,1).to_pylist()[0]
            if kind=='english':
                ids=tok.encode(record['text'],add_special_tokens=False)+[tok.eos_token_id]
                identifier=record['id']
            else:
                ids=tok.apply_chat_template(record['messages'],tokenize=True,add_generation_prompt=False)
                identifier=record['prompt_id']
            if ids:yield (starts[g]+i,identifier,ids)

def replace(kind,names,tok):
    dest=scratch/'tokens'/kind
    dest.mkdir(parents=True,exist_ok=True)
    manifest=root/f'{kind}-manifest.json'
    if manifest.exists() and all((dest/n).exists() for n in names):return
    table=pq.ParquetFile(download(*specs[kind]))
    docs=documents(kind,table,tok,random.Random(42))
    ids=[];pos=0;result=[]
    for name in sorted(names):
        original=torch.load(source/name,weights_only=True)
        mask=original['attention_mask']
        n=int(mask.sum())
        stream=[]; pieces=[]
        while len(stream)<n:
            if pos==len(ids):row,identifier,ids=next(docs);pos=0
            end=min(len(ids),pos+n-len(stream))
            stream.extend(ids[pos:end])
            pieces.append([row,identifier,pos,end])
            pos=end
        packed=torch.zeros_like(original['input_ids'])
        packed[mask]=torch.tensor(stream,dtype=packed.dtype)
        temp=dest/(name+'.tmp')
        torch.save(dict(input_ids=packed,attention_mask=mask),temp);temp.replace(dest/name)
        result.append(dict(pack=name,valid_tokens=n,segments=pieces))
    save(manifest,dict(dataset=specs[kind][:3],seed=42,segment_fields=['row','id','token_start','token_end_exclusive'],packs=result))

from pathlib import Path
if __name__=='__main__':
    sets=schedule()
    if '--schedule-only' not in sys.argv:
        tok=AutoTokenizer.from_pretrained(model)
        for kind in specs:replace(kind,sets[kind],tok)
