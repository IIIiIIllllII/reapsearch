import json
from pathlib import Path

from evalplus.data import get_human_eval_plus,get_mbpp_plus

root=Path('results/fixtures')
root.mkdir(exist_ok=True,parents=True)
for name,load in [('humaneval',get_human_eval_plus),('mbpp',get_mbpp_plus)]:
    p=root/f'{name}.json'
    if not p.exists():
        import shutil
        assert shutil.disk_usage(root).free>512*1024**2
        tasks=load()
        p.write_text(json.dumps([dict(task_id=k,prompt=t['prompt'],entry_point=t['entry_point']) for k,t in tasks.items()]))

# Reconstruct the fixed perplexity set from public row IDs and pinned test splits.
from huggingface_hub import hf_hub_download
import pyarrow.parquet as pq

indices=json.loads(Path('results/ppl-row-ids.json').read_text())
sources=[
    ('python','code-search-net/code_search_net','bd0cf261e357a3eb5c8fba490d23ec1a1cd59555','python/test-00000-of-00001.parquet','func_code_string'),
    ('english','Salesforce/wikitext','b08601e04326c79dfdd32d625aee71d232d685c3','wikitext-2-raw-v1/test-00000-of-00001.parquet','text'),
]
for name,repo,rev,file,column in sources:
    target=root/f'{name}.json'
    if target.exists():
        continue
    import shutil
    from huggingface_hub.constants import HF_HOME
    cache=Path(HF_HOME)
    cache.mkdir(exist_ok=True,parents=True)
    if shutil.disk_usage(cache).free<64*1024**2:
        raise RuntimeError('insufficient free space for test split')
    shard=hf_hub_download(repo,file,revision=rev,repo_type='dataset')
    values=pq.read_table(shard,columns=[column])[column]
    rows=[dict(row=i,text=values[i].as_py()) for i in indices[name]]
    target.write_text(json.dumps(rows))
