"""Pin and sample LiveCodeBench Lite v1; keep private test data in local scratch."""
import base64
import io
import json
import pickle
import random
import zlib
from collections import Counter
from common import root,scratch,download,save,model
from transformers import AutoTokenizer

REV='0fe84c3912ea0c4d4a78037083943e8f0c4dd505'
class Plain(pickle.Unpickler):
    def find_class(self,*args):raise ValueError('unexpected class in benchmark data')

def tests(record):
    raw=record['private_test_cases']
    try: private=json.loads(raw)
    except json.JSONDecodeError:
        private=json.loads(Plain(io.BytesIO(zlib.decompress(base64.b64decode(raw)))).load())
    public=json.loads(record['public_test_cases'])
    combined=public+private
    assert public and private
    return dict(inputs=[t['input'] for t in combined],outputs=[t['output'] for t in combined],fn_name=json.loads(record['metadata']).get('func_name'))

def main():
    manifest=root/'lcb-manifest.json'
    if manifest.exists() and (scratch/'lcb-prompts.json').exists():
        meta=json.loads(manifest.read_text())
        if meta['revision']==REV and len(meta['tasks'])==256 and all((scratch/'lcb-tests'/(r['task_id']+'.json')).is_file() for r in meta['tasks']):
            return
    path=download('livecodebench/code_generation_lite',REV,'test.jsonl',1252609773)
    tok=AutoTokenizer.from_pretrained(model)
    candidates=[]
    case_dir=scratch/'lcb-tests'
    case_dir.mkdir(exist_ok=True)
    with path.open() as stream:
        for line in stream:
            r=json.loads(line)
            ident=r['platform']+'-'+r['question_id']
            pre=r['starter_code'].strip()
            instruction='Write a Python 3 solution. '+('Use the provided signature.\n'+pre if pre else 'Read from standard input and write to standard output.')
            prompt=tok.apply_chat_template([dict(role='user',content=instruction+'\n\n'+r['question_content'])],tokenize=False,add_generation_prompt=True)+'```python\n'
            if len(tok.encode(prompt,add_special_tokens=False))+1536>8192:continue
            candidates.append(dict(task_id=ident,prompt=prompt,difficulty=r['difficulty'],platform=r['platform']))
    chosen=sorted(random.Random(42).sample(sorted(candidates,key=lambda r:r['task_id']),256),key=lambda r:r['task_id'])
    ids={r['task_id'] for r in chosen}
    assert len(ids)==256
    with path.open() as stream:
        for line in stream:
            r=json.loads(line); key=r['platform']+'-'+r['question_id']
            if key in ids:
                assert '/' not in key
                save(case_dir/(key+'.json'),dict(input_output=json.dumps(tests(r))))
    save(scratch/'lcb-prompts.json',chosen)
    save(root/'lcb-manifest.json',dict(revision=REV,shard='test.jsonl',seed=42,eligible=len(candidates),tasks=[{k:v for k,v in r.items() if k!='prompt'} for r in chosen]))
if __name__=='__main__':main()
