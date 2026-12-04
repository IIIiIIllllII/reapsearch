import os
import argparse
import csv
import datetime
import json
import math
import subprocess
import threading
import time
from pathlib import Path

import torch

from vllm import LLM, SamplingParams


CHAT = [
    'Why are leaves green? Explain for a nine-year-old.',
    'Give a vegetarian dinner plan for two using lentils and carrots.',
    'Draft a brief, polite email moving our meeting from Tuesday to Thursday.',
    'What is the difference between correlation and causation? Give one example.',
    'Translate into Spanish: The train leaves at noon.',
    'Write a four-line poem about walking home in the rain.',
    'Explain how to check a bicycle tire before a ride.',
    'Summarize in ten words: A storm delayed the ferry, so commuters took a bus.',
    'Sort these from smallest to largest: 0.09, 1/8, 0.101.',
    'Give two ways to make an apartment quieter without construction.',
    'Explain why an ice cube floats.',
    'Rewrite in active voice: The data were reviewed by the team.',
    'Give a packing list for a one-night summer camping trip.',
    'A jar has three red and two blue beads. What is the chance of drawing blue?',
    'Show a JSON object describing a book with title and author fields.',
    'What clarifying question would you ask someone planning a vacation?',
    'List three ways to verify a historical claim.',
    'Explain compound interest using a small numerical example.',
    'Suggest a fifteen-minute warm-up exercise for a writing workshop.',
    'Name two differences between a comet and an asteroid.',
]
TOOLS=[
    ('weather','city','Paris','Get the weather for Paris.'),
    ('track_parcel','tracking_number','ZX120','Track parcel ZX120.'),
    ('lookup_book','title','Dune','Look up the book Dune.'),
    ('find_station','city','Oslo','Find a train station in Oslo.'),
    ('convert_currency','pair','USD/EUR','Get the current USD/EUR conversion rate.'),
]


def atomic(path,data):
    temp=path.with_suffix('.tmp')
    temp.write_text(json.dumps(data,ensure_ascii=False,indent=2))
    temp.replace(path)


def log(model,config,metrics,seconds,peak):
    p=Path('results/results.csv')
    with p.open('a') as f:
        w=csv.writer(f)
        if f.tell()==0: w.writerow(['timestamp','model','stage','config','metrics','wall_time_s','peak_vram_bytes'])
        w.writerow([datetime.datetime.now(datetime.timezone.utc).isoformat(),model,int(os.getenv('EXPERIMENT_STAGE','1')),json.dumps(config),json.dumps(metrics),seconds,peak])


@torch.inference_mode()
def run(model,label,lcb=None,lcb_only=False):
    root=Path('results')
    out=root/(label+'-vllm')
    out.mkdir(exist_ok=True)
    (root/'samples'/'vllm').mkdir(parents=True,exist_ok=True)
    peak=[0]
    def monitor():
        while True:
            mb=subprocess.check_output(['nvidia-smi','--query-gpu=memory.used','--format=csv,noheader,nounits'],text=True)
            peak[0]=max(peak[0],int(mb.strip())*2**20)
            time.sleep(1)
    threading.Thread(target=monitor,daemon=True).start()
    start=time.monotonic()
    llm=LLM(model=model,dtype='bfloat16',max_model_len=8192,seed=42,gpu_memory_utilization=.88,generation_config='vllm')
    tok=llm.get_tokenizer()
    log(label+'-vllm',{'step':'load'}, {}, time.monotonic()-start,peak[0])
    suites=['samples','humaneval','mbpp']
    if lcb: suites.append('lcb')
    if lcb_only:
        if not lcb: raise ValueError('missing LCB fixture')
        suites=['lcb']
    for name in suites:
        start=time.monotonic()
        peak[0]=0
        path=out/f'{name}.json'
        if name=='samples':
            rows=[dict(prompt=prompt,tools=None) for prompt in CHAT]
            for fn,arg,_,prompt in TOOLS:
                tool=dict(type='function',function=dict(name=fn,description=fn.replace('_',' '),parameters=dict(type='object',properties={arg:dict(type='string')},required=[arg])))
                rows.append(dict(prompt=prompt,tools=[tool]))
        elif name=='lcb':
            rows=json.loads(Path(lcb).read_text())
        else:
            rows=json.loads((root/'fixtures'/f'{name}.json').read_text())
        done=json.loads(path.read_text()) if path.exists() else []
        if len(done)==len(rows): continue
        limit=256 if name=='samples' else 1536
        for j in range(len(done),len(rows),64):
            batch=rows[j:j+64]
            inputs=[]
            for row in batch:
                if name=='lcb':
                    inputs.append(row['prompt'])
                elif name=='samples':
                    inputs.append(tok.apply_chat_template([dict(role='user',content=row['prompt'])],tools=row['tools'],tokenize=False,add_generation_prompt=True))
                else:
                    content='Please provide a self-contained Python script that solves the following problem in a markdown code block:\n```\n'+row['prompt'].strip()+'\n```\n'
                    prefill='Below is a Python script with a self-contained function that solves the problem and passes corresponding tests:\n```python\n'
                    inputs.append(tok.apply_chat_template([dict(role='user',content=content),dict(role='assistant',content=prefill+'__START__')],tokenize=False).split('__START__')[0])
            params=SamplingParams(temperature=0,max_tokens=limit,stop=['\n```'] if name!='samples' else None)
            outputs=llm.generate(inputs,params,use_tqdm=False)
            for r,response in zip(batch,outputs,strict=True):
                done.append(dict(**r,output=response.outputs[0].text))
            atomic(path,done)
        metrics={'samples':len(done)}
        if name=='samples':
            for i,r in enumerate(done):
                side=root/'samples'/'vllm'/f'{i+1:02}.json'
                record=json.loads(side.read_text()) if side.exists() else dict(prompt=r['prompt'],tools=r['tools'],outputs={})
                record['outputs'][label]=r['output']
                atomic(side,record)
        log(label+'-vllm',dict(step=name,seed=42,max_tokens=limit,temperature=0),metrics,time.monotonic()-start,peak[0])

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('model')
    p.add_argument('label')
    p.add_argument('--lcb')
    p.add_argument('--lcb-only',action='store_true')
    a=p.parse_args()
    run(a.model,a.label,a.lcb,a.lcb_only)
