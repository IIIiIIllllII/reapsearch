import argparse,json,subprocess,sys,os,shutil,tempfile
from pathlib import Path
from evalplus.sanitize import sanitize

p=argparse.ArgumentParser()
p.add_argument('directory',type=Path)
p.add_argument('--suite',choices=['humaneval','mbpp'])
args=p.parse_args()
for suite in ([args.suite] if args.suite else ['humaneval','mbpp']):
    rows=json.loads((args.directory/f'{suite}.json').read_text())
    path=args.directory/f'{suite}.jsonl'
    with path.open('w') as f:
        for r in rows:
            f.write(json.dumps(dict(task_id=r['task_id'],solution=sanitize(r['output'],entrypoint=r['entry_point'])))+'\n')
    result=path.with_name(path.stem+'_eval_results.json')
    if result.exists(): continue
    with tempfile.TemporaryDirectory(prefix='reap-eval-') as temp:
        work=Path(temp)
        cache=work/'.cache'/'evalplus'
        shutil.copytree(Path.home()/'.cache'/'evalplus',cache)
        shutil.copyfile(path,work/path.name)
        shutil.copyfile(Path(__file__).with_name('restricted.py'),work/'restricted.py')
        for item in [work,*work.rglob('*')]: os.chown(item,65534,65534)
        env=dict(PATH='/venv/main/bin:/usr/bin:/bin',HOME=temp,TMPDIR=temp,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
        subprocess.run([sys.executable,'restricted.py','--dataset',suite,'--samples',path.name,'--parallel','6'],cwd=work,env=env,user=65534,group=65534,extra_groups=[],check=True)
        tmp=result.with_suffix(f'.{os.getpid()}.tmp')
        shutil.copyfile(work/result.name,tmp)
        tmp.replace(result)
