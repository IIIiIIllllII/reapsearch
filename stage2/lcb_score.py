import concurrent.futures
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from common import scratch,save

def grade(row):
    task=row['task_id']
    fixtures=scratch/'lcb-tests'
    with tempfile.TemporaryDirectory(dir=scratch) as tmp:
        work=Path(tmp)
        for src,name in [('eval/restricted.py','restricted.py'),('stage2/lcb_worker.py','worker.py'),('vendor/lcb/lcb_runner/evaluation/testing_util.py','testing_util.py'),(fixtures/f'{task}.json','case.json')]:
            shutil.copyfile(src,work/name)
        (work/'solution.py').write_text(row['output'])
        for p in [work,*work.iterdir()]:os.chown(p,65534,65534)
        env=dict(PATH='/venv/main/bin:/usr/bin:/bin',HOME=tmp,TMPDIR=tmp,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
        with (work/'log').open('wb') as log:
            try:
                proc=subprocess.run([sys.executable,'restricted.py','--lcb-worker'],cwd=work,env=env,user=65534,group=65534,extra_groups=[],stdout=log,stderr=subprocess.STDOUT,timeout=100)
            except subprocess.TimeoutExpired:
                return dict(task_id=task,passed=False,error='global_timeout')
        raw=(work/'log').read_text(errors='replace')
        lines=[l for l in raw.splitlines() if l.startswith('REAP_LCB_RESULT ')]
        if not lines:
            if 'Traceback' in raw and ('restricted.py' in raw or 'ModuleNotFoundError' in raw):raise RuntimeError('LCB worker error: '+raw[-500:])
            return dict(task_id=task,passed=False,error='execution_failure')
        return dict(task_id=task,**json.loads(lines[-1].partition(' ')[2]))

def main(directory):
    result=directory/'lcb_eval_results.json'
    done=json.loads(result.read_text()) if result.exists() else {}
    rows=json.loads((directory/'lcb.json').read_text())
    assert len(rows)==256
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
        for verdict in pool.map(grade,[r for r in rows if r['task_id'] not in done]):
            done[verdict['task_id']]=verdict
            save(result,done)
    print('LiveCodeBench Lite',sum(v['passed'] for v in done.values()),'/',len(done))
if __name__=='__main__':main(Path(sys.argv[1]))
