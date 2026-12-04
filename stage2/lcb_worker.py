import json
from pathlib import Path
from testing_util import run_test

sample=json.loads(Path('case.json').read_text())
n=len(json.loads(sample['input_output'])['inputs'])
solution=Path('solution.py').read_text()
values,details=run_test(sample,test=solution,timeout=6)
passed=len(values)==n and all(x is True or x==1 for x in values)
print('REAP_LCB_RESULT',json.dumps(dict(passed=bool(passed),tests=n,error=details.get('error_code'))))
