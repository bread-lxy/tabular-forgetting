"""Record the authorized baseline run's process, GPU and saved progress."""
from collections import deque
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import time

root = Path('/root/autodl-tmp/nanotabpfn-finetune-20261205')
output = root / 'runs/w0-normalized-20261205'
pid = int((root / 'evaluation.pid').read_text())
while True:
    process = subprocess.run(['ps','-p',str(pid),'-o','stat=,etime=,pcpu=,rss='],
                             capture_output=True,text=True)
    gpu = subprocess.check_output(['nvidia-smi','--query-gpu=utilization.gpu,memory.used,power.draw',
                                   '--format=csv,noheader,nounits'],text=True).strip()
    with (root / 'evaluation.log').open() as stream:
        tail = [line.rstrip() for line in deque(stream,maxlen=3)]
    status_file = output / 'status.json'
    status = json.loads(status_file.read_text()) if status_file.exists() else {'status':'starting'}
    record = {'time':datetime.now(timezone.utc).isoformat(),'pid':pid,'process':process.stdout.strip(),
              'gpu':gpu,'synthetic_tables':len(list((output/'synthetic-predictions').glob('*.json'))),
              'real_folds':len(list((output/'real38').glob('*/repeat-*-fold-*.json'))),
              'status':status['status'],'tail':tail}
    with (root/'evaluation-monitor.jsonl').open('a') as stream:
        stream.write(json.dumps(record)+'\n')
    if status['status'] in ('completed','failed') or process.returncode != 0:
        break
    time.sleep(30)
