from pathlib import Path
import json,subprocess,shutil
from datetime import datetime,timezone,timedelta
root=Path.cwd(); run=root/'runs/pretrain-42-finite'
launch=json.loads((root/'runs/launch-logs/pretrain-42-finite-launch.json').read_text())
status=json.loads((run/'status.json').read_text()) if (run/'status.json').exists() else {}
log=root/'runs/launch-logs/pretrain-42-finite.log'
with log.open('rb') as f:
    f.seek(max(0,log.stat().st_size-1600)); tail=f.read().decode(errors='replace').splitlines()[-6:]
record={'time':datetime.now(timezone(timedelta(hours=8))).isoformat(),
        'pid':launch['pid'],'process':subprocess.run(['ps','-p',str(launch['pid']),'-o','stat,etime,%cpu,rss','--no-headers'],capture_output=True,text=True).stdout.strip(),
        'status':{k:status.get(k) for k in ['status','step','next_task_id','best_step','best_loss','confirmation_count']},
        'gpu':subprocess.run(['nvidia-smi','--query-gpu=utilization.gpu,memory.used,power.draw','--format=csv,noheader,nounits'],capture_output=True,text=True).stdout.strip(),
        'free_disk_GiB':round(shutil.disk_usage(root).free/2**30,2),'tail':tail,'failure_file':(run/'failure.json').exists()}
with (root/'runs/launch-logs/monitor.jsonl').open('a') as f: f.write(json.dumps(record)+'\n')
print(json.dumps(record))
