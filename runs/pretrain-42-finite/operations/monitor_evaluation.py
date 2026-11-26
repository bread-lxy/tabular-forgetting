from pathlib import Path
from datetime import datetime, timezone, timedelta
from collections import deque
import json
import subprocess

root = Path(__file__).resolve().parents[3]
run = root / "runs/pretrain-42-finite"
launch = json.loads((run / "final-evaluation-launch.json").read_text())
output = run / "final-evaluation"
process = subprocess.run(["ps", "-p", str(launch["pid"]), "-o", "stat=,etime=,pcpu=,rss="], capture_output=True, text=True)
gpu = subprocess.check_output(["nvidia-smi", "--query-gpu=utilization.gpu,memory.used,power.draw", "--format=csv,noheader,nounits"], text=True).strip()
with (root / launch["log"]).open() as handle:
    tail = list(deque(handle, maxlen=5))
result = {"time": datetime.now(timezone(timedelta(hours=8))).isoformat(),
          "pid": launch["pid"], "process": process.stdout.strip(), "gpu": gpu,
          "synthetic_test_complete": (output / "synthetic_test.json").exists(),
          "completed_folds": len(list((output / "real38").glob("*/*.json"))),
          "summary_complete": (output / "real38_summary.json").exists(),
          "tail": [line.rstrip() for line in tail]}
with (run / "evaluation-monitor.jsonl").open("a") as handle:
    handle.write(json.dumps(result) + "\n")
print(json.dumps(result))
