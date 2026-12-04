"""Record public-checkpoint evaluation progress; no model loading or prediction."""
from collections import deque
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import subprocess
import time

root = Path(__file__).resolve().parents[1]
output = root / "runs/public-reference-20261204"
pid = int((root / "runs/evaluation.pid").read_text().strip())
while True:
    process = subprocess.run(["ps", "-p", str(pid), "-o", "stat=,etime=,pcpu=,rss="],
                             capture_output=True, text=True)
    gpu = subprocess.check_output(["nvidia-smi", "--query-gpu=utilization.gpu,memory.used,power.draw",
                                   "--format=csv,noheader,nounits"], text=True).strip()
    with (root / "runs/evaluation.log").open() as f:
        tail = [line.rstrip() for line in deque(f, maxlen=5)]
    record = {"time": datetime.now(timezone(timedelta(hours=8))).isoformat(),
              "pid": pid, "process": process.stdout.strip(), "gpu": gpu,
              "synthetic_complete": (output / "synthetic_comparison.json").exists(),
              "completed_folds": len(list((output / "real-evaluation/real38").glob("*/repeat-*-fold-*.json"))),
              "summary_complete": (output / "summary.json").exists(), "tail": tail}
    with (root / "runs/evaluation-monitor.jsonl").open("a") as f:
        f.write(json.dumps(record) + "\n")
    print(json.dumps(record), flush=True)
    if process.returncode != 0 or record["summary_complete"]:
        break
    time.sleep(30)
