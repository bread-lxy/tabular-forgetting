#!/usr/bin/env bash
set -euo pipefail
cd /root/autodl-tmp/nanotabpfn-finetune-20261205
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export PYTHONUNBUFFERED=1
test -f runs/finetune-preparation-20261205/remote-environment.json
test -f runs/finetune-preparation-20261205/tests.xml
test ! -e evaluation.pid
nohup .venv/bin/python -u scripts/evaluate_fixed_baseline.py --output runs/w0-normalized-20261205 > evaluation.log 2>&1 < /dev/null &
echo $! > evaluation.pid
nohup .venv/bin/python runs/finetune-preparation-20261205/monitor_remote.py > monitor.log 2>&1 < /dev/null &
cat evaluation.pid
