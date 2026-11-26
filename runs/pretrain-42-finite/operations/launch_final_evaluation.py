"""Audit completed W0 and launch the already approved independent evaluation."""
from pathlib import Path
from datetime import datetime, timezone, timedelta
import os
import runpy
import subprocess

root = Path(__file__).resolve().parents[3]
run = root / "runs/pretrain-42-finite"
os.chdir(root)
runtime_env = {"CUBLAS_WORKSPACE_CONFIG": ":4096:8",
               "PYTORCH_ALLOC_CONF": "expandable_segments:True",
               "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
               "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"}
os.environ.update(runtime_env)

import torch
from nanopretrain.common import code_identity, digest, file_hash, load_config, read_json, write_json
from nanopretrain.stopping import stopping_decision

launch_path = run / "final-evaluation-launch.json"
if launch_path.exists():
    raise RuntimeError("An evaluation launch is already recorded; inspect it before continuing")
cfg = load_config(root / "configs/pretrain.yaml")
state = read_json(run / "status.json")
record = read_json(run / "W0.json")
assert state["status"] == "completed"
assert not (run / "failure.json").exists()
assert record["identity"]["config"] == digest(cfg)
assert record["identity"]["code"] == digest(code_identity())
assert file_hash(run / "W0.pt") == record["sha256"]
evaluations = [read_json(p) for p in sorted((run / "evaluations").glob("step-*.json"))]
best = min(evaluations, key=lambda item: item["ce10"])
assert best["step"] == record["step"] == state["best_step"]
assert best["ce10"] == record["ce10"] == state["best_loss"]
end_step = state["step"]
start_step = end_step - cfg["stopping"]["window_updates"]
start = read_json(run / "evaluations" / f"step-{start_step:09d}.json")
end = read_json(run / "evaluations" / f"step-{end_step:09d}.json")
assert start["table_sha256"] == end["table_sha256"]
start_losses, end_losses = list(start["table_ce10"]), list(end["table_ce10"])
if state["confirmation_count"]:
    count = state["confirmation_count"]
    extra = read_json(run / "evaluations" / f"confirmation-{end_step:09d}-{count}.json")
    assert extra["start_step"] == start_step and extra["end_step"] == end_step
    assert extra["start"]["table_sha256"] == extra["end"]["table_sha256"]
    assert len(extra["start"]["table_sha256"]) == count
    assert len(set(extra["start"]["table_sha256"])) == count
    assert set(start["table_sha256"]).isdisjoint(extra["start"]["table_sha256"])
    start_losses += extra["start"]["table_ce10"]
    end_losses += extra["end"]["table_ce10"]
decision = stopping_decision(cfg, end_step, state["history"], start_losses, end_losses)
assert decision == read_json(run / "evaluations" / f"stopping-{end_step:09d}.json")
assert decision["condition1"] and decision["condition2"] and decision["stop"]

def finite(value):
    if isinstance(value, torch.Tensor):
        return bool(torch.isfinite(value).all())
    if isinstance(value, dict):
        return all(finite(item) for item in value.values())
    if isinstance(value, (list, tuple)):
        return all(finite(item) for item in value)
    return True

weights = torch.load(run / "W0.pt", map_location="cpu", weights_only=True)
snapshot = torch.load(run / "snapshots" / f"step-{record['step']:09d}.pt", map_location="cpu", weights_only=True)
assert weights["weight_state"] == "schedulefree_eval" and finite(weights["model"])
assert all(torch.equal(value, snapshot["model"][name]) for name, value in weights["model"].items())
latest = read_json(run / "latest.json")
assert file_hash(run / latest["file"]) == latest["sha256"]
checkpoint = torch.load(run / latest["file"], map_location="cpu", weights_only=False)
assert checkpoint["state"]["step"] == end_step and checkpoint["state"]["next_task_id"] == end_step
assert finite(checkpoint["model"]) and finite(checkpoint["optimizer"])
assert checkpoint["identity"] == record["identity"]
runpy.run_path(str(run / "operations/summarize_training.py"), run_name="__main__")
audit = {"completed_updates": end_step, "W0_step": record["step"], "W0_sha256": record["sha256"],
         "config_and_source_verified": True, "minimum_fixed_validation_verified": True,
         "W0_equals_selected_snapshot": True, "W0_and_resume_optimizer_finite": True,
         "full_log_sequence_verified": True, "stopping_recomputed": decision,
         "resume_sha256": latest["sha256"]}
write_json(run / "completion-audit.json", audit)
command = [str(root / ".venv/bin/python"), "-u", "-m", "nanopretrain.cli", "evaluate",
           "--run-dir", "runs/pretrain-42-finite", "--eval-data", "DataSet/pretraining",
           "--real-data", "DataSet/real38", "--output", "runs/pretrain-42-finite/final-evaluation"]
log_path = root / "runs/launch-logs/pretrain-42-finite-evaluation.log"
with log_path.open("xb") as log:
    process = subprocess.Popen(command, cwd=root, env=os.environ.copy(), stdout=log,
                               stderr=subprocess.STDOUT, start_new_session=True)
write_json(launch_path, {"time": datetime.now(timezone(timedelta(hours=8))).isoformat(),
                        "pid": process.pid, "command": command, "cwd": str(root),
                        "environment": runtime_env, "W0_sha256": record["sha256"],
                        "log": str(log_path.relative_to(root))})
print({"evaluation_pid": process.pid, "W0_step": record["step"], "completed_updates": end_step})
