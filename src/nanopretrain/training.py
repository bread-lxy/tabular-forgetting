from __future__ import annotations

from copy import deepcopy
import json
import os
from pathlib import Path
import signal
import time
import traceback
import uuid

import torch
import yaml

from .common import (capture_code, code_identity, digest, file_hash, read_json, restore_rng,
                     rng_state, runtime_info, verify_vendor, write_json)
from .data import FixedTables, prepare_tables
from .model import evaluate_tables, make_model, make_optimizer, train_update
from .prior import prior_snapshot, table_stream
from .stopping import stopping_decision


def atomic_torch_save(value, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("wb") as f:
        torch.save(value, f)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def inference_payload(model, cfg, step, validation_loss):
    return {"kind": "inference", "weight_state": "schedulefree_eval", "step": step,
            "validation_ce10": validation_loss, "model_config": cfg["model"],
            "model": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}}


def load_inference(model, path):
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if payload.get("kind") != "inference" or payload.get("weight_state") != "schedulefree_eval":
        raise ValueError("Inference requires ScheduleFree evaluation weights")
    model.load_state_dict(payload["model"])
    model.eval()
    return payload


def save_resume(directory, model, optimizer, state, identity, retain):
    # Always persist the train representation together with its optimizer state.
    if not all(group["train_mode"] for group in optimizer.param_groups):
        raise ValueError("Resume checkpoint must be saved in optimizer training mode")
    if not torch.stack([torch.isfinite(p).all() for p in model.parameters()]).all():
        raise FloatingPointError("Non-finite parameters; keeping the previous complete checkpoint")
    path = Path(directory) / "resume" / f"step-{state['step']:09d}.pt"
    payload = {"kind": "resume", "weight_state": "schedulefree_train", "model": model.state_dict(),
               "optimizer": optimizer.state_dict(), "state": deepcopy(state),
               "rng": rng_state(), "identity": identity}
    atomic_torch_save(payload, path)
    write_json(Path(directory) / "latest.json", {"file": str(path.relative_to(directory)),
                                               "sha256": file_hash(path), "step": state["step"]})
    older = sorted(path.parent.glob("step-*.pt"))[:-retain]
    for previous in older:
        previous.unlink()


def export_w0(run, state, identity):
    best_path = run / "snapshots" / f"step-{state['best_step']:09d}.pt"
    best = torch.load(best_path, map_location="cpu", weights_only=True)
    if best["step"] != state["best_step"] or best["validation_ce10"] != state["best_loss"]:
        raise ValueError("Selected checkpoint and validation history disagree")
    atomic_torch_save(best, run / "best.pt")
    atomic_torch_save(best, run / "W0.pt")
    write_json(run / "W0.json", {"step": state["best_step"], "ce10": state["best_loss"],
                                "sha256": file_hash(run / "W0.pt"), "identity": identity})


def _check_stopping(cfg, run, evaluation_root, model, state, device):
    step = state["step"]
    start_step = step - cfg["stopping"]["window_updates"]
    if start_step <= cfg["optimizer"]["warmup_steps"]:
        return {"eligible": False, "stop": False, "needs_confirmation": False}
    start = read_json(run / "evaluations" / f"step-{start_step:09d}.json")
    end = read_json(run / "evaluations" / f"step-{step:09d}.json")
    if start["table_sha256"] != end["table_sha256"]:
        raise ValueError("Window endpoints evaluated different fixed tables")
    start_losses, end_losses = list(start["table_ce10"]), list(end["table_ce10"])
    decision = stopping_decision(cfg, step, state["history"], start_losses, end_losses)
    if not decision["condition1"]:
        return decision

    confirmation_dir = run / "stop_confirmation"
    start_model = None

    def evaluate_confirmation(count):
        nonlocal start_model
        # Read actual start checkpoint; never substitute the historical best W0.
        if start_model is None:
            saved_rng = rng_state()
            start_model = make_model(cfg, device)
            load_inference(start_model, run / "snapshots" / f"step-{start_step:09d}.pt")
            restore_rng(saved_rng)
        extra = FixedTables(confirmation_dir, cfg, "stop_confirmation", count, confirmation_prefix=True)
        a = evaluate_tables(start_model, extra, device)
        b = evaluate_tables(model, extra, device)
        write_json(run / "evaluations" / f"confirmation-{step:09d}-{count}.json",
                   {"start_step": start_step, "end_step": step,
                    "start": a, "end": b, "data_identity": extra.manifest["identity"]})
        return stopping_decision(cfg, step, state["history"],
                                 start_losses + a["table_ce10"], end_losses + b["table_ce10"])

    if state["confirmation_count"]:
        decision = evaluate_confirmation(state["confirmation_count"])
    if decision["needs_confirmation"]:
        count = state["confirmation_count"] + cfg["stopping"]["confirmation_increment"]
        prepare_tables(cfg, confirmation_dir, "stop_confirmation", count)
        state["confirmation_count"] = count
        decision = evaluate_confirmation(count)
    return decision


def run_training(cfg, run_dir, evaluation_root, device="cuda", resume=False,
                 preflight=False, max_updates=None):
    """Formal runs have no update budget. max_updates is only a disposable preflight limit."""
    if max_updates is not None and not preflight:
        raise ValueError("An update cap may only be used for disposable preflight runs")
    if not preflight and torch.device(device).type != "cuda":
        raise ValueError("Formal training requires the accepted CUDA environment")
    verify_vendor()
    run, evaluation_root = Path(run_dir), Path(evaluation_root)
    validation = FixedTables(evaluation_root / "validation", cfg, "validation",
                             cfg["evaluation"]["validation_tables"])
    identity = {"config": digest(cfg), "code": digest(code_identity()),
                "validation": validation.manifest["identity"], "runtime": runtime_info(),
                "preflight": preflight}
    if not resume:
        run.mkdir(parents=True, exist_ok=False)
        capture_code(run)
        (run / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
        write_json(run / "generator.json", prior_snapshot(cfg))
        write_json(run / "identity.json", identity)
    elif read_json(run / "identity.json") != identity:
        raise ValueError("Resume configuration, source, validation or environment differs")
    (run / "logs").mkdir(exist_ok=True)
    (run / "evaluations").mkdir(exist_ok=True)
    model = make_model(cfg, device)
    optimizer = make_optimizer(model, cfg)
    optimizer.train()
    state = {"step": 0, "next_task_id": 0, "history": [], "best_loss": float("inf"),
             "best_step": None, "confirmation_count": 0, "status": "running"}
    if resume:
        latest = read_json(run / "latest.json")
        path = run / latest["file"]
        if file_hash(path) != latest["sha256"]:
            raise ValueError("Resume checkpoint checksum mismatch")
        # This command only loads a local checkpoint produced by this run.
        saved = torch.load(path, map_location="cpu", weights_only=False)
        if saved["identity"] != identity or saved["weight_state"] != "schedulefree_train":
            raise ValueError("Invalid resume identity or optimizer representation")
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        state = saved["state"]
        restore_rng(saved["rng"])
        if state["status"] == "completed":
            # Recover an interruption between the completed checkpoint and W0 export.
            export_w0(run, state, identity)
            write_json(run / "status.json", state)
            return state
        selected = torch.load(run / "snapshots" / f"step-{state['best_step']:09d}.pt",
                              map_location="cpu", weights_only=True)
        atomic_torch_save(selected, run / "best.pt")
        state["status"] = "running"
    pause_requested = False

    def request_pause(signum, frame):
        nonlocal pause_requested
        pause_requested = True
        print("Pause requested; finishing the current update/evaluation before saving.", flush=True)

    old_handlers = {s: signal.signal(s, request_pause) for s in (signal.SIGINT, signal.SIGTERM)}
    log_path = run / "logs" / f"attempt-{uuid.uuid4().hex}.jsonl"

    def validate():
        started = time.perf_counter()
        optimizer.eval()
        model.eval()
        try:
            result = evaluate_tables(model, validation, device)
            result.update({"step": state["step"], "seconds": time.perf_counter() - started})
            snapshot = inference_payload(model, cfg, state["step"], result["ce10"])
            snapshot_path = run / "snapshots" / f"step-{state['step']:09d}.pt"
            atomic_torch_save(snapshot, snapshot_path)
            result["checkpoint_sha256"] = file_hash(snapshot_path)
            write_json(run / "evaluations" / f"step-{state['step']:09d}.json", result)
            state["history"].append({"step": state["step"], "ce10": result["ce10"]})
            if result["ce10"] < state["best_loss"]:
                state["best_loss"], state["best_step"] = result["ce10"], state["step"]
                atomic_torch_save(snapshot, run / "best.pt")
            decision = _check_stopping(cfg, run, evaluation_root, model, state, device)
            write_json(run / "evaluations" / f"stopping-{state['step']:09d}.json", decision)
            if decision["stop"]:
                state["status"] = "completed"
            print(f"step={state['step']} validation_ce10={result['ce10']:.6f} "
                  f"best_step={state['best_step']} stop={decision['stop']}", flush=True)
        finally:
            optimizer.train()
            model.train()

    def checkpoint():
        save_resume(run, model, optimizer, state, identity, cfg["training"]["retain_resume_states"])
        write_json(run / "status.json", state)

    try:
        if not resume:
            validate()
            checkpoint()
        if torch.device(device).type == "cuda":
            torch.cuda.reset_peak_memory_stats()
        with log_path.open("a", encoding="utf-8") as log, table_stream(
            cfg, "preflight" if preflight else "train", state["next_task_id"],
            None if max_updates is None else max(0, max_updates - state["step"])
        ) as tables:
            while state["status"] != "completed":
                if pause_requested or (max_updates is not None and state["step"] >= max_updates):
                    state["status"] = "preflight_complete" if preflight else "paused"
                    checkpoint()
                    break
                waited = time.perf_counter()
                table = next(tables)
                wait_seconds = time.perf_counter() - waited
                started = time.perf_counter()
                metrics = train_update(model, optimizer, table, cfg, device)
                state["step"] += 1
                state["next_task_id"] += 1
                metrics.update({"step": state["step"], "data_wait_seconds": wait_seconds,
                                "update_seconds": time.perf_counter() - started,
                                "table": table["metadata"],
                                "gpu_peak_bytes": torch.cuda.max_memory_allocated()
                                if torch.device(device).type == "cuda" else 0})
                log.write(json.dumps(metrics) + "\n")
                if state["step"] % cfg["training"]["eval_interval"] == 0:
                    validate()
                    checkpoint()
                elif state["step"] % cfg["training"]["resume_interval"] == 0:
                    checkpoint()
                if state["step"] % 100 == 0:
                    log.flush()
                    print(f"step={state['step']} loss={metrics['loss']:.5f} "
                          f"update_s={metrics['update_seconds']:.3f} wait_s={wait_seconds:.3f}", flush=True)
        if state["status"] == "completed":
            export_w0(run, state, identity)
        return state
    except BaseException:
        write_json(run / "failure.json", {"step": state["step"], "traceback": traceback.format_exc(),
                                         "last_complete_checkpoint": read_json(run / "latest.json")
                                         if (run / "latest.json").exists() else None})
        raise
    finally:
        for sig, handler in old_handlers.items():
            signal.signal(sig, handler)
