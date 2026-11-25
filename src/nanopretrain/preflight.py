from __future__ import annotations

from copy import deepcopy
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
import shutil
import subprocess
import time
import xml.etree.ElementTree as ET

import numpy as np
import torch

from .common import (ROOT, code_identity, digest, load_config, read_json, runtime_info,
                     verify_vendor, write_json)
from .data import prepare_tables
from .model import make_model, make_optimizer, predict_logits, train_update
from .prior import table_stream
from .training import run_training


EXPECTED_PACKAGES = {"torch": "2.9.1+cu126", "numpy": "2.3.5", "scipy": "1.16.3",
                     "scikit-learn": "1.6.1", "xgboost": "3.0.2", "schedulefree": "1.4.1",
                     "pandas": "2.3.3", "openml": "0.15.1", "PyYAML": "6.0.3", "tabicl": "0.1.3"}


def check_environment(cfg, require_cuda=False):
    info = runtime_info()
    verify_vendor()
    model = make_model(cfg)
    info["parameters"] = sum(p.numel() for p in model.parameters())
    info["disk_free_gib"] = shutil.disk_usage(ROOT).free / 2**30
    info["config_identity"] = digest(cfg)
    info["code_identity"] = digest(code_identity())
    info["required_cuda_packages"] = EXPECTED_PACKAGES
    info["package_mismatches"] = {name: {"expected": expected, "actual": info["packages"].get(name)}
                                  for name, expected in EXPECTED_PACKAGES.items()
                                  if info["packages"].get(name) != expected}
    if info["parameters"] != 3717514:
        raise ValueError("Confirmed model parameter count differs")
    if require_cuda:
        if info["package_mismatches"] or not info["python"].startswith("3.12."):
            raise ValueError(f"Deployment versions differ: {info['package_mismatches']}")
        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
            raise ValueError("A BF16-capable CUDA GPU is required")
        # Pinned PyTorch's diagnostic snapshot confirms the allocator actually read the setting.
        settings = torch.cuda.memory._snapshot()["allocator_settings"]
        info["cuda_allocator_expandable_segments"] = settings["expandable_segments"]
        if not settings["expandable_segments"]:
            raise ValueError("The wide FP32 acceptance requires expandable CUDA memory segments")
        if info["cublas_workspace_config"] != ":4096:8" or not torch.are_deterministic_algorithms_enabled():
            raise ValueError("Confirmed CUDA resume acceptance requires deterministic computation")
        info["gpu_memory_gib"] = torch.cuda.get_device_properties(0).total_memory / 2**30
        info["nvidia_smi"] = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"], text=True).strip()
    info["cuda_verified"] = require_cuda
    return info


def numerical_checks(cfg, device):
    """Disposable inputs exercise model boundaries without entering evaluation data."""
    model = make_model(cfg, device)
    optimizer = make_optimizer(model, cfg)
    rng = np.random.default_rng(1291)
    records = []
    for c in (102, 921):
        table = {"X": rng.normal(size=(1024, 100)).astype(np.float32),
                 "y": np.arange(1024, dtype=np.int64) % 10, "context_rows": c}
        if torch.device(device).type == "cuda":
            torch.cuda.reset_peak_memory_stats()
        started = time.perf_counter()
        metrics = train_update(model, optimizer, table, cfg, device)
        records.append({"kind": "training_boundary", "context_rows": c, **metrics,
                        "seconds": time.perf_counter() - started,
                        "peak_bytes": torch.cuda.max_memory_allocated() if device == "cuda" else None})
    assert all(p.dtype == torch.float32 for p in model.parameters())
    assert all(v.dtype == torch.float32 for state in optimizer.state.values()
               for v in state.values() if isinstance(v, torch.Tensor) and v.is_floating_point())
    optimizer.eval()
    model.eval()
    small = rng.normal(size=(128, 20)).astype(np.float32)
    labels = np.arange(64) % 10
    fp32 = predict_logits(model, small, labels, device)
    x = torch.as_tensor(small, device=device).unsqueeze(0)
    y = torch.as_tensor(labels, device=device, dtype=torch.float32).unsqueeze(0)
    with torch.no_grad(), torch.autocast(device_type=torch.device(device).type, dtype=torch.bfloat16):
        bf16 = model((x, y), train_test_split_index=64)[0].float().cpu()
    difference = float((fp32 - bf16).abs().max())
    if difference > 0.1:
        raise ValueError(f"BF16/FP32 logit difference exceeds preflight tolerance: {difference}")
    records.append({"kind": "bf16_vs_fp32", "max_absolute_logit_difference": difference})
    if device == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        wide = rng.normal(size=(1128, 1776)).astype(np.float32)
        context_y = np.arange(1000) % 2
        started = time.perf_counter()
        whole = predict_logits(model, wide, context_y, device, 128)
        split = predict_logits(model, wide, context_y, device, 64)
        torch.testing.assert_close(whole, split, atol=1e-5, rtol=1e-4)
        records.append({"kind": "real_max_features", "features": 1776, "context_rows": 1000,
                        "query_rows": 128, "peak_bytes": torch.cuda.max_memory_allocated(),
                        "seconds": time.perf_counter() - started,
                        "chunk_max_difference": float((whole - split).abs().max())})
    return records


def throughput_check(cfg, directory):
    """Measure the actual ordered CPU-to-GPU pipeline using disposable tables."""
    model = make_model(cfg, "cuda")
    optimizer = make_optimizer(model, cfg)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    records = []
    started = time.perf_counter()
    with table_stream(cfg, "preflight", start=1000, count=64) as tables:
        for task_id in range(1000, 1064):
            waited = time.perf_counter()
            table = next(tables)
            waiting = time.perf_counter() - waited
            update_start = time.perf_counter()
            metrics = train_update(model, optimizer, table, cfg, "cuda")
            records.append({"task_id": task_id, "data_wait_seconds": waiting,
                            "update_seconds": time.perf_counter() - update_start,
                            "table": table["metadata"], **metrics})
    elapsed = time.perf_counter() - started
    write_json(directory / "throughput-tables.json", records)
    updates = np.asarray([r["update_seconds"] for r in records])
    return {"tables": len(records), "workers": cfg["generation"]["workers"],
            "prefetch_tables": cfg["generation"]["prefetch_tables"],
            "wall_seconds_including_worker_startup": elapsed,
            "mean_update_seconds": float(updates.mean()),
            "median_update_seconds": float(np.median(updates)),
            "p90_update_seconds": float(np.quantile(updates, .9)),
            "data_wait_seconds": sum(r["data_wait_seconds"] for r in records),
            "peak_bytes": torch.cuda.max_memory_allocated()}


def run_preflight(cfg, directory, cuda=False):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    report = {"complete": False, "cuda_verified": False, "environment": check_environment(cfg, cuda),
              "config_identity": digest(cfg), "code_identity": digest(code_identity())}
    write_json(directory / "acceptance.json", report)
    # Tests include source integrity, splits, stopping uncertainty, and resumed training.
    import pytest
    test_arguments = [str(ROOT / "tests"), "-m", "not cuda", "-q",
                      f"--junitxml={directory.resolve() / 'tests.xml'}"]
    with (directory / "tests.txt").open("w", encoding="utf-8") as output:
        # Reuse this interpreter; avoid loading another parent copy of PyTorch.
        with redirect_stdout(output), redirect_stderr(output):
            exit_code = pytest.main(test_arguments)
    if exit_code != 0:
        raise RuntimeError(f"Preflight tests failed; see {directory / 'tests.txt'}")
    report["tests"] = ET.parse(directory / "tests.xml").find("testsuite").attrib
    write_json(directory / "acceptance.json", report)
    if cuda:
        report["numerical_checks"] = numerical_checks(cfg, "cuda")
        write_json(directory / "acceptance.json", report)
        # Exercise the real six-layer model and exact 1024-row prior in an independent run.
        smoke = deepcopy(cfg)
        smoke["seed"] = 20261125
        smoke["evaluation"]["validation_tables"] = 4
        smoke["training"]["eval_interval"] = 2
        smoke["training"]["resume_interval"] = 1
        prepare_tables(smoke, directory / "data/validation", "validation", 4)
        run_training(smoke, directory / "training", directory / "data", "cuda", preflight=True, max_updates=2)
        run_training(smoke, directory / "training", directory / "data", "cuda", resume=True,
                     preflight=True, max_updates=4)
        run_training(smoke, directory / "training-continuous", directory / "data", "cuda",
                     preflight=True, max_updates=4)
        saved = []
        for name in ("training", "training-continuous"):
            run = directory / name
            saved.append(torch.load(run / read_json(run / "latest.json")["file"],
                                    map_location="cpu", weights_only=False))
        a, b = saved
        if a["state"] != b["state"]:
            raise ValueError("CUDA resumed and continuous training histories differ")
        if a["optimizer"]["param_groups"] != b["optimizer"]["param_groups"]:
            raise ValueError("CUDA optimizer step and learning rate differ after resume")
        for key in a["model"]:
            torch.testing.assert_close(a["model"][key], b["model"][key], rtol=0, atol=0)
        for index, values in a["optimizer"]["state"].items():
            for key, value in values.items():
                other = b["optimizer"]["state"][index][key]
                if isinstance(value, torch.Tensor):
                    torch.testing.assert_close(value, other, rtol=0, atol=0)
                elif value != other:
                    raise ValueError("CUDA optimizer state differs after resume")
        report["cuda_resume_comparison"] = {"updates": 4, "interruption_after": 2,
                                             "model_and_optimizer_bitwise_equal": True}
        write_json(directory / "acceptance.json", report)
        report["throughput"] = throughput_check(cfg, directory)
    report["complete"] = True
    report["cuda_verified"] = cuda
    write_json(directory / "acceptance.json", report)
    return report


def require_acceptance(cfg, path):
    report = read_json(path)
    if not report["complete"] or not report["cuda_verified"]:
        raise ValueError("Completed new-instance CUDA preflight is required")
    if report["config_identity"] != digest(cfg) or report["code_identity"] != digest(code_identity()):
        raise ValueError("Configuration or code changed after CUDA acceptance")
    current = check_environment(cfg, True)
    for key in ("installed_distributions", "python", "cuda", "gpu", "nvidia_smi", "cuda_allocator_config",
                "cuda_allocator_expandable_segments", "cublas_workspace_config"):
        if report["environment"][key] != current[key]:
            raise ValueError(f"Runtime changed after CUDA acceptance: {key}")
