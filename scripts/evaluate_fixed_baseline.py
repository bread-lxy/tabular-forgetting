"""Evaluate the existing W0 with the installed normalization and fixed datasets."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
from pathlib import Path
import shutil
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import torch
from torch.nn import functional as F

from nanopretrain.common import (capture_code, code_identity, digest, file_hash,
                                load_config, read_json, runtime_info, write_json)
from nanopretrain.data import FixedTables
from nanopretrain.evaluation import evaluate_real_model, prediction_code_identity
from nanopretrain.model import make_model, predict_logits
from nanopretrain.training import load_inference


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    output = args.output.resolve()
    run = ROOT / "runs/pretrain-42-finite"
    cfg = load_config(run / "config.yaml")
    record = read_json(run / "W0.json")
    checkpoint_hash = file_hash(run / "W0.pt")
    if checkpoint_hash != record["sha256"] or digest(cfg) != record["identity"]["config"]:
        raise ValueError("W0 or configuration identity mismatch")
    if read_json(run / "status.json")["status"] != "completed" or record["identity"]["preflight"]:
        raise ValueError("A completed formal W0 is required")
    if output.exists() and not args.resume:
        raise FileExistsError("Use a new output directory or explicitly resume this evaluation")
    tables = FixedTables(ROOT / "DataSet/pretraining/test", cfg, "test", 1000)
    original = read_json(run / "final-evaluation/synthetic_test.json")
    if tables.manifest["identity"] != original["data_identity"]:
        raise ValueError("The fixed test dataset differs from the original W0 evaluation")
    identity = {
        "W0_sha256": checkpoint_hash, "config": digest(cfg),
        "prediction_code": prediction_code_identity(), "source": digest(code_identity()),
        "synthetic_data": tables.manifest["identity"],
        "real_manifest_sha256": file_hash(ROOT / "DataSet/real38/manifest.json"),
        "normalization": "exact_constant_context_statistics",
        "precision": "fp32", "query_batch_size": cfg["real_evaluation"]["query_batch_size"],
    }
    if args.resume and (not (output / "identity.json").exists()
                        or read_json(output / "identity.json") != identity):
        raise ValueError("Resume weights, data, configuration or source changed")
    if not torch.cuda.is_available():
        raise RuntimeError("This evaluation requires the authorized remote CUDA environment")
    output.mkdir(parents=True, exist_ok=True)
    if not args.resume:
        write_json(output / "identity.json", identity)
        capture_code(output)
        shutil.copy2(run / "config.yaml", output / "config.yaml")
        shutil.copy2(run / "W0.json", output / "W0.json")
        write_json(output / "environment.json", runtime_info())
        write_json(output / "launch.json", {"started_at": datetime.now(timezone.utc).isoformat(),
                   "command": sys.argv, "training_updates": 0})
    started = time.perf_counter()
    write_json(output / "status.json", {"status": "running", "training_updates": 0})
    try:
        model = make_model(cfg, "cuda")
        payload = load_inference(model, run / "W0.pt")
        if payload["model_config"] != cfg["model"]:
            raise ValueError("W0 architecture differs from the recorded configuration")
        if not all(torch.isfinite(p).all() for p in model.parameters()):
            raise FloatingPointError("Non-finite W0 parameters")
        torch.cuda.reset_peak_memory_stats()
        predictions = output / "synthetic-predictions"
        predictions.mkdir(exist_ok=True)
        rows = []
        for i, table in enumerate(tables):
            row_path = predictions / f"{i:08d}.json"
            prediction_path = predictions / f"{i:08d}.npz"
            if row_path.exists():
                row = read_json(row_path)
                if (row["table_sha256"] != table["metadata"]["sha256"]
                        or row["predictions_sha256"] != file_hash(prediction_path)):
                    raise ValueError("Saved synthetic prediction identity mismatch")
            else:
                c, y = table["context_rows"], table["y"]
                logits = predict_logits(model, table["X"], y[:c], "cuda")
                target = torch.as_tensor(y[c:], dtype=torch.long)
                classes = torch.as_tensor(np.unique(y), dtype=torch.long)
                restricted = logits[:, classes]
                encoded = torch.searchsorted(classes, target)
                row = {"table_id": i, "table_sha256": table["metadata"]["sha256"],
                       "ce10": float(F.cross_entropy(logits, target)),
                       "ce_actual_classes": float(F.cross_entropy(restricted, encoded)),
                       "accuracy": float((restricted.argmax(1) == encoded).float().mean())}
                np.savez_compressed(prediction_path, logits=logits.numpy(), y_true=y[c:])
                row["predictions_sha256"] = file_hash(prediction_path)
                write_json(row_path, row)
            rows.append(row)
            if (i + 1) % 100 == 0:
                print(f"synthetic_tables={i + 1}/1000 elapsed={time.perf_counter()-started:.1f}s", flush=True)
        synthetic = {"data_identity": tables.manifest["identity"],
                     "table_sha256": [row["table_sha256"] for row in rows]}
        for metric in ("ce10", "ce_actual_classes", "accuracy"):
            values = [row[metric] for row in rows]
            synthetic[metric] = float(np.mean(values))
            synthetic["table_" + metric] = values
        write_json(output / "synthetic_test.json", synthetic)
        real = evaluate_real_model(cfg, model, ROOT / "DataSet/real38", output, "cuda")
        if file_hash(run / "W0.pt") != checkpoint_hash:
            raise ValueError("The input W0 file changed during evaluation")
        summary = {"status": "completed", "training_updates": 0,
                   "W0_sha256": checkpoint_hash, "W0_file_unchanged": True,
                   "synthetic_tables": len(rows), "real_folds": real["fold_evaluations"],
                   "synthetic_metrics": {k: synthetic[k] for k in ("ce10", "ce_actual_classes", "accuracy")},
                   "real_macro_means": real["macro_means"],
                   "seconds_this_invocation": time.perf_counter() - started,
                   "peak_allocated_GiB": torch.cuda.max_memory_allocated() / 2**30,
                   "peak_reserved_GiB": torch.cuda.max_memory_reserved() / 2**30,
                   "completed_at": datetime.now(timezone.utc).isoformat()}
        write_json(output / "summary.json", summary)
        write_json(output / "status.json", summary)
        print(summary, flush=True)
    except BaseException:
        write_json(output / "status.json", {"status": "failed", "traceback": traceback.format_exc(),
                   "seconds_this_invocation": time.perf_counter() - started, "training_updates": 0})
        raise


if __name__ == "__main__":
    main()
