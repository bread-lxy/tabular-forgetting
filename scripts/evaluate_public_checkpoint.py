"""Evaluate the public six-layer checkpoint; reuse saved W0 test results."""
from __future__ import annotations

import argparse
import ast
import csv
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from nanopretrain.common import (configure_torch, digest, file_hash, load_config, read_json,
                                runtime_info, write_json)
from nanopretrain.evaluation import evaluate_real_model
from nanopretrain.model import predict_logits
from nanopretrain.real_data import ContextPreprocessor, verify_real_task
from nanopretrain.vendor.nanotabpfn.model import NanoTabPFNModel
import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

PUBLIC_SHA256 = "0458de6d75f3e02c72735e6e61d4cd9a0141041a4d09ce2f7a695b2d8d6eb0fc"
BASELINE_RUN = ROOT / "runs/pretrain-42-finite"


def read_table(path):
    with np.load(path, allow_pickle=False) as data:
        return {"X": data["X"], "y": data["y"],
                "context_rows": int(data["context_rows"]),
                "metadata": json.loads(str(data["metadata"]))}


def function_ast(source, name):
    return ast.dump(next(node for node in ast.parse(source).body
                         if isinstance(node, ast.FunctionDef) and node.name == name),
                    include_attributes=False)


def verify_original_prediction_code():
    """Require the same official model and prediction function as saved W0."""
    source_manifest = read_json(BASELINE_RUN / "source_manifest.json")
    vendor = "src/nanopretrain/vendor/nanotabpfn/model.py"
    if file_hash(ROOT / vendor) != source_manifest[vendor]:
        raise ValueError("Official model differs from the original W0 evaluation")
    with tarfile.open(BASELINE_RUN / "source.tar.gz", "r:gz") as archive:
        member = next(m for m in archive.getmembers()
                      if m.name.endswith("src/nanopretrain/model.py"))
        original = archive.extractfile(member).read().decode("utf-8")
    current = (ROOT / "src/nanopretrain/model.py").read_text(encoding="utf-8")
    if function_ast(original, "predict_logits") != function_ast(current, "predict_logits"):
        raise ValueError("Prediction function differs from saved W0")


def evaluate_one(model, table):
    c, y = table["context_rows"], table["y"]
    # Query labels are used only for scoring, after model prediction.
    logits = predict_logits(model, table["X"], y[:c], "cuda")
    target = torch.as_tensor(y[c:], dtype=torch.long)
    classes = torch.as_tensor(np.unique(y), dtype=torch.long)
    restricted = logits[:, classes]
    encoded = torch.searchsorted(classes, target)
    metrics = {"ce10": float(F.cross_entropy(logits, target)),
               "ce_actual_classes": float(F.cross_entropy(restricted, encoded)),
               "accuracy": float((restricted.argmax(1) == encoded).float().mean())}
    if not all(np.isfinite(v) for v in metrics.values()):
        raise FloatingPointError("Non-finite evaluation metric")
    return logits.numpy(), metrics


def preflight_real(model, cfg):
    """Exercise the full feature count and original query batch on public weights."""
    directory = ROOT / "DataSet/real38/363620"
    manifest = verify_real_task(directory, cfg)
    X = pd.read_parquet(directory / "X.parquet")
    y = np.load(directory / "y.npy", allow_pickle=False)
    with np.load(directory / manifest["splits"][0]["file"], allow_pickle=False) as data:
        context, query = data["context"], data["query"][:128]
    preprocessing = ContextPreprocessor(manifest["categorical"]).fit(X.iloc[context])
    features = np.concatenate([preprocessing.transform(X.iloc[context]),
                               preprocessing.transform(X.iloc[query])])
    started = time.perf_counter()
    logits = predict_logits(model, features, y[context], "cuda", query_batch_size=128)
    return {"task_id": 363620, "features": features.shape[1],
            "context_rows": len(context), "query_rows": len(query),
            "all_finite": bool(torch.isfinite(logits).all()),
            "seconds": time.perf_counter() - started}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--preflight", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.output.exists() and not args.resume:
        raise FileExistsError("Use a new output directory; original results are never overwritten")
    if file_hash(args.checkpoint) != PUBLIC_SHA256:
        raise ValueError("Public checkpoint identity mismatch")
    if torch.__version__ != "2.9.1+cu126" or np.__version__ != "2.3.5":
        raise ValueError("Use the pinned CUDA inference environment")
    verify_original_prediction_code()
    cfg = load_config(ROOT / "configs/pretrain.yaml")
    baseline_file = BASELINE_RUN / "final-evaluation/synthetic_test.json"
    protected = [baseline_file, BASELINE_RUN / "W0.json", args.checkpoint]
    original_hashes = {str(p.resolve()): file_hash(p) for p in protected}
    baseline = read_json(baseline_file)
    data_root = ROOT / "DataSet/pretraining/test"
    manifest = read_json(data_root / "manifest.json")
    expected_identity = digest({k: manifest[k] for k in ("stream", "data_identity", "tables")})
    if (manifest["identity"] != expected_identity
            or baseline["data_identity"] != expected_identity
            or manifest["stream"] != "test" or manifest["count"] != 1000
            or [t["task_id"] for t in manifest["tables"]] != list(range(1000))):
        raise ValueError("Baseline and test dataset identity mismatch")
    tables = []
    for item, expected in zip(manifest["tables"], baseline["table_sha256"], strict=True):
        path = data_root / item["file"]
        if file_hash(path) != item["file_sha256"] or item["table_sha256"] != expected:
            raise ValueError(f"Test table checksum mismatch: {path}")
        table = read_table(path)
        if table["metadata"]["sha256"] != expected:
            raise ValueError("Stored table identity mismatch")
        tables.append(table)

    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "predictions").mkdir(exist_ok=True)
    configure_torch()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available")
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    if checkpoint["architecture"] != cfg["model"]:
        raise ValueError("Public checkpoint architecture differs from the confirmed model")
    if any(g.get("train_mode") is not False for g in checkpoint["optimizer"]["param_groups"]):
        raise ValueError("Public checkpoint must contain evaluation-state weights")
    # Construct the unmodified official model, exactly as in original W0 evaluation.
    model = NanoTabPFNModel(**checkpoint["architecture"])
    model.load_state_dict(checkpoint["model"], strict=True)
    model = model.float().eval().to("cuda")
    selected = list(range(1000))
    if args.preflight:
        cost = [t["X"].shape[0] * t["X"].shape[1]
                * (t["X"].shape[1] + t["context_rows"]) for t in tables]
        selected = sorted(set([int(np.argmax(cost)), *range(0, 1000, 100)]))
    identity = {"public_checkpoint_sha256": PUBLIC_SHA256,
                "W0_results_sha256": original_hashes[str(baseline_file.resolve())],
                "data_identity": expected_identity, "architecture": checkpoint["architecture"],
                "normalization": "original_official_no_constant_fix_matching_saved_W0",
                "precision": "fp32", "synthetic_query_batch_size": None,
                "real_query_batch_size": 128, "real_protocol": cfg["real_evaluation"],
                "table_ids": selected, "preflight": args.preflight,
                "W0_inference_performed": False,
                "git_commit": (read_json(ROOT / "deployment.json")["git_commit"]
                               if (ROOT / "deployment.json").exists() else
                               subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip())}
    identity_path = args.output / "identity.json"
    if identity_path.exists() and read_json(identity_path) != identity:
        raise ValueError("Existing evaluation uses different weights, data, or conditions")
    if args.resume and not identity_path.exists():
        raise ValueError("Cannot resume a directory without a verified identity")
    write_json(args.output / "identity.json", identity)
    write_json(args.output / "environment.json", runtime_info())
    source_paths = [Path(__file__).resolve(), ROOT / "src/nanopretrain/__init__.py",
                    ROOT / "src/nanopretrain/common.py", ROOT / "src/nanopretrain/model.py",
                    ROOT / "src/nanopretrain/vendor/nanotabpfn/model.py",
                    ROOT / "src/nanopretrain/evaluation.py", ROOT / "src/nanopretrain/real_data.py",
                    ROOT / "configs/pretrain.yaml", ROOT / "configs/real38.json",
                    ROOT / "environment/requirements-inference-linux.lock"]
    source_manifest = {str(p.relative_to(ROOT)): file_hash(p) for p in source_paths}
    if args.resume and read_json(args.output / "source_manifest.json") != source_manifest:
        raise ValueError("Prediction source changed; use a new output directory")
    write_json(args.output / "source_manifest.json", source_manifest)
    with tarfile.open(args.output / "source.tar.gz", "w:gz") as archive:
        for path in source_paths:
            archive.add(path, arcname=str(path.relative_to(ROOT)))
    shutil.copy2(args.checkpoint, args.output / "public-checkpoint.pth")
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    rows = []
    try:
        progress_file = args.output / "progress.jsonl"
        if args.resume and progress_file.exists():
            with progress_file.open(encoding="utf-8") as saved:
                rows = [json.loads(line) for line in saved if line.strip()]
            if [r["table_id"] for r in rows] != selected[:len(rows)]:
                raise ValueError("Saved synthetic evaluation is not an ordered prefix")
            for row in rows:
                path = args.output / "predictions" / f"{row['table_id']:08d}.npz"
                if file_hash(path) != row["predictions_sha256"]:
                    raise ValueError("Saved synthetic prediction checksum mismatch")
        with progress_file.open("a" if args.resume else "w", encoding="utf-8") as progress:
            for i in selected[len(rows):]:
                table = tables[i]
                before = time.perf_counter()
                logits, metrics = evaluate_one(model, table)
                row = {"table_id": i, "branch": table["metadata"]["branch"],
                       "is_causal": table["metadata"]["is_causal"],
                       "actual_classes": table["metadata"]["actual_classes"],
                       "actual_features": table["X"].shape[1],
                       "context_rows": table["context_rows"],
                       "seconds": time.perf_counter() - before, **metrics}
                for key in metrics:
                    row["W0_" + key] = baseline["table_" + key][i]
                np.savez_compressed(args.output / "predictions" / f"{i:08d}.npz",
                                    logits=logits, y_true=table["y"][table["context_rows"]:])
                row["predictions_sha256"] = file_hash(args.output / "predictions" / f"{i:08d}.npz")
                rows.append(row)
                progress.write(json.dumps(row) + "\n")
                progress.flush()
                elapsed = time.perf_counter() - start
                if len(rows) % 50 == 0 or args.preflight:
                    print(f"tables={len(rows)}/{len(selected)} elapsed={elapsed:.1f}s "
                          f"peak={torch.cuda.max_memory_allocated()/2**30:.3f}GiB", flush=True)
        seconds = time.perf_counter() - start
        comparison = {}
        for metric in ("ce10", "ce_actual_classes", "accuracy"):
            public = np.array([r[metric] for r in rows])
            w0 = np.array([r["W0_" + metric] for r in rows])
            difference = public - w0
            comparison[metric] = {"public": float(public.mean()), "W0_saved": float(w0.mean()),
                                  "public_minus_W0": float(difference.mean()),
                                  "paired_difference_standard_error": float(difference.std(ddof=1) / np.sqrt(len(rows)))}
        with (args.output / "tables.csv").open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        unchanged = all(file_hash(Path(p)) == h for p, h in original_hashes.items())
        if not unchanged:
            raise ValueError("A protected input changed during evaluation")
        synthetic = {"tables": len(rows), "seconds_this_invocation": seconds,
                     "comparison": comparison, "data_identity": expected_identity,
                     "table_sha256": [baseline["table_sha256"][i] for i in selected]}
        write_json(args.output / "synthetic_comparison.json", synthetic)
        if args.preflight:
            real_result = preflight_real(model, cfg)
        else:
            real_result = evaluate_real_model(cfg, model, ROOT / "DataSet/real38",
                                              args.output / "real-evaluation", "cuda")
        unchanged = all(file_hash(Path(p)) == h for p, h in original_hashes.items())
        if not unchanged:
            raise ValueError("A protected input changed during real evaluation")
        summary = {"status": "preflight_complete" if args.preflight else "completed",
                   "tables": len(rows), "seconds_this_invocation": time.perf_counter() - start,
                   "synthetic_comparison": comparison, "real_evaluation": real_result,
                   "peak_allocated_GiB": torch.cuda.max_memory_allocated() / 2**30,
                   "peak_reserved_GiB": torch.cuda.max_memory_reserved() / 2**30,
                   "protected_inputs_unchanged": unchanged, "input_sha256": original_hashes}
        write_json(args.output / "summary.json", summary)
        print(json.dumps(summary, indent=2), flush=True)
    except BaseException as exc:
        write_json(args.output / "failure.json", {"error": type(exc).__name__, "message": str(exc),
                                                  "completed_tables": len(rows),
                                                  "seconds": time.perf_counter() - start})
        raise


if __name__ == "__main__":
    main()
