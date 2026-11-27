"""Rebuild existing fold metadata and verify frozen inputs/predictions without inference."""
from __future__ import annotations

import argparse
import ast
import hashlib
import importlib.metadata
import json
from pathlib import Path
import shutil
import tarfile

import numpy as np
import pandas as pd
from sklearn.metrics import log_loss, roc_auc_score

from nanopretrain import real_data
from nanopretrain.common import (ROOT, capture_code, digest, file_hash, load_config,
                                read_json, write_json)
from nanopretrain.prior import data_identity, prior_snapshot
from nanopretrain.real_data import (ContextPreprocessor, real_identity,
                                   validate_preprocessing_metadata, verify_real_task)


def array_hash(array):
    a = np.ascontiguousarray(array)
    h = hashlib.sha256(str((a.shape, a.dtype.str)).encode())
    h.update(a.tobytes())
    return h.hexdigest()


def frozen_preprocessor(run):
    # Read the original class from the archived training source. Only class/function
    # definitions execute; no model, data generation or training entry point is called.
    with tarfile.open(run / "source.tar.gz", "r:gz") as archive:
        source = archive.extractfile("src/nanopretrain/real_data.py").read().decode()
    tree = ast.parse(source)
    definitions = [node for node in tree.body if isinstance(node, (ast.ClassDef, ast.FunctionDef))
                   and node.name in {"feature_schema", "ContextPreprocessor"}]
    namespace = vars(real_data).copy()
    exec(compile(ast.Module(body=definitions, type_ignores=[]), "archived_real_data.py", "exec"), namespace)
    return namespace["ContextPreprocessor"]


def prepare(run, data_root, output):
    if output.exists():
        raise ValueError("Repair output already exists; inspect its manifest or use --apply")
    cfg = load_config(run / "config.yaml")
    w0 = read_json(run / "W0.json")
    assert file_hash(run / "W0.pt") == w0["sha256"]
    assert digest(cfg) == w0["identity"]["config"]
    assert prior_snapshot(cfg) == read_json(run / "generator.json")
    suite = read_json(data_root / "manifest.json")
    assert real_identity(cfg) == suite["protocol_identity"]
    old_class = frozen_preprocessor(run)
    output.mkdir(parents=True)
    source_identity = capture_code(output)
    evaluation = run / "final-evaluation"
    protected_paths = [run / name for name in ("W0.pt", "W0.json", "config.yaml", "generator.json",
                                                "source.tar.gz", "source_manifest.json", "revision.json")]
    protected_paths += [p for p in evaluation.iterdir() if p.is_file()]
    protected = {str(p.relative_to(ROOT).as_posix()): file_hash(p) for p in protected_paths}
    records, scores = [], []
    total_queries = 0
    max_metric_difference = 0.
    for task in suite["tasks"]:
        tid = task["task_id"]
        directory = data_root / str(tid)
        assert file_hash(directory / "manifest.json") == task["manifest_sha256"]
        manifest = verify_real_task(directory, cfg)
        frame = pd.read_parquet(directory / "X.parquet")
        target = np.load(directory / "y.npy", allow_pickle=False)
        for split in manifest["splits"]:
            stem = Path(split["file"]).stem
            relative = Path("real38") / str(tid) / f"{stem}.json"
            source = evaluation / relative
            original = read_json(source)
            assert original["split_sha256"] == split["sha256"]
            prediction_path = source.with_name(f"{stem}-predictions.npz")
            prediction_hash = file_hash(prediction_path)
            assert prediction_hash == original["predictions_sha256"]
            with np.load(directory / split["file"], allow_pickle=False) as indices:
                context, query = indices["context"], indices["query"]
            with np.load(prediction_path, allow_pickle=False) as predictions:
                y, probabilities = predictions["y_true"], predictions["probabilities"]
                assert np.array_equal(query, predictions["row_ids"])
                assert np.array_equal(target[query], y)
            assert np.isfinite(probabilities).all() and np.allclose(probabilities.sum(1), 1.)
            score = (roc_auc_score(y, probabilities[:, 1]) if manifest["classes"] == 2
                     else log_loss(y, probabilities, labels=np.arange(manifest["classes"])))
            difference = abs(float(score) - original["score"])
            assert difference < 1e-12
            max_metric_difference = max(max_metric_difference, difference)
            scores.append({k: original[k] for k in ("task_id", "repeat", "fold", "metric", "score")})
            total_queries += len(query)
            old = old_class(manifest["categorical"]).fit(frame.iloc[context])
            new = ContextPreprocessor(manifest["categorical"]).fit(frame.iloc[context])
            metadata = new.metadata()
            validate_preprocessing_metadata(metadata)
            hashes = {}
            for role, rows in (("context", context), ("query", query)):
                previous = old.transform(frame.iloc[rows])
                current = new.transform(frame.iloc[rows])
                assert np.array_equal(previous, current)
                hashes[role] = array_hash(current)
            corrected = dict(original, preprocessing=metadata)
            backup = output / "originals" / relative
            backup.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, backup)
            destination = output / "corrected" / relative
            write_json(destination, corrected)
            saved = read_json(destination)
            assert {k:v for k,v in saved.items() if k != "preprocessing"} == {
                k:v for k,v in original.items() if k != "preprocessing"}
            assert saved["preprocessing"] == metadata
            records.append({"file": relative.as_posix(), "original_sha256": file_hash(source),
                            "corrected_sha256": file_hash(destination),
                            "predictions_file": prediction_path.relative_to(ROOT).as_posix(),
                            "predictions_sha256": prediction_hash,
                            "data_manifest_sha256": task["manifest_sha256"],
                            "split_sha256": split["sha256"], "transformed_input_sha256": hashes})
        print(f"Rebuilt parameters for task {tid}: {len(manifest['splits'])} folds", flush=True)
    score_frame = pd.DataFrame(scores)
    repeat = score_frame.groupby(["metric", "task_id", "repeat"])["score"].mean()
    task_means = repeat.groupby(["metric", "task_id"]).mean()
    macros = task_means.groupby("metric").mean().to_dict()
    stored = read_json(evaluation / "real38_summary.json")
    assert macros == stored["macro_means"]
    assert len(records) == stored["fold_evaluations"] == 594
    manifest = {"schema_version": 1, "status": "prepared", "run": run.relative_to(ROOT).as_posix(),
                "W0_sha256": w0["sha256"], "config_identity": digest(cfg),
                "generator_snapshot_equal": True, "synthetic_data_identity": data_identity(cfg),
                "real_data_identity": real_identity(cfg), "repair_source_identity": source_identity,
                "versions": {name: importlib.metadata.version(name) for name in
                             ("numpy", "pandas", "scikit-learn", "torch")},
                "model_inference_calls": 0, "training_updates": 0, "folds": len(records),
                "query_predictions": total_queries, "max_metric_difference": max_metric_difference,
                "old_and_new_transformed_inputs_equal": True, "macro_means": macros,
                "protected_files": protected, "records": records}
    write_json(output / "manifest.json", manifest)
    return manifest


def apply(output):
    manifest = read_json(output / "manifest.json")
    run = ROOT / manifest["run"]
    # Complete all checks before modifying the canonical JSON records.
    for relative, expected in manifest["protected_files"].items():
        assert file_hash(ROOT / relative) == expected
    for entry in manifest["records"]:
        destination = run / "final-evaluation" / entry["file"]
        assert file_hash(destination) in (entry["original_sha256"], entry["corrected_sha256"])
        assert file_hash(output / "originals" / entry["file"]) == entry["original_sha256"]
        assert file_hash(output / "corrected" / entry["file"]) == entry["corrected_sha256"]
        assert file_hash(ROOT / entry["predictions_file"]) == entry["predictions_sha256"]
    for entry in manifest["records"]:
        destination = run / "final-evaluation" / entry["file"]
        write_json(destination, read_json(output / "corrected" / entry["file"]))
        assert file_hash(destination) == entry["corrected_sha256"]
        assert file_hash(ROOT / entry["predictions_file"]) == entry["predictions_sha256"]
    for relative, expected in manifest["protected_files"].items():
        assert file_hash(ROOT / relative) == expected
    manifest["status"] = "applied_and_verified"
    write_json(output / "manifest.json", manifest)
    summary = {k:v for k,v in manifest.items() if k not in ("records", "protected_files")}
    summary.update(repair_manifest=output.relative_to(ROOT).as_posix()+"/manifest.json",
                   repair_manifest_sha256=file_hash(output / "manifest.json"),
                   all_prediction_files_unchanged=True, all_original_nonpreprocessing_fields_unchanged=True,
                   all_protected_files_unchanged=True, original_records_retained=True)
    write_json(output / "audit.json", summary)
    write_json(run / "final-evaluation/preprocessing-repair.json", summary)
    print(json.dumps(summary, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=ROOT / "runs/pretrain-42-finite")
    parser.add_argument("--data", type=Path, default=ROOT / "DataSet/real38")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--apply", action="store_true", help="Apply a previously prepared, verified repair")
    args = parser.parse_args()
    if args.apply:
        apply(args.output.resolve())
    else:
        prepare(args.run.resolve(), args.data.resolve(), args.output.resolve())
