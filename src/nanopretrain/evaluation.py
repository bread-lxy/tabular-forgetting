from __future__ import annotations

from pathlib import Path
import time

import numpy as np
import pandas as pd
from sklearn.metrics import log_loss, roc_auc_score
import torch

from .common import digest, file_hash, read_json, write_json
from .model import evaluate_tables, make_model, predict_logits
from .real_data import ContextPreprocessor, real_identity, validate_preprocessing_metadata, verify_real_task


def prediction_code_identity():
    base = Path(__file__).parent
    return digest({name: file_hash(base / name) for name in
                   ("evaluation.py", "model.py", "real_data.py", "vendor/nanotabpfn/model.py")})


def evaluate_final(cfg, run_dir, evaluation_root, real_root, output_dir, device="cuda"):
    from .data import FixedTables
    from .training import load_inference

    run, output = Path(run_dir), Path(output_dir)
    if read_json(run / "status.json")["status"] != "completed":
        raise ValueError("Final testing requires completion and a selected W0")
    record = read_json(run / "W0.json")
    if file_hash(run / "W0.pt") != record["sha256"] or record["identity"]["config"] != digest(cfg):
        raise ValueError("W0 identity mismatch")
    if record["identity"]["preflight"]:
        raise ValueError("Disposable preflight weights cannot be evaluated as W0")
    output.mkdir(parents=True, exist_ok=True)
    result_identity = {"W0_sha256": record["sha256"], "config": digest(cfg),
                       "prediction_code": prediction_code_identity()}
    identity_file = output / "identity.json"
    if identity_file.exists() and read_json(identity_file) != result_identity:
        raise ValueError("Existing evaluation uses different weights, configuration, or prediction code; "
                         "use a new output directory")
    write_json(identity_file, result_identity)
    model = make_model(cfg, device)
    load_inference(model, run / "W0.pt")
    if not (output / "synthetic_test.json").exists():
        test = FixedTables(Path(evaluation_root) / "test", cfg, "test", cfg["evaluation"]["test_tables"])
        result = evaluate_tables(model, test, device)
        result["data_identity"] = test.manifest["identity"]
        write_json(output / "synthetic_test.json", result)
    return evaluate_real_model(cfg, model, real_root, output, device)


def evaluate_real_model(cfg, model, real_root, output_dir, device="cuda"):
    """Evaluate an already loaded model with the unchanged fixed real-task protocol.

    The caller must verify the output directory's model/configuration identity
    before resuming existing folds. This function never loads or updates W0.
    """
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    real_root = Path(real_root)
    suite = read_json(real_root / "manifest.json")
    if not suite["complete"] or suite["protocol_identity"] != real_identity(cfg):
        raise ValueError("The complete 38-task dataset must be prepared before final evaluation")
    rows = []
    for task in suite["tasks"]:
        task_dir = real_root / str(task["task_id"])
        if file_hash(task_dir / "manifest.json") != task["manifest_sha256"]:
            raise ValueError("Real suite manifest changed")
        m = verify_real_task(task_dir, cfg)
        X, y = pd.read_parquet(task_dir / "X.parquet"), np.load(task_dir / "y.npy", allow_pickle=False)
        target_dir = output / "real38" / str(m["task_id"])
        target_dir.mkdir(parents=True, exist_ok=True)
        for split in m["splits"]:
            name = Path(split["file"]).stem
            result_path = target_dir / f"{name}.json"
            if result_path.exists():
                result = read_json(result_path)
                validate_preprocessing_metadata(result["preprocessing"])
                if result["split_sha256"] != split["sha256"]:
                    raise ValueError("Existing fold result refers to different rows")
                if file_hash(target_dir / f"{name}-predictions.npz") != result["predictions_sha256"]:
                    raise ValueError("Existing prediction checksum mismatch")
                rows.append(result)
                continue
            started = time.perf_counter()
            with np.load(task_dir / split["file"], allow_pickle=False) as indices:
                context, query = indices["context"], indices["query"]
            preprocessing = ContextPreprocessor(m["categorical"]).fit(X.iloc[context])
            context_X = preprocessing.transform(X.iloc[context])
            # All query rows/columns are retained; only the model call is chunked.
            query_X = preprocessing.transform(X.iloc[query])
            features = np.concatenate([context_X, query_X], axis=0)
            logits = predict_logits(model, features, y[context], device,
                                    cfg["real_evaluation"]["query_batch_size"])
            probabilities = torch.softmax(logits[:, :m["classes"]].double(), dim=-1).numpy()
            metric = "roc_auc" if m["classes"] == 2 else "log_loss"
            score = (roc_auc_score(y[query], probabilities[:, 1]) if metric == "roc_auc"
                     else log_loss(y[query], probabilities, labels=np.arange(m["classes"])))
            prediction_path = target_dir / f"{name}-predictions.npz"
            np.savez_compressed(prediction_path, row_ids=query, y_true=y[query], probabilities=probabilities)
            result = {"task_id": m["task_id"], "repeat": split["repeat"], "fold": split["fold"],
                      "metric": metric, "score": float(score), "split_sha256": split["sha256"],
                      "seconds": time.perf_counter() - started, "context_rows": len(context),
                      "query_rows": len(query), "features": X.shape[1],
                      "predictions_sha256": file_hash(prediction_path),
                      "preprocessing": preprocessing.metadata()}
            write_json(result_path, result)
            rows.append(result)
            print(f"task={m['task_id']} repeat={split['repeat']} fold={split['fold']} {metric}={score:.6f}", flush=True)
    frame = pd.DataFrame([{k: r[k] for k in ("task_id", "repeat", "fold", "metric", "score")} for r in rows])
    repeat_scores = frame.groupby(["metric", "task_id", "repeat"], as_index=False)["score"].mean()
    task_scores = repeat_scores.groupby(["metric", "task_id"], as_index=False)["score"].mean()
    summary = {"fold_evaluations": len(frame), "per_task": task_scores.to_dict(orient="records"),
               "macro_means": task_scores.groupby("metric")["score"].mean().to_dict()}
    write_json(output / "real38_summary.json", summary)
    frame.to_csv(output / "real38_folds.csv", index=False)
    return summary
