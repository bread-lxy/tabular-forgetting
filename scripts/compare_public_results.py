"""Compare saved predictions only; this script never loads model weights."""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.special import logsumexp
from sklearn.metrics import log_loss, roc_auc_score


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha256(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def metrics(y, probabilities):
    classes = probabilities.shape[1]
    predicted = probabilities.argmax(axis=1)
    recall = [float(np.mean(predicted[y == label] == label)) for label in range(classes)]
    result = {"log_loss": float(log_loss(y, probabilities, labels=np.arange(classes))),
              "accuracy": float(np.mean(y == predicted)),
              "balanced_accuracy": float(np.mean(recall)), "class_recall": recall}
    if classes == 2:
        result["roc_auc"] = float(roc_auc_score(y, probabilities[:, 1]))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--public", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, default=Path("runs/pretrain-42-finite/final-evaluation"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if read_json(args.public / "summary.json")["status"] != "completed":
        raise ValueError("A complete public-checkpoint evaluation is required")
    args.output.mkdir(parents=True, exist_ok=True)
    tasks = pd.read_csv(args.baseline / "real38_tasks.csv")
    rows, recall_rows, identities, probability_rows = [], [], [], []
    query_rows_checked = 0
    maximum_primary_metric_difference = 0.0
    for task in tasks.to_dict(orient="records"):
        task_id = task["task_id"]
        baseline_dir = args.baseline / "real38" / str(task_id)
        public_dir = args.public / "real-evaluation/real38" / str(task_id)
        baseline_files = sorted(baseline_dir.glob("repeat-*-fold-*.json"))
        public_files = sorted(public_dir.glob("repeat-*-fold-*.json"))
        if [p.name for p in baseline_files] != [p.name for p in public_files]:
            raise ValueError(f"Fold coverage differs for task {task_id}")
        for baseline_file, public_file in zip(baseline_files, public_files, strict=True):
            w0_record, public_record = read_json(baseline_file), read_json(public_file)
            for key in ("task_id", "repeat", "fold", "split_sha256", "context_rows",
                        "query_rows", "features", "preprocessing"):
                if w0_record[key] != public_record[key]:
                    raise ValueError(f"Evaluation condition differs: {task_id}/{baseline_file.name}/{key}")
            predictions = {}
            for label, file, record in (("W0", baseline_file, w0_record),
                                        ("public", public_file, public_record)):
                prediction_path = file.with_name(file.stem + "-predictions.npz")
                if sha256(prediction_path) != record["predictions_sha256"]:
                    raise ValueError(f"Saved prediction checksum mismatch: {prediction_path}")
                with np.load(prediction_path, allow_pickle=False) as data:
                    predictions[label] = {key: data[key] for key in ("row_ids", "y_true", "probabilities")}
                p = predictions[label]["probabilities"]
                if (p.shape != (record["query_rows"], task["classes"])
                        or not np.isfinite(p).all() or np.any(p < 0)
                        or not np.allclose(p.sum(axis=1), 1, rtol=0, atol=1e-12)):
                    raise ValueError("Invalid saved class probabilities")
                result = metrics(predictions[label]["y_true"], p)
                difference = abs(result[record["metric"]] - record["score"])
                maximum_primary_metric_difference = max(maximum_primary_metric_difference, difference)
                if difference > 1e-12:
                    raise ValueError("Recomputed primary metric differs from its saved result")
                base = {"model": label, "task_id": task_id, "name": task["name"],
                        "classes": task["classes"], "repeat": record["repeat"], "fold": record["fold"]}
                if task["classes"] == 2:
                    probability_rows.append({**base,
                        "positive_fraction": float(predictions[label]["y_true"].mean()),
                        "predicted_positive_fraction": float((p.argmax(axis=1) == 1).mean()),
                        "positive_probability_min": float(p[:, 1].min()),
                        "positive_probability_median": float(np.median(p[:, 1])),
                        "positive_probability_max": float(p[:, 1].max())})
                recall_rows.extend({**base, "class_id": c, "recall": value}
                                   for c, value in enumerate(result.pop("class_recall")))
                rows.append({**base, **result})
            for key in ("row_ids", "y_true"):
                if not np.array_equal(predictions["W0"][key], predictions["public"][key]):
                    raise ValueError(f"Query order or labels differ: {task_id}/{baseline_file.name}")
            identities.append({"task_id": task_id, "fold_file": baseline_file.name,
                               "split_sha256": w0_record["split_sha256"],
                               "W0_predictions_sha256": w0_record["predictions_sha256"],
                               "public_predictions_sha256": public_record["predictions_sha256"]})
            query_rows_checked += w0_record["query_rows"]
    if len(identities) != 594 or len(tasks) != 38:
        raise ValueError("The confirmed full 38-task evaluation is incomplete")
    frame = pd.DataFrame(rows)
    columns = ["roc_auc", "log_loss", "accuracy", "balanced_accuracy"]
    repeat = frame.groupby(["model", "task_id", "repeat"])[columns].mean().reset_index()
    scores = repeat.groupby(["model", "task_id"])[columns].mean().reset_index()
    task_meta = tasks[["task_id", "name", "classes", "rows", "features", "score"]]
    comparison = task_meta.merge(scores[scores.model == "W0"].drop(columns="model"), on="task_id")
    comparison = comparison.rename(columns={k: "W0_" + k for k in columns})
    comparison = comparison.merge(scores[scores.model == "public"].drop(columns="model"), on="task_id")
    comparison = comparison.rename(columns={k: "public_" + k for k in columns})
    for key in columns:
        comparison["W0_minus_public_" + key] = comparison["W0_" + key] - comparison["public_" + key]
    comparison["primary_W0_advantage"] = np.where(comparison.classes == 2,
        comparison.W0_minus_public_roc_auc, -comparison.W0_minus_public_log_loss)
    issue_source = Path(__file__).resolve().parents[1] / "runs/bioresponse-audit-20261127/summary.json"
    issue_records = read_json(issue_source)["affected"]
    issue_keys = {(r["task_id"], r["repeat"], r["fold"]) for r in issue_records}
    issue_tasks = {r["task_id"] for r in issue_records}
    diagnostic = frame[frame.task_id.isin(issue_tasks)].copy()
    diagnostic["known_numerical_issue"] = [(r.task_id, r.repeat, r.fold) in issue_keys
                                           for r in diagnostic.itertuples()]
    diagnostic_groups = diagnostic.groupby(["task_id", "model", "known_numerical_issue"])
    diagnostic_means = diagnostic_groups[columns].mean()
    diagnostic_means["fold_count"] = diagnostic_groups.size()
    diagnostic_means.to_csv(args.output / "known_issue_fold_comparison.csv")
    expected_primary = np.where(comparison.classes == 2, comparison.W0_roc_auc, comparison.W0_log_loss)
    if not np.allclose(expected_primary, comparison.score, rtol=0, atol=1e-12):
        raise ValueError("Reused W0 task aggregation differs from its recorded scores")
    frame.to_csv(args.output / "fold_metrics.csv", index=False)
    pd.DataFrame(probability_rows).to_csv(args.output / "binary_probability_diagnostics.csv", index=False)
    comparison.to_csv(args.output / "task_comparison.csv", index=False)
    recalls = pd.DataFrame(recall_rows)
    recalls.to_csv(args.output / "fold_class_recall.csv", index=False)
    recalls.groupby(["model", "task_id", "class_id", "repeat"])["recall"].mean().groupby(
        level=["model", "task_id", "class_id"]).mean().to_csv(args.output / "task_class_recall.csv")
    groups = {}
    for label, subset in (("binary", comparison[comparison.classes == 2]),
                          ("multiclass", comparison[comparison.classes > 2])):
        keys = columns if label == "binary" else columns[1:]
        advantage = subset.primary_W0_advantage
        groups[label] = {"tasks": len(subset), "W0_wins": int((advantage > 1e-8).sum()),
                         "public_wins": int((advantage < -1e-8).sum()),
                         "ties": int((abs(advantage) <= 1e-8).sum()),
                         "W0": {k: float(subset["W0_" + k].mean()) for k in keys},
                         "public": {k: float(subset["public_" + k].mean()) for k in keys}}
    synthetic = pd.read_csv(args.public / "tables.csv")
    if len(synthetic) != 1000:
        raise ValueError("Full synthetic evaluation is required")
    synthetic_metric_difference = 0.0
    test_root = Path(__file__).resolve().parents[1] / "DataSet/pretraining/test"
    for row in synthetic.to_dict(orient="records"):
        name = f"{row['table_id']:08d}.npz"
        path = args.public / "predictions" / name
        if sha256(path) != row["predictions_sha256"]:
            raise ValueError("Synthetic prediction checksum mismatch")
        with np.load(path, allow_pickle=False) as data:
            logits, target = data["logits"].astype(np.float64), data["y_true"]
        with np.load(test_root / name, allow_pickle=False) as original:
            c, y = int(original["context_rows"]), original["y"]
        if not np.array_equal(target, y[c:]) or logits.shape != (len(target), 10):
            raise ValueError("Synthetic query labels or output shape differ")
        classes = np.unique(y)
        restricted = logits[:, classes]
        ce = float(np.mean(logsumexp(logits, axis=1) - logits[np.arange(len(target)), target]))
        ce_actual = float(np.mean(logsumexp(restricted, axis=1) - logits[np.arange(len(target)), target]))
        accuracy = float(np.mean(classes[restricted.argmax(axis=1)] == target))
        error = max(abs(ce-row["ce10"]), abs(ce_actual-row["ce_actual_classes"]),
                    abs(accuracy-row["accuracy"]))
        synthetic_metric_difference = max(synthetic_metric_difference, error)
        if error > 1e-5:
            raise ValueError("Saved synthetic metrics disagree with stored logits")
    synthetic["mechanism"] = np.where(synthetic.branch == "tree_scm", "tree",
                                      np.where(synthetic.is_causal, "mlp_causal", "mlp_noncausal"))
    synthetic["class_group"] = np.where(synthetic.actual_classes == 2, "2",
                                        np.where(synthetic.actual_classes <= 4, "3-4", "5-10"))
    synthetic_groups = []
    for column in ("mechanism", "class_group"):
        for value, group in synthetic.groupby(column):
            delta = group.ce10 - group.W0_ce10
            synthetic_groups.append({"group": column, "value": value, "tables": len(group),
                "public_ce10": float(group.ce10.mean()), "W0_ce10": float(group.W0_ce10.mean()),
                "public_accuracy": float(group.accuracy.mean()), "W0_accuracy": float(group.W0_accuracy.mean()),
                "public_minus_W0_ce10": float(delta.mean()),
                "paired_ce_difference_se": float(delta.std(ddof=1)/np.sqrt(len(group)))})
    pd.DataFrame(synthetic_groups).to_csv(args.output / "synthetic_groups.csv", index=False)
    audit = {"folds_checked": len(identities), "tasks_checked": len(tasks),
             "query_rows_checked": query_rows_checked,
             "contexts_queries_and_preprocessing_match": True,
             "maximum_primary_metric_recalculation_difference": maximum_primary_metric_difference,
             "synthetic_tables_checked": 1000,
             "maximum_synthetic_metric_recalculation_difference": synthetic_metric_difference,
             "W0_inference_performed": False, "prediction_files": identities}
    w0_file = args.baseline.parent / "W0.pt"
    w0_hash = sha256(w0_file)
    if w0_hash != read_json(args.baseline.parent / "W0.json")["sha256"]:
        raise ValueError("Original W0 weight file changed")
    audit.update({"W0_weights_sha256": w0_hash,
                  "analysis_source_sha256": sha256(Path(__file__)),
                  "python": sys.version,
                  "packages": {name: importlib.metadata.version(name)
                               for name in ("numpy", "scipy", "pandas", "scikit-learn")},
                  "public_summary_sha256": sha256(args.public / "summary.json"),
                  "known_issue_list_sha256": sha256(issue_source),
                  "baseline_task_scores_sha256": sha256(args.baseline / "real38_tasks.csv")})
    (args.output / "comparison-audit.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    summary = {"real": groups, "synthetic": read_json(args.public / "synthetic_comparison.json")["comparison"],
               "W0_inference_performed": False, "known_normalization_issue_retained": True}
    diagnostics = {}
    for label, task_id in (("binary", 363683), ("multiclass", 363711)):
        subset = comparison[comparison.classes == 2] if label == "binary" else comparison[comparison.classes > 2]
        other = subset[subset.task_id != task_id]
        selected = subset[subset.task_id == task_id].iloc[0]
        total_difference = float((subset.public_log_loss - subset.W0_log_loss).sum())
        diagnostics[label] = {"task_id": task_id,
            "share_of_summed_public_minus_W0_log_loss": float(
                (selected.public_log_loss - selected.W0_log_loss) / total_difference),
            "other_tasks": len(other), "other_tasks_W0_log_loss": float(other.W0_log_loss.mean()),
            "other_tasks_public_log_loss": float(other.public_log_loss.mean())}
    summary["descriptive_mean_difference_diagnostics"] = diagnostics
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
