"""Verify saved predictions, split identities and reported metrics; no model calls."""
from pathlib import Path
from collections import defaultdict
from statistics import mean
import math
import time

import numpy as np
from sklearn.metrics import log_loss, roc_auc_score
from nanopretrain.common import file_hash, read_json, write_json

root = Path(__file__).resolve().parents[3]
run = root / "runs/pretrain-42-finite"
output = run / "final-evaluation"
started = time.perf_counter()
summary = read_json(output / "real38_summary.json")
W0 = read_json(run / "W0.json")
assert read_json(output / "identity.json")["W0_sha256"] == file_hash(run / "W0.pt") == W0["sha256"]
test = read_json(output / "synthetic_test.json")
test_manifest = read_json(root / "DataSet/pretraining/test/manifest.json")
assert test["data_identity"] == test_manifest["identity"]
assert test["table_sha256"] == [table["table_sha256"] for table in test_manifest["tables"]]
assert len(test["table_sha256"]) == 1000
for metric, values in (("ce10", "table_ce10"), ("ce_actual_classes", "table_ce_actual_classes"),
                       ("accuracy", "table_accuracy")):
    assert np.isfinite(test[values]).all()
    assert abs(mean(test[values]) - test[metric]) < 1e-12
suite = read_json(root / "DataSet/real38/manifest.json")
assert suite["complete"] and len(suite["tasks"]) == 38
task_scores, metric_scores = {}, defaultdict(list)
fold_count, query_count = 0, 0
max_metric_difference = 0.0
outside_training_features = []
for task in suite["tasks"]:
    task_dir = root / "DataSet/real38" / str(task["task_id"])
    manifest = read_json(task_dir / "manifest.json")
    assert file_hash(task_dir / "manifest.json") == task["manifest_sha256"]
    y = np.load(task_dir / "y.npy", allow_pickle=False)
    repeat_scores = defaultdict(list)
    metric = "roc_auc" if manifest["classes"] == 2 else "log_loss"
    if manifest["features"] > 100:
        outside_training_features.append({"task_id": task["task_id"], "name": manifest["name"],
                                          "features": manifest["features"]})
    for split in manifest["splits"]:
        name = Path(split["file"]).stem
        target = output / "real38" / str(task["task_id"])
        record = read_json(target / f"{name}.json")
        prediction = target / f"{name}-predictions.npz"
        assert file_hash(prediction) == record["predictions_sha256"]
        assert file_hash(task_dir / split["file"]) == record["split_sha256"] == split["sha256"]
        with np.load(task_dir / split["file"], allow_pickle=False) as indices:
            context, query = indices["context"], indices["query"]
        assert not np.intersect1d(context, query).size
        assert len(context) == record["context_rows"] <= 1000
        assert len(query) == record["query_rows"]
        assert record["features"] == manifest["features"]
        assert record["metric"] == metric
        with np.load(prediction, allow_pickle=False) as saved:
            assert np.array_equal(saved["row_ids"], query)
            assert np.array_equal(saved["y_true"], y[query])
            probabilities = saved["probabilities"]
        assert probabilities.shape == (len(query), manifest["classes"])
        assert np.isfinite(probabilities).all()
        assert ((probabilities >= 0) & (probabilities <= 1)).all()
        assert np.allclose(probabilities.sum(axis=1), 1, atol=1e-12, rtol=0)
        score = (roc_auc_score(y[query], probabilities[:, 1]) if metric == "roc_auc"
                 else log_loss(y[query], probabilities, labels=np.arange(manifest["classes"])))
        difference = abs(float(score) - record["score"])
        assert difference < 1e-12
        max_metric_difference = max(max_metric_difference, difference)
        repeat_scores[split["repeat"]].append(float(score))
        fold_count += 1
        query_count += len(query)
    task_score = mean(mean(scores) for scores in repeat_scores.values())
    task_scores[task["task_id"]] = task_score
    metric_scores[metric].append(task_score)
assert fold_count == summary["fold_evaluations"] == 594
assert len(summary["per_task"]) == 38
for row in summary["per_task"]:
    assert math.isclose(task_scores[row["task_id"]], row["score"], rel_tol=0, abs_tol=1e-12)
for metric, scores in metric_scores.items():
    assert math.isclose(mean(scores), summary["macro_means"][metric], rel_tol=0, abs_tol=1e-12)
audit = {"W0_sha256": W0["sha256"], "synthetic_test_tables": 1000,
         "tasks": len(task_scores), "folds": fold_count, "query_predictions": query_count,
         "task_counts": {metric: len(scores) for metric, scores in metric_scores.items()},
         "all_prediction_hashes_verified": True, "all_query_rows_and_features_preserved": True,
         "context_query_disjoint": True, "probabilities_finite_and_normalized": True,
         "metrics_recomputed_from_saved_predictions": True,
         "max_metric_difference": max_metric_difference, "macro_means": summary["macro_means"],
         "outside_training_feature_range": outside_training_features,
         "audit_seconds": time.perf_counter() - started}
write_json(output / "evaluation-audit.json", audit)
print(audit)
