"""Attach dataset names and dimensions to the already computed task scores."""
from pathlib import Path
import csv
import json

root = Path(__file__).resolve().parents[3]
output = root / "runs/pretrain-42-finite/final-evaluation"
tasks = {task["task_id"]: task for task in json.loads((root / "configs/real38.json").read_text())["tasks"]}
summary = json.loads((output / "real38_summary.json").read_text())
rows = []
for result in summary["per_task"]:
    task = tasks[result["task_id"]]
    rows.append({"task_id": task["task_id"], "name": task["name"], "rows": task["rows"],
                 "features": task["features"], "classes": task["classes"],
                 "folds": 30 if task["rows"] < 2500 else 9,
                 "outside_training_feature_range": task["features"] > 100,
                 "metric": result["metric"], "score": result["score"]})
rows.sort(key=lambda row: row["name"].lower())
assert len(rows) == 38 and sum(row["folds"] for row in rows) == 594
with (output / "real38_tasks.csv").open("w", newline="", encoding="utf-8") as handle:
    writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
print(json.dumps({"tasks": len(rows), "macro_means": summary["macro_means"]}))
