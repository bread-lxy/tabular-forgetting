"""Summarize actual accepted tables and updates in a saved run."""
from pathlib import Path
from collections import Counter
import hashlib
import json
import math

run = Path(__file__).resolve().parents[1]
state = json.loads((run / "status.json").read_text())
last = state["step"]
seen = {}
counts = {name: Counter() for name in ("branch", "mlp_is_causal", "requested_classes",
          "actual_classes", "requested_features", "actual_features", "context_rows")}
totals = Counter()
duplicate_updates = 0
for path in sorted((run / "logs").glob("*.jsonl")):
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.endswith("\n"):
                continue
            row = json.loads(line)
            step, table = row["step"], row["table"]
            if step > last:
                continue
            assert table["task_id"] == step - 1
            assert math.isfinite(row["loss"]) and math.isfinite(row["gradient_norm"])
            key = hashlib.sha256(json.dumps([table["sha256"], row["loss"], row["gradient_norm"]]).encode()).digest()
            if step in seen:
                assert seen[step] == key, f"Different repeated update: {step}"
                duplicate_updates += 1
                continue
            seen[step] = key
            for name in counts:
                if name == "mlp_is_causal":
                    if table["branch"] == "mlp_scm":
                        counts[name][str(table["is_causal"]).lower()] += 1
                else:
                    counts[name][table[name]] += 1
            totals["context_rows"] += table["context_rows"]
            totals["query_rows"] += table["rows"] - table["context_rows"]
            totals["changed_feature_count"] += table["requested_features"] != table["actual_features"]
            totals["changed_class_count"] += table["requested_classes"] != table["actual_classes"]
            totals["rejected_candidates"] += table["generation_attempts"] - 1
            totals["nonfinite_rejections"] += table.get("nonfinite_rejections", 0)
            totals["tables_requiring_regeneration"] += table["generation_attempts"] > 1
            totals["clipped_updates"] += row["gradient_clipped"]
            totals["update_seconds"] += row["update_seconds"]
            totals["data_wait_seconds"] += row["data_wait_seconds"]
            totals["max_gpu_peak_bytes"] = max(totals["max_gpu_peak_bytes"], row["gpu_peak_bytes"])
assert len(seen) == last and min(seen) == 1 and max(seen) == last
result = {"committed_updates": last, "accepted_training_tables": last,
          "replayed_updates_excluded": duplicate_updates,
          "all_logged_losses_and_gradients_finite": True,
          "totals": dict(totals),
          "counts": {name: dict(sorted(counter.items())) for name, counter in counts.items()}}
(run / "training-summary.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
print(json.dumps({key: value for key, value in result.items() if key != "counts"}))
