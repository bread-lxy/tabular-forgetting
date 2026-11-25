"""Render saved results locally; no model loading, training or network access."""
from __future__ import annotations

import argparse
import csv
import importlib.metadata
import json
from pathlib import Path
from statistics import mean, median

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def save_figure(fig, output, name):
    fig.tight_layout()
    for extension in ("png", "pdf"):
        fig.savefig(output / f"{name}.{extension}", dpi=170, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--window", type=int, default=1000)
    parser.add_argument("--task-manifest", type=Path,
                        default=Path(__file__).resolve().parents[1] / "configs/real38.json")
    args = parser.parse_args()
    if args.window < 1:
        parser.error("--window must be positive")
    run, output = args.run_dir, args.output
    output.mkdir(parents=True, exist_ok=True)
    state = read_json(run / "status.json")
    committed_step = state["step"]
    records = {}
    for path in sorted((run / "logs").glob("*.jsonl")):
        with path.open(encoding="utf-8") as handle:
            for line in handle:
                if not line.endswith("\n"):
                    continue  # A live log's incomplete final line is not a result.
                row = json.loads(line)
                step = row["step"]
                if step > committed_step:
                    continue
                compact = {key: row[key] for key in
                           ("loss", "gradient_norm", "gradient_clipped", "update_seconds", "data_wait_seconds")}
                compact["table_sha256"] = row["table"]["sha256"]
                if step in records and any(records[step][k] != compact[k] for k in ("loss", "table_sha256")):
                    raise ValueError(f"Conflicting resumed training records at step {step}")
                records[step] = compact
    if records and sorted(records) != list(range(1, committed_step + 1)):
        raise ValueError("Saved training logs do not cover every committed update")
    evaluations = [read_json(p) for p in sorted((run / "evaluations").glob("step-*.json"))]
    evaluations = [r for r in evaluations if r["step"] <= committed_step]
    blocks = []
    for start in range(1, committed_step + 1, args.window):
        end = min(start + args.window - 1, committed_step)
        items = [records[s] for s in range(start, end + 1)]
        blocks.append({"start_step": start, "end_step": end, "count": len(items),
                       "train_ce10": mean(r["loss"] for r in items),
                       "median_gradient_norm": median(r["gradient_norm"] for r in items),
                       "clipping_fraction": mean(r["gradient_clipped"] for r in items),
                       "mean_update_seconds": mean(r["update_seconds"] for r in items),
                       "mean_data_wait_seconds": mean(r["data_wait_seconds"] for r in items)})
    if blocks:
        with (output / "training_blocks.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(blocks[0]))
            writer.writeheader(); writer.writerows(blocks)
    with (output / "validation_curve.csv").open("w", newline="", encoding="utf-8") as handle:
        fields = ["step", "ce10", "ce_actual_classes", "accuracy", "seconds"]
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader(); writer.writerows(evaluations)
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False,
                         "axes.spines.right": False, "pdf.fonttype": 42})
    fig, ax = plt.subplots(figsize=(9, 4.8))
    if blocks:
        ax.plot([r["end_step"] for r in blocks], [r["train_ce10"] for r in blocks],
                color="#758da3", linewidth=1.3, label=f"Train CE: {args.window:,}-update block means")
    ax.plot([r["step"] for r in evaluations], [r["ce10"] for r in evaluations],
            "o-", markersize=3, color="#1656a0", label="Fixed validation CE (ScheduleFree evaluation weights)")
    if state["best_step"] is not None:
        ax.scatter([state["best_step"]], [state["best_loss"]], marker="*", s=130,
                   color="#b94d22", zorder=4, label=f"Best validation: step {state['best_step']:,}")
    ax.set(xlabel="Parameter updates (one fresh table per update)", ylabel="10-output cross-entropy",
           title=f"nanoTabPFN pretraining | {state['status']} | seed 42")
    ax.grid(alpha=0.18); ax.legend(fontsize=8)
    save_figure(fig, output, "loss_curve")
    if blocks:
        fig, axes = plt.subplots(3, 1, figsize=(9, 7), sharex=True)
        x = [r["end_step"] for r in blocks]
        axes[0].plot(x, [r["median_gradient_norm"] for r in blocks])
        axes[0].axhline(1.0, color="#b94d22", linestyle="--", label="Clipping threshold")
        axes[0].set_ylabel("Median gradient norm"); axes[0].legend(fontsize=8)
        axes[1].plot(x, [r["clipping_fraction"] for r in blocks])
        axes[1].set(ylabel="Clipped fraction", ylim=(-0.02, 1.02))
        axes[2].plot(x, [r["mean_update_seconds"] for r in blocks], label="Update")
        axes[2].plot(x, [r["mean_data_wait_seconds"] for r in blocks], label="Data wait")
        axes[2].set(xlabel="Parameter updates", ylabel="Mean seconds / update")
        axes[2].legend(fontsize=8)
        for ax in axes:
            ax.grid(alpha=0.18)
        save_figure(fig, output, "training_diagnostics")
    final = run / "final-evaluation/real38_summary.json"
    if final.exists():
        tasks = {r["task_id"]: r for r in read_json(args.task_manifest)["tasks"]}
        rows = read_json(final)["per_task"]
        fig, axes = plt.subplots(1, 2, figsize=(13, 10), gridspec_kw={"width_ratios": [1.2, 1]})
        for ax, metric, title in zip(axes, ("roc_auc", "log_loss"),
                                     ("Binary ROC-AUC (higher is better)", "Multiclass log loss (lower is better)")):
            selected = sorted((r for r in rows if r["metric"] == metric), key=lambda r: tasks[r["task_id"]]["name"])
            colors = ["#b94d22" if tasks[r["task_id"]]["features"] > 100 else "#1656a0" for r in selected]
            ax.barh([tasks[r["task_id"]]["name"] for r in selected], [r["score"] for r in selected], color=colors)
            ax.invert_yaxis(); ax.set_title(title); ax.grid(axis="x", alpha=0.18)
            if metric == "roc_auc":
                ax.set_xlim(0, 1)
            for i, row in enumerate(selected):
                ax.annotate(f"{row['score']:.4f}", (row["score"], i), xytext=(3, 0),
                            textcoords="offset points", va="center", fontsize=8)
        fig.suptitle("W0: 38 real tasks | orange: more than 100 input features", y=1.01)
        save_figure(fig, output, "real38_results")
    record = {"matplotlib": matplotlib.__version__, "numpy": importlib.metadata.version("numpy"),
              "committed_updates": committed_step, "train_block_size": args.window,
              "validation_points": len(evaluations), "best_step": state["best_step"],
              "best_ce10": state["best_loss"], "status": state["status"]}
    (output / "plot_metadata.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(record))


if __name__ == "__main__":
    main()
