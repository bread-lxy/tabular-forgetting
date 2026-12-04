"""Plot saved comparison metrics; no model or prediction execution."""
import argparse
import csv
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--comparison", type=Path, required=True)
    args = parser.parse_args()
    with (args.comparison / "task_comparison.csv").open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    groups = [("binary", [r for r in rows if int(r["classes"]) == 2], "roc_auc",
               "ROC-AUC (higher is better)", "30 binary tasks"),
              ("multiclass", [r for r in rows if int(r["classes"]) > 2], "log_loss",
               "Log loss (lower is better)", "8 multiclass tasks")]
    for name, tasks, metric, xlabel, title in groups:
        tasks.sort(key=lambda row: float(row["W0_" + metric]), reverse=(metric == "roc_auc"))
        fig, ax = plt.subplots(figsize=(11, max(4.2, 0.34 * len(tasks) + 1.5)))
        for i, task in enumerate(tasks):
            w0, public = float(task["W0_" + metric]), float(task["public_" + metric])
            ax.plot([w0, public], [i, i], color="#b8bdc6", linewidth=1.8, zorder=1)
        ax.scatter([float(t["W0_" + metric]) for t in tasks], range(len(tasks)),
                   s=35, color="#2166ac", label="W0 (saved predictions)", zorder=3)
        ax.scatter([float(t["public_" + metric]) for t in tasks], range(len(tasks)),
                   s=35, color="#d6604d", marker="D", label="Public six-layer checkpoint", zorder=2)
        ax.set_yticks(range(len(tasks)), [t["name"] for t in tasks], fontsize=9)
        ax.invert_yaxis()
        ax.set_xlabel(xlabel)
        ax.set_title(title + " | identical fixed evaluation protocol", fontsize=12, pad=32)
        ax.legend(loc="lower left", bbox_to_anchor=(0, 1.005), ncol=2, frameon=False, fontsize=9)
        ax.grid(axis="x", color="#e6e6e6")
        ax.set_axisbelow(True)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.tick_params(axis="y", length=0)
        fig.tight_layout()
        for extension in ("png", "pdf"):
            fig.savefig(args.comparison / f"{name}_comparison.{extension}", dpi=170, bbox_inches="tight")
        plt.close(fig)
    (args.comparison / "plot-environment.json").write_text(json.dumps({
        "python": sys.version, "matplotlib": matplotlib.__version__,
        "backend": matplotlib.get_backend()}, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
