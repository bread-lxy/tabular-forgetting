"""Plot saved validation and stopping records without loading model weights."""
from pathlib import Path
import json

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.ticker import FuncFormatter

run = Path(__file__).resolve().parents[1]
state = json.loads((run / "status.json").read_text())
evaluations = [json.loads(p.read_text()) for p in sorted((run / "evaluations").glob("step-*.json"))]
evaluations = [r for r in evaluations if 10000 <= r["step"] <= state["step"]]
stopping = [json.loads(p.read_text()) for p in sorted((run / "evaluations").glob("stopping-*.json"))]
stopping = [r for r in stopping if r.get("eligible") and r["end_step"] <= state["step"]]
plt.rcParams.update({"font.size": 10, "axes.spines.top": False,
                     "axes.spines.right": False, "pdf.fonttype": 42})
fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
axes[0].plot([r["step"] for r in evaluations], [r["ce10"] for r in evaluations],
             "o-", color="#1656a0", markersize=3)
axes[0].scatter([state["best_step"]], [state["best_loss"]], color="#b94d22", marker="*", s=110, zorder=5)
axes[0].set(title="Fixed validation (from 10,000 updates)", ylabel="10-output cross-entropy")
if stopping:
    steps = [r["end_step"] for r in stopping]
    axes[1].plot(steps, [100 * r["historical_best_relative_improvement"] for r in stopping],
                 color="#1656a0", label="Historical best improvement")
    axes[1].plot(steps, [100 * r["paired"]["relative_upper_improvement"] for r in stopping],
                 color="#b94d22", label="Paired mean improvement + 2 SE")
    axes[1].axhline(0.5, color="#444444", linestyle="--", label="Stop: both below 0.5%")
    axes[1].set(title="Improvement over preceding 100,000 updates", ylabel="Relative improvement (%)", yscale="log")
    axes[1].yaxis.set_major_formatter(FuncFormatter(lambda value, position: f"{value:g}"))
    axes[1].legend(fontsize=8)
for ax in axes:
    ax.set_xlabel("Parameter updates")
    ax.xaxis.set_major_formatter(FuncFormatter(lambda value, position: f"{value / 1000:g}k"))
    ax.grid(alpha=0.18)
fig.suptitle(f"nanoTabPFN | {state['status']} | best validation CE {state['best_loss']:.6f}")
fig.tight_layout()
for extension in ("png", "pdf"):
    fig.savefig(run / "figures" / f"validation_progress.{extension}", dpi=170, bbox_inches="tight")
plt.close(fig)
print(json.dumps({"validation_points": len(evaluations), "stop_checks": len(stopping),
                  "last_validation_step": evaluations[-1]["step"]}))
