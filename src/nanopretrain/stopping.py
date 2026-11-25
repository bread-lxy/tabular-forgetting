"""User-confirmed stopping rule, separate from best-checkpoint selection."""
from __future__ import annotations

import numpy as np


def paired_improvement(start, end, standard_errors=2.0):
    start, end = np.asarray(start, dtype=np.float64), np.asarray(end, dtype=np.float64)
    if start.shape != end.shape or start.ndim != 1 or len(start) < 2:
        raise ValueError("Pair the same two or more tables at the actual window endpoints")
    if not np.isfinite(start).all() or not np.isfinite(end).all():
        raise ValueError("Non-finite validation losses")
    differences = start - end
    mean = float(differences.mean())
    se = float(differences.std(ddof=1) / np.sqrt(len(differences)))
    denominator = max(float(start.mean()), np.finfo(np.float64).tiny)
    return {"tables": len(start), "start_mean": float(start.mean()),
            "mean_improvement": mean, "standard_error": se,
            "relative_mean_improvement": mean / denominator,
            "relative_upper_improvement": (mean + standard_errors * se) / denominator}


def stopping_decision(cfg, step, history, start_losses, end_losses):
    window = cfg["stopping"]["window_updates"]
    start_step = step - window
    interval = cfg["training"]["eval_interval"]
    warmup = cfg["optimizer"]["warmup_steps"]
    eligible = start_step > warmup and start_step >= interval
    if not eligible:
        return {"eligible": False, "stop": False, "needs_confirmation": False}
    by_step = {item["step"]: item for item in history}
    if start_step not in by_step or step not in by_step:
        raise ValueError("Missing actual endpoint validation record")
    start_best = min(v["ce10"] for v in history if v["step"] <= start_step)
    end_best = min(v["ce10"] for v in history if v["step"] <= step)
    historical = (start_best - end_best) / max(start_best, np.finfo(np.float64).tiny)
    paired = paired_improvement(start_losses, end_losses, cfg["stopping"]["standard_errors"])
    threshold = cfg["stopping"]["relative_threshold"]
    first = historical < threshold
    second = paired["relative_upper_improvement"] < threshold
    return {"eligible": True, "start_step": start_step, "end_step": step,
            "historical_best_relative_improvement": historical,
            "paired": paired, "condition1": first, "condition2": second,
            "stop": first and second,
            "needs_confirmation": first and not second and paired["relative_mean_improvement"] < threshold}
