from __future__ import annotations

import numpy as np
import torch
from torch.nn import functional as F

from .common import configure_torch, seed_cpu, task_seeds
from .vendor.nanotabpfn.model import NanoTabPFNModel


def normalize_features(x, context_rows):
    """Official normalization with exact statistics for constant context columns."""
    x = x.unsqueeze(-1)
    context = x[:, :context_rows]
    mean = torch.mean(context, dim=1, keepdims=True)
    std = torch.std(context, dim=1, keepdims=True) + 1e-20
    constant = context.amin(dim=1, keepdim=True) == context.amax(dim=1, keepdim=True)
    # A constant's mean is its value and its standard deviation is exactly zero.
    # Avoid amplifying reduction-rounding error by the original tiny epsilon.
    mean = torch.where(constant, context[:, :1], mean)
    std = torch.where(constant, torch.full_like(std, 1e-20), std)
    return torch.clip((x - mean) / std, min=-100, max=100)


class ConstantSafeFeatureEncoder(torch.nn.Module):
    """Reuse the official learned linear layer without changing its state keys."""
    def __init__(self, linear_layer):
        super().__init__()
        self.linear_layer = linear_layer

    def forward(self, x, train_test_split_index):
        return self.linear_layer(normalize_features(x, train_test_split_index))


def make_model(cfg, device="cpu"):
    configure_torch()
    seed_cpu(task_seeds(cfg["seed"], "model"))
    model = NanoTabPFNModel(**cfg["model"])
    model.feature_encoder = ConstantSafeFeatureEncoder(model.feature_encoder.linear_layer)
    return model.float().to(device)


def make_optimizer(model, cfg):
    from schedulefree import AdamWScheduleFree
    options = dict(cfg["optimizer"])
    if options.pop("name") != "AdamWScheduleFree":
        raise ValueError("Unsupported optimizer")
    options["betas"] = tuple(options["betas"])
    return AdamWScheduleFree(model.parameters(), **options)


@torch.no_grad()
def predict_logits(model, X, context_y, device, query_batch_size=None):
    """Only context labels enter the official model; queries never attend to queries."""
    c = len(context_y)
    if c < 2 or c >= len(X):
        raise ValueError("Need at least two context rows and one query row")
    y = torch.as_tensor(context_y, dtype=torch.float32, device=device).unsqueeze(0)
    chunk = query_batch_size or len(X) - c
    outputs = []
    for start in range(c, len(X), chunk):
        features = np.concatenate([X[:c], X[start:start + chunk]], axis=0)
        x = torch.as_tensor(features, dtype=torch.float32, device=device).unsqueeze(0)
        with torch.autocast(device_type=torch.device(device).type, enabled=False):
            outputs.append(model((x, y), train_test_split_index=c)[0].float().cpu())
    result = torch.cat(outputs)
    if not torch.isfinite(result).all():
        raise FloatingPointError("Non-finite prediction logits")
    return result


def evaluate_tables(model, tables, device):
    was_training = model.training
    model.eval()
    losses, restricted_losses, accuracies, identities = [], [], [], []
    try:
        for table in tables:
            c, y = table["context_rows"], table["y"]
            logits = predict_logits(model, table["X"], y[:c], device)
            target = torch.as_tensor(y[c:], dtype=torch.long)
            classes = torch.as_tensor(np.unique(y), dtype=torch.long)
            restricted = logits[:, classes]
            encoded_target = torch.searchsorted(classes, target)
            losses.append(float(F.cross_entropy(logits, target)))
            restricted_losses.append(float(F.cross_entropy(restricted, encoded_target)))
            accuracies.append(float((restricted.argmax(1) == encoded_target).float().mean()))
            identities.append(table["metadata"]["sha256"])
    finally:
        model.train(was_training)
    if not losses:
        raise ValueError("Cannot evaluate an empty table set")
    return {"ce10": float(np.mean(losses)), "ce_actual_classes": float(np.mean(restricted_losses)),
            "accuracy": float(np.mean(accuracies)), "table_ce10": losses,
            "table_ce_actual_classes": restricted_losses, "table_accuracy": accuracies,
            "table_sha256": identities}


def train_update(model, optimizer, table, cfg, device):
    model.train()
    optimizer.train()
    c = table["context_rows"]
    x = torch.as_tensor(table["X"], dtype=torch.float32, device=device).unsqueeze(0)
    context_y = torch.as_tensor(table["y"][:c], dtype=torch.float32, device=device).unsqueeze(0)
    target = torch.as_tensor(table["y"][c:], dtype=torch.long, device=device)
    optimizer.zero_grad(set_to_none=True)
    use_amp = cfg["training"]["precision"] == "bf16"
    with torch.autocast(device_type=torch.device(device).type, dtype=torch.bfloat16, enabled=use_amp):
        logits = model((x, context_y), train_test_split_index=c)[0]
    # Explicit FP32 loss; model parameters and optimizer states remain FP32.
    loss = F.cross_entropy(logits.float(), target)
    if not torch.isfinite(loss):
        raise FloatingPointError("Non-finite training loss; task was not skipped")
    loss.backward()
    threshold = cfg["training"]["clip_grad_norm"]
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), threshold, error_if_nonfinite=True)
    optimizer.step()
    return {"loss": float(loss.detach()), "gradient_norm": float(norm),
            "gradient_clipped": bool(norm > threshold)}
