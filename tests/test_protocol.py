from copy import deepcopy

import numpy as np
import pytest
import torch

from nanopretrain.common import task_seeds, verify_vendor
from nanopretrain.model import make_model, make_optimizer, predict_logits, train_update
from nanopretrain.stopping import paired_improvement, stopping_decision
from nanopretrain.training import atomic_torch_save, inference_payload, load_inference


def test_official_model_shape_and_context_only_labels(cfg):
    verify_vendor()
    model = make_model(cfg).eval()
    assert sum(p.numel() for p in model.parameters()) == 3717514
    rng = np.random.default_rng(12)
    X = rng.normal(size=(24, 7)).astype(np.float32)
    y_context = np.arange(12) % 3
    whole = predict_logits(model, X, y_context, "cpu")
    chunked = predict_logits(model, X, y_context, "cpu", 3)
    assert whole.shape == (12, 10)
    torch.testing.assert_close(whole, chunked, atol=1e-6, rtol=1e-5)
    # Altering one query cannot change another query's prediction.
    changed = X.copy()
    changed[-1] += 100
    altered = predict_logits(model, changed, y_context, "cpu")
    torch.testing.assert_close(whole[:-1], altered[:-1], atol=1e-6, rtol=1e-5)
    # A query change cannot alter the normalization of a context row.
    encoded = model.feature_encoder(torch.tensor(X).unsqueeze(0), 12)
    encoded_changed = model.feature_encoder(torch.tensor(changed).unsqueeze(0), 12)
    torch.testing.assert_close(encoded[:, :12], encoded_changed[:, :12])


def test_seed_namespaces():
    values = [tuple(task_seeds(42, stream, i)) for stream in
              ("train", "validation", "test", "stop_confirmation", "preflight") for i in range(100)]
    assert len(set(values)) == len(values)


def test_six_layer_backward_and_nonfinite_failure(cfg):
    model = make_model(cfg)
    optimizer = make_optimizer(model, cfg)
    table = {"X": np.random.default_rng(3).normal(size=(24, 5)).astype(np.float32),
             "y": np.arange(24) % 3, "context_rows": 12}
    result = train_update(model, optimizer, table, cfg, "cpu")
    assert np.isfinite(result["loss"])
    assert all(p.dtype == torch.float32 for p in model.parameters())
    table["X"][0, 0] = np.nan
    with pytest.raises(FloatingPointError):
        train_update(model, optimizer, table, cfg, "cpu")


def test_stopping_uses_actual_endpoints(cfg):
    history = [{"step": 0, "ce10": 1.0}, {"step": 10000, "ce10": 1.05},
               {"step": 110000, "ce10": 1.02}]
    # Historical best is identical, but actual endpoints still improved >0.5%.
    d = stopping_decision(cfg, 110000, history, np.full(1000, 1.05), np.full(1000, 1.02))
    assert d["condition1"] and not d["condition2"] and not d["stop"]


def test_stopping_plateau_and_improvement(cfg):
    history = [{"step": 0, "ce10": 1.2}, {"step": 10000, "ce10": 1.0},
               {"step": 110000, "ce10": 0.999}]
    assert stopping_decision(cfg, 110000, history, np.ones(1000), np.full(1000, .999))["stop"]
    history[-1]["ce10"] = .98
    assert not stopping_decision(cfg, 110000, history, np.ones(1000), np.full(1000, .98))["stop"]
    assert not stopping_decision(cfg, 100000, history, [], [])["eligible"]


def test_stopping_uncertainty_and_extra_tables(cfg):
    history = [{"step": 10000, "ce10": 1.0}, {"step": 110000, "ce10": .999}]
    end = np.tile([.501, 1.497], 500)
    d = stopping_decision(cfg, 110000, history, np.ones(1000), end)
    assert d["needs_confirmation"] and not d["stop"]
    precise = stopping_decision(cfg, 110000, history, np.ones(101000), np.r_[end, np.full(100000, .999)])
    assert precise["stop"]
    assert paired_improvement(np.ones(3), np.ones(3))["standard_error"] == 0


def test_schedulefree_modes_and_warmup(cfg, tmp_path):
    model = torch.nn.Linear(2, 1)
    optimizer = make_optimizer(model, cfg)
    optimizer.train()
    for _ in range(1000):
        optimizer.zero_grad()
        model(torch.ones(1, 2)).square().mean().backward()
        optimizer.step()
    assert optimizer.param_groups[0]["k"] == 1000
    assert optimizer.param_groups[0]["lr_max"] == pytest.approx(1e-4)
    optimizer.eval()
    before = deepcopy(model.state_dict())
    atomic_torch_save(inference_payload(model, cfg, 1000, 1.0), tmp_path / "model.pt")
    fresh = torch.nn.Linear(2, 1)
    load_inference(fresh, tmp_path / "model.pt")
    for key in before:
        torch.testing.assert_close(before[key], fresh.state_dict()[key], atol=0, rtol=0)
    optimizer.train()
    assert all(g["train_mode"] for g in optimizer.param_groups)
