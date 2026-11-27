import torch

from nanopretrain.common import seed_cpu, task_seeds, verify_vendor
from nanopretrain.model import ConstantSafeFeatureEncoder, make_model, normalize_features
from nanopretrain.vendor.nanotabpfn.model import FeatureEncoder, NanoTabPFNModel


def test_observed_nonzero_constant_is_zero_and_other_columns_match():
    # Same row/feature geometry and FP32 constant as the observed Bioresponse fold.
    x = torch.zeros(1, 1003, 1776)
    x[:, :, 192] = 0.043
    x[:, :, 0] = torch.arange(1003)
    x[:, 1001, 192] = 0.2
    x[:, 1002, 192] = 0.01
    raw = x.unsqueeze(-1)
    context = raw[:, :1000]
    old = torch.clip((raw - context.mean(1, keepdim=True)) /
                     (context.std(1, keepdim=True) + 1e-20), -100, 100)
    fixed = normalize_features(x, 1000)
    assert old[0, 0, 192, 0] == -100
    assert torch.equal(fixed[:, :1001, 192], torch.zeros_like(fixed[:, :1001, 192]))
    assert fixed[0, 1001, 192, 0] == 100
    assert fixed[0, 1002, 192, 0] == -100
    assert torch.equal(old[:, :, 0], fixed[:, :, 0])
    assert fixed.shape == raw.shape
    assert torch.isfinite(fixed).all()


def test_queries_do_not_set_constant_statistics():
    x = torch.tensor([[[1.4, 1.], [1.4, 2.], [1.4, 3.], [2.5, 1000.]]])
    result = normalize_features(x, 3)
    changed = x.clone()
    changed[:, -1] = -1e10
    assert torch.equal(result[:, :3], normalize_features(changed, 3)[:, :3])
    assert torch.equal(result[:, :3, 0], torch.zeros_like(result[:, :3, 0]))


def test_encoder_reuses_existing_parameters_without_rng_consumption():
    official = FeatureEncoder(8)
    before = torch.get_rng_state().clone()
    fixed = ConstantSafeFeatureEncoder(official.linear_layer)
    assert fixed.linear_layer is official.linear_layer
    assert torch.equal(before, torch.get_rng_state())
    assert list(fixed.state_dict()) == list(official.state_dict())


def test_model_initial_parameters_and_vendor_are_unchanged(cfg):
    verify_vendor()
    seed_cpu(task_seeds(cfg["seed"], "model"))
    official = NanoTabPFNModel(**cfg["model"]).float()
    expected_rng = torch.get_rng_state().clone()
    fixed = make_model(cfg, "cpu")
    assert list(official.state_dict()) == list(fixed.state_dict())
    assert all(torch.equal(value, fixed.state_dict()[key]) for key, value in official.state_dict().items())
    assert torch.equal(expected_rng, torch.get_rng_state())
    assert sum(p.numel() for p in fixed.parameters()) == 3717514
