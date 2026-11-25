from copy import deepcopy

import numpy as np
import pytest
import torch

from nanopretrain.common import read_json, seed_cpu, task_seeds, write_json
from nanopretrain.data import FixedTables, prepare_tables
from nanopretrain.prior import RecordedPrior, generate_table, prior_arguments, table_stream
from nanopretrain.vendor.tabicl_prior.dataset import SCMPrior
from nanopretrain.vendor.tabicl_prior.tree_scm import TreeLayer


@pytest.mark.integration
@pytest.mark.parametrize("branch", ["mlp_scm", "tree_scm"])
def test_adapter_retains_official_generation(tiny_cfg, branch):
    cfg = deepcopy(tiny_cfg)
    cfg["prior"]["prior_type"] = branch
    table = generate_table(cfg, "preflight", 12)
    seed_cpu(task_seeds(cfg["seed"], "preflight", 12))
    original = SCMPrior(**prior_arguments(cfg))
    with torch.no_grad():
        X, y, d, lengths, positions = original.get_batch()
    np.testing.assert_array_equal(table["X"], X[0, :, :int(d[0])].numpy())
    np.testing.assert_array_equal(table["y"], y[0].long().numpy())
    assert table["context_rows"] == int(positions[0])
    assert table["metadata"]["generation_attempts"] >= 1
    assert TreeLayer("xgboost", 2, 2, 1, "cpu").model.n_jobs == 1


@pytest.mark.integration
def test_parallel_order_and_recreation(tiny_cfg):
    serial = [generate_table(tiny_cfg, "preflight", i)["metadata"]["sha256"] for i in range(8)]
    parallel_cfg = deepcopy(tiny_cfg)
    parallel_cfg["generation"].update(workers=8, prefetch_tables=8)
    with table_stream(parallel_cfg, "preflight", count=8) as tables:
        parallel = [t["metadata"]["sha256"] for t in tables]
    assert serial == parallel
    with table_stream(tiny_cfg, "preflight", start=4, count=4) as tables:
        assert [t["metadata"]["sha256"] for t in tables] == serial[4:]


@pytest.mark.integration
def test_fixed_tables_reject_wrong_role_config_or_bytes(tiny_cfg, tmp_path):
    directory = tmp_path / "validation"
    prepare_tables(tiny_cfg, directory, "validation", 2)
    fixed = FixedTables(directory, tiny_cfg, "validation", 2)
    assert len(list(fixed)) == 2
    with pytest.raises(ValueError, match="role"):
        FixedTables(directory, tiny_cfg, "test", 2)
    other = deepcopy(tiny_cfg)
    other["seed"] += 1
    with pytest.raises(ValueError):
        FixedTables(directory, other, "validation", 2)
    with (directory / "00000000.npz").open("ab") as f:
        f.write(b"corrupt")
    with pytest.raises(ValueError, match="checksum"):
        FixedTables(directory, tiny_cfg, "validation", 2)


@pytest.mark.integration
def test_confirmation_resume_uses_saved_prefix_after_interrupted_append(tiny_cfg, tmp_path):
    directory = tmp_path / "confirmation"
    prepare_tables(tiny_cfg, directory, "stop_confirmation", 2)
    committed = FixedTables(directory, tiny_cfg, "stop_confirmation", 2)
    original_identity = committed.manifest["identity"]
    prepare_tables(tiny_cfg, directory, "stop_confirmation", 4)
    restored = FixedTables(directory, tiny_cfg, "stop_confirmation", 2, confirmation_prefix=True)
    assert restored.manifest["identity"] == original_identity
    assert [t["metadata"]["task_id"] for t in restored] == [0, 1]
    # Simulate interruption while appending the next confirmation batch.
    manifest = read_json(directory / "manifest.json")
    manifest["tables"] = manifest["tables"][:3]
    manifest["count"] = 2
    manifest.pop("identity")
    write_json(directory / "manifest.json", manifest)
    restored = FixedTables(directory, tiny_cfg, "stop_confirmation", 2, confirmation_prefix=True)
    assert restored.manifest["identity"] == original_identity
    with pytest.raises(ValueError, match="Incomplete"):
        FixedTables(directory, tiny_cfg, "stop_confirmation", 3)
    prepare_tables(tiny_cfg, directory, "stop_confirmation", 4)
    assert len(FixedTables(directory, tiny_cfg, "stop_confirmation", 4)) == 4


def test_nonfinite_check_preserves_upstream_class_shuffle_rng(tiny_cfg):
    X = torch.full((1, 20, 3), float("nan"))
    y = torch.zeros((1, 20))  # Original class check rejects after trying permutations.
    prior = RecordedPrior(**prior_arguments(tiny_cfg))
    torch.manual_seed(17)
    assert not SCMPrior.sanity_check(X.clone(), y.clone(), 10)
    original_rng = torch.get_rng_state()
    torch.manual_seed(17)
    assert not prior.sanity_check(X.clone(), y.clone(), 10)
    assert torch.equal(torch.get_rng_state(), original_rng)


@pytest.mark.integration
def test_recorded_exponential_overflow_regenerates_same_task(cfg):
    table = generate_table(cfg, "train", 34114)
    assert np.isfinite(table["X"]).all()
    metadata = table["metadata"]
    assert metadata["generation_attempts"] == 2
    assert metadata["nonfinite_rejections"] == 1
    assert metadata["nonfinite_candidates"][0]["nonfinite_X_values"] > 0
    assert (metadata["branch"], metadata["requested_features"], metadata["requested_classes"],
            table["context_rows"]) == ("mlp_scm", 52, 2, 859)


def test_repeated_nonfinite_candidates_raise_without_acceptance(tiny_cfg):
    prior = RecordedPrior(**prior_arguments(tiny_cfg))
    prior.nonfinite_rejections, prior.nonfinite_candidates = 0, []
    prior.sampled_parameters = {"unchanged": True}
    X = torch.full((1, 20, 3), float("inf"))
    y = (torch.arange(20) % 2).float().unsqueeze(0)
    for attempt in range(1, prior.max_nonfinite_rejections):
        prior.attempts = attempt
        assert not prior.sanity_check(X, y, 10)
    prior.attempts = prior.max_nonfinite_rejections
    with pytest.raises(FloatingPointError, match="one parameter draw"):
        prior.sanity_check(X, y, 10)
    assert prior.sampled_parameters == {"unchanged": True}
