"""Prepare the audited step-34000 continuation without changing model/optimizer state."""
from __future__ import annotations

import argparse
from copy import deepcopy
from pathlib import Path
import shutil

import numpy as np
import torch

from nanopretrain.common import (ROOT, capture_code, code_identity, digest, file_hash,
                                load_config, read_json, runtime_info, write_json)
from nanopretrain.data import FixedTables
from nanopretrain.preflight import require_acceptance
from nanopretrain.training import atomic_torch_save

OLD_CODE_IDENTITY = "62cd9880d6c6f0edab4447d292aa9db8962a5075c61e14c4aae1d8c1bdb70e0f"
ALLOWED_SOURCE_CHANGES = {"src/nanopretrain/prior.py", "tests/test_data.py",
                          "scripts/continue_after_finite_fix.py"}


def check_equal(a, b):
    if torch.is_tensor(a):
        assert torch.equal(a, b)
    elif isinstance(a, np.ndarray):
        assert np.array_equal(a, b)
    elif isinstance(a, dict):
        assert a.keys() == b.keys()
        for key in a:
            check_equal(a[key], b[key])
    elif isinstance(a, (list, tuple)):
        assert type(a) is type(b) and len(a) == len(b)
        for x, y in zip(a, b):
            check_equal(x, y)
    else:
        assert a == b


def finite(value):
    if torch.is_tensor(value):
        return bool(torch.isfinite(value).all())
    if isinstance(value, dict):
        return all(finite(v) for v in value.values())
    if isinstance(value, (list, tuple)):
        return all(finite(v) for v in value)
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-run", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--acceptance", type=Path, required=True)
    parser.add_argument("--eval-data", type=Path, default=ROOT / "DataSet/pretraining")
    args = parser.parse_args()
    source, target = args.source_run.resolve(), args.run_dir.resolve()
    assert source != target and not target.exists()
    assert source.is_relative_to(ROOT / "runs") and target.is_relative_to(ROOT / "runs")
    cfg = load_config(ROOT / "configs/pretrain.yaml")
    require_acceptance(cfg, args.acceptance)
    old_identity = read_json(source / "identity.json")
    assert old_identity["code"] == OLD_CODE_IDENTITY and not old_identity["preflight"]
    assert old_identity["config"] == digest(cfg)
    assert old_identity["runtime"] == runtime_info()
    validation = FixedTables(args.eval_data / "validation", cfg, "validation", 1000)
    assert old_identity["validation"] == validation.manifest["identity"]
    before, after = read_json(source / "source_manifest.json"), code_identity()
    changed = {p for p in set(before) | set(after) if before.get(p) != after.get(p)}
    assert changed == ALLOWED_SOURCE_CHANGES, changed
    latest = read_json(source / "latest.json")
    original_file = source / latest["file"]
    assert file_hash(original_file) == latest["sha256"]
    original = torch.load(original_file, map_location="cpu", weights_only=False)
    assert original["kind"] == "resume" and original["weight_state"] == "schedulefree_train"
    assert original["identity"] == old_identity
    assert original["state"]["step"] == original["state"]["next_task_id"] == 34000
    assert finite(original["model"]) and finite(original["optimizer"])
    audit = read_json(source / "incident-34114/checkpoint-audit.json")
    assert audit["checkpoint_sha256"] == latest["sha256"] and audit["failed_task_was_not_used"]
    shutil.copytree(source, target, ignore=shutil.ignore_patterns("resume", "operations", "failure.json", "incident-34114"))
    identity = deepcopy(old_identity)
    identity["code"] = digest(after)
    payload = dict(original, identity=identity)
    checkpoint = target / latest["file"]
    atomic_torch_save(payload, checkpoint)
    restored = torch.load(checkpoint, map_location="cpu", weights_only=False)
    for key in ("model", "optimizer", "rng", "state"):
        check_equal(original[key], restored[key])
    write_json(target / "latest.json", {**latest, "sha256": file_hash(checkpoint)})
    write_json(target / "identity.json", identity)
    write_json(target / "status.json", original["state"])
    capture_code(target)
    policy = {"check_order": "upstream class coverage and shuffling, then finite X/y",
              "invalid_candidate_action": "regenerate under the same sampled parameters",
              "max_nonfinite_rejections_per_parameter_draw": 10,
              "limit_action": "raise an error for diagnosis; no parameter resampling"}
    write_json(target / "generation-validity-policy.json", policy)
    write_json(target / "lineage.json", {
        "source_run": str(source), "source_checkpoint": str(original_file),
        "source_checkpoint_sha256": latest["sha256"], "source_identity": old_identity,
        "resumed_at_step": 34000, "failed_task_id": 34114,
        "model_optimizer_rng_and_state_bitwise_unchanged": True,
        "changed_source_files": sorted(changed), "acceptance": str(args.acceptance.resolve()),
        "user_decision": "2026-11-25: finite-candidate rejection and continuation from verified step 34000"})
    (target / "operations").mkdir()
    for name in ("monitor.py", "backup.py"):
        text = (source / "operations" / name).read_text()
        (target / "operations" / name).write_text(text.replace(source.name, target.name))
    print({"run_dir": str(target), "resume_step": 34000, "state_unchanged": True,
           "new_code_identity": identity["code"], "changed_source_files": sorted(changed)})


if __name__ == "__main__":
    main()
