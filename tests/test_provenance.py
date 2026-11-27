import numpy as np
import pytest
import torch

from nanopretrain import common


def test_array_metadata_preserves_distinct_values(tmp_path):
    value = {"flags": np.array([False, True]), "medians": np.array([2.5, 7.0]),
             "categories": [np.array(["a", "b"]), np.array([10, 20, 30])],
             "tensor": torch.tensor([[1.0, 3.0], [5.0, 7.0]])}
    expected = {"flags": [False, True], "medians": [2.5, 7.0],
                "categories": [["a", "b"], [10, 20, 30]],
                "tensor": [[1.0, 3.0], [5.0, 7.0]]}
    common.write_json(tmp_path / "arrays.json", value)
    assert common.read_json(tmp_path / "arrays.json") == expected


def test_metadata_keeps_real_shared_and_cyclic_references():
    shared = ["same object"]
    cycle = []
    cycle.append(cycle)
    assert common.jsonable({"first": shared, "second": shared, "cycle": cycle}) == {
        "first": ["same object"], "second": {"$ref": "$/first"},
        "cycle": [{"$ref": "$/cycle"}]}


def test_confirmed_configuration_identity_is_unchanged(cfg):
    assert common.digest(cfg) == "d3d7d7a3d1e301b2b553f6b5f0edc2370f605969a11e8c00e80a0fc72db51855"


def test_deployed_revision_rejects_changed_code(tmp_path, monkeypatch):
    monkeypatch.setattr(common, "ROOT", tmp_path)
    identity = {"model.py": "accepted-file-hash"}
    record = {"git_commit": "a" * 40, "git_dirty": False,
              "source_sha256": common.digest(identity)}
    common.write_json(tmp_path / "deployment-revision.json", record)
    assert common.revision_record(identity) == record
    with pytest.raises(ValueError, match="executing source"):
        common.revision_record({"model.py": "changed-file-hash"})
