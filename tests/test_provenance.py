import pytest

from nanopretrain import common


def test_deployed_revision_rejects_changed_code(tmp_path, monkeypatch):
    monkeypatch.setattr(common, "ROOT", tmp_path)
    identity = {"model.py": "accepted-file-hash"}
    record = {"git_commit": "a" * 40, "git_dirty": False,
              "source_sha256": common.digest(identity)}
    common.write_json(tmp_path / "deployment-revision.json", record)
    assert common.revision_record(identity) == record
    with pytest.raises(ValueError, match="executing source"):
        common.revision_record({"model.py": "changed-file-hash"})
