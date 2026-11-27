import pytest

from nanopretrain import evaluation
from nanopretrain.common import digest, file_hash, read_json, write_json


def test_legacy_results_are_rejected_before_model_loading(cfg, tmp_path, monkeypatch):
    run, output = tmp_path / "run", tmp_path / "evaluation"
    run.mkdir()
    output.mkdir()
    # Identity fixture only: this file must never be deserialized as a model.
    (run / "W0.pt").write_bytes(b"unloaded identity fixture")
    weight_hash = file_hash(run / "W0.pt")
    write_json(run / "status.json", {"status": "completed"})
    write_json(run / "W0.json", {"sha256": weight_hash,
               "identity": {"config": digest(cfg), "preflight": False}})
    legacy = {"W0_sha256": weight_hash, "config": digest(cfg)}
    write_json(output / "identity.json", legacy)
    monkeypatch.setattr(evaluation, "make_model", lambda *args, **kwargs:
                        pytest.fail("Must reject incompatible results before constructing a model"))
    with pytest.raises(ValueError, match="prediction code"):
        evaluation.evaluate_final(cfg, run, tmp_path, tmp_path, output, device="cpu")
    assert read_json(output / "identity.json") == legacy
