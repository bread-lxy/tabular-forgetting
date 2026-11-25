from copy import deepcopy

import pytest
import torch

from nanopretrain.common import read_json
from nanopretrain.data import prepare_tables
from nanopretrain.training import run_training


@pytest.mark.integration
def test_training_resume_matches_uninterrupted(tiny_cfg, tmp_path):
    data = tmp_path / "data"
    prepare_tables(tiny_cfg, data / "validation", "validation", 2)
    full, resumed = tmp_path / "full", tmp_path / "resumed"
    run_training(tiny_cfg, full, data, "cpu", preflight=True, max_updates=4)
    run_training(tiny_cfg, resumed, data, "cpu", preflight=True, max_updates=2)
    run_training(tiny_cfg, resumed, data, "cpu", resume=True, preflight=True, max_updates=4)
    a = torch.load(full / read_json(full / "latest.json")["file"], weights_only=False)
    b = torch.load(resumed / read_json(resumed / "latest.json")["file"], weights_only=False)
    assert a["state"] == b["state"]
    for key in a["model"]:
        torch.testing.assert_close(a["model"][key], b["model"][key], rtol=0, atol=0)
    for index, values in a["optimizer"]["state"].items():
        for key, value in values.items():
            if isinstance(value, torch.Tensor):
                torch.testing.assert_close(value, b["optimizer"]["state"][index][key], rtol=0, atol=0)
    assert not (resumed / "W0.pt").exists()
    assert len(list((resumed / "resume").glob("*.pt"))) == 2
    assert [h["step"] for h in a["state"]["history"]] == [0, 2, 4]
    changed = deepcopy(tiny_cfg)
    changed["optimizer"]["lr"] *= 2
    with pytest.raises(ValueError, match="differs"):
        run_training(changed, resumed, data, "cpu", resume=True, preflight=True, max_updates=5)


@pytest.mark.integration
def test_completed_run_exports_best_and_recovers_export(tiny_cfg, tmp_path):
    tiny_cfg["stopping"].update(window_updates=2, relative_threshold=1.0)
    data, run = tmp_path / "data", tmp_path / "run"
    prepare_tables(tiny_cfg, data / "validation", "validation", 2)
    state = run_training(tiny_cfg, run, data, "cpu", preflight=True, max_updates=6)
    assert state["status"] == "completed" and state["step"] == 4
    result = torch.load(run / "W0.pt", weights_only=True)
    assert result["step"] == min(state["history"], key=lambda row: row["ce10"])["step"]
    (run / "W0.pt").unlink()
    run_training(tiny_cfg, run, data, "cpu", resume=True, preflight=True, max_updates=6)
    assert (run / "W0.pt").exists()
