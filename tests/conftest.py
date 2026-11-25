from copy import deepcopy

import pytest
import torch

from nanopretrain.common import ROOT, load_config


@pytest.fixture(scope="session", autouse=True)
def single_cpu_thread():
    torch.set_num_threads(1)


@pytest.fixture
def cfg():
    return load_config(ROOT / "configs/pretrain.yaml")


@pytest.fixture
def tiny_cfg(cfg):
    cfg = deepcopy(cfg)
    cfg["model"].update(embedding_size=12, num_attention_heads=3, mlp_hidden_size=24, num_layers=1)
    cfg["prior"].update(max_seq_len=40, min_features=3, max_features=5, max_classes=3,
                         min_train_size=0.4, max_train_size=0.6)
    cfg["generation"].update(workers=1, prefetch_tables=2)
    cfg["optimizer"]["warmup_steps"] = 1
    cfg["training"].update(precision="fp32", eval_interval=2, resume_interval=1)
    cfg["evaluation"].update(validation_tables=2, test_tables=2)
    cfg["stopping"].update(window_updates=100, confirmation_increment=2)
    return cfg
