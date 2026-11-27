from __future__ import annotations

import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import platform
import random
import subprocess
import tarfile

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[2]
STREAMS = {"model": 0, "train": 1, "validation": 2, "test": 3,
           "stop_confirmation": 4, "real_context": 5, "preflight": 6}


def jsonable(value, _seen=None, _path="$"):
    """Stable metadata for upstream distributions, including callable factories."""
    if _seen is None:
        _seen = {}
    if isinstance(value, (np.ndarray, torch.Tensor)):
        return jsonable(value.tolist(), _seen, _path)
    if isinstance(value, np.generic):
        return jsonable(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, type) or hasattr(value, "__qualname__"):
        return f"{value.__module__}.{value.__qualname__}"
    # Upstream RandomChoiceFactory holds a reference to its own activation list.
    # Preserve that graph in metadata without recursing indefinitely.
    if id(value) in _seen:
        return {"$ref": _seen[id(value)][1]}
    # Keep the object alive until this serialization finishes. Array.tolist()
    # creates temporary lists whose ids could otherwise be reused by later arrays.
    _seen[id(value)] = (value, _path)
    if isinstance(value, dict):
        return {str(k): jsonable(v, _seen, f"{_path}/{k}") for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(v, _seen, f"{_path}/{i}") for i, v in enumerate(value)]
    return {"type": f"{type(value).__module__}.{type(value).__qualname__}",
            "state": jsonable(vars(value), _seen, _path + "/state")}


def digest(value):
    return hashlib.sha256(json.dumps(jsonable(value), sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode()).hexdigest()


def file_hash(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(jsonable(value), indent=2, ensure_ascii=False, allow_nan=False) + "\n",
                   encoding="utf-8")
    os.replace(tmp, path)


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def load_config(path):
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    required = {"schema_version", "seed", "model", "prior", "optimizer", "training",
                "evaluation", "stopping", "generation", "real_evaluation", "runtime"}
    if set(cfg) != required or cfg["schema_version"] != 1:
        raise ValueError("Unknown or incomplete configuration schema")
    train = cfg["training"]
    if any(train[k] != 1 for k in ("microbatch", "effective_batch", "accumulation_steps")):
        raise ValueError("This protocol requires one table per update, without accumulation")
    if cfg["stopping"]["window_updates"] % train["eval_interval"]:
        raise ValueError("Stopping window must contain whole evaluation intervals")
    if cfg["stopping"]["confirmation_rounds_per_check"] != 1:
        raise ValueError("Exactly one confirmation increment is permitted per check")
    if cfg["evaluation"]["precision"] != "fp32" or cfg["evaluation"]["primary_metric"] != "ce10":
        raise ValueError("Model selection requires FP32, ten-output cross entropy")
    if cfg["prior"]["max_classes"] > cfg["model"]["num_outputs"]:
        raise ValueError("Generated classes exceed model output capacity")
    if cfg["runtime"] != {"tf32": False, "torch_compile": False, "mha_fastpath": False,
                          "deterministic_algorithms": True}:
        raise ValueError("Unsupported runtime configuration")
    return cfg


def task_seeds(master, stream, task_id=0):
    if stream not in STREAMS or task_id < 0:
        raise ValueError("Invalid seed stream or task id")
    seq = np.random.SeedSequence([master, STREAMS[stream], task_id])
    return [int(x) for x in seq.generate_state(3, dtype=np.uint32)]


def seed_cpu(seeds):
    random.seed(seeds[0])
    np.random.seed(seeds[1])
    # CPU generator only: task preparation must not reset CUDA model randomness.
    torch.random.default_generator.manual_seed(seeds[2])


def rng_state():
    return {"python": random.getstate(), "numpy": np.random.get_state(),
            "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None}


def restore_rng(state):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"].cpu())
    if state["cuda"] is not None:
        torch.cuda.set_rng_state_all([s.cpu() for s in state["cuda"]])


def configure_torch():
    # Keep the training controller's CPU work consistent with the one-thread workers.
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True)
    # Keep need_weights=False on the public SDPA path, also for FP32 inference.
    torch.backends.mha.set_fastpath_enabled(False)


def runtime_info():
    versions = {}
    for name in ["torch", "numpy", "scipy", "scikit-learn", "xgboost", "schedulefree",
                 "pandas", "openml", "PyYAML", "tabicl"]:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    installed = {distribution.metadata["Name"]: distribution.version
                 for distribution in importlib.metadata.distributions()}
    return {"python": platform.python_version(), "platform": platform.platform(),
            "packages": versions, "installed_distributions": dict(sorted(installed.items())),
            "cuda": torch.version.cuda,
            "cuda_allocator_config": {name: os.environ.get(name) for name in
                                      ("PYTORCH_ALLOC_CONF", "PYTORCH_CUDA_ALLOC_CONF")},
            "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
            "gpu": torch.cuda.get_device_name() if torch.cuda.is_available() else None}


def source_files():
    paths = [ROOT / "pyproject.toml"]
    for folder, suffixes in [("src", {".py", ".json", ".txt", ".patch"}),
                             ("tests", {".py"}),
                             ("configs", {".yaml", ".json"}),
                             ("scripts", {".py", ".sh"}),
                             ("environment", {".in", ".lock"})]:
        paths.extend(p for p in (ROOT / folder).rglob("*") if p.suffix in suffixes and p.is_file())
    return sorted(paths)


def code_identity():
    return {p.relative_to(ROOT).as_posix(): file_hash(p) for p in source_files()}


def revision_record(identity):
    """Bind an optional Git revision to the exact files deployed for this run."""
    source_sha256 = digest(identity)
    deployed = ROOT / "deployment-revision.json"
    if deployed.exists():
        record = read_json(deployed)
        if record["source_sha256"] != source_sha256:
            raise ValueError("Deployment revision does not match the executing source files")
        return record
    commit = subprocess.run(["git", "rev-parse", "--verify", "HEAD"], cwd=ROOT,
                            capture_output=True, check=False)
    status = subprocess.run(["git", "status", "--porcelain"], cwd=ROOT,
                            capture_output=True, check=False)
    return {"git_commit": commit.stdout.decode().strip() if commit.returncode == 0 else None,
            "git_dirty": bool(status.stdout) if status.returncode == 0 else None,
            "source_sha256": source_sha256}


def capture_code(directory):
    directory = Path(directory)
    identity = code_identity()
    with tarfile.open(directory / "source.tar.gz", "w:gz") as archive:
        for relative in identity:
            archive.add(ROOT / relative, arcname=relative)
    write_json(directory / "source_manifest.json", identity)
    write_json(directory / "revision.json", revision_record(identity))
    for command, filename in [(["git", "status", "--short"], "git-status.txt"),
                              (["git", "diff", "--binary"], "git-diff.patch")]:
        result = subprocess.run(command, cwd=ROOT, capture_output=True, check=False)
        (directory / filename).write_bytes(result.stdout)
    return digest(identity)


def verify_vendor():
    base = Path(__file__).parent / "vendor"
    manifest = read_json(base / "sources.json")
    for name, item in manifest.items():
        for f in item["files"]:
            if file_hash(base / name / f["file"]) != f["sha256"]:
                raise ValueError(f"Official source hash mismatch: {name}/{f['file']}")
    return manifest
