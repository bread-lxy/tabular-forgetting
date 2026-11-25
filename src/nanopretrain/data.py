from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np

from .common import digest, file_hash, read_json, runtime_info, write_json
from .prior import data_identity, table_stream


def save_table(path, table):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with tmp.open("wb") as f:
        np.savez_compressed(f, X=table["X"], y=table["y"],
                            context_rows=np.int64(table["context_rows"]),
                            metadata=json.dumps(table["metadata"]))
    os.replace(tmp, path)


def load_table(path):
    with np.load(path, allow_pickle=False) as data:
        return {"X": data["X"], "y": data["y"], "context_rows": int(data["context_rows"]),
                "metadata": json.loads(str(data["metadata"]))}


def prepare_tables(cfg, directory, stream, count):
    if stream not in ("validation", "test", "stop_confirmation", "preflight"):
        raise ValueError("Only fixed evaluation/preflight data may be archived here")
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    manifest_path = directory / "manifest.json"
    manifest = {"stream": stream, "data_identity": data_identity(cfg), "tables": [],
                "generation_environment": runtime_info()}
    if manifest_path.exists():
        manifest = read_json(manifest_path)
        if manifest["stream"] != stream or manifest["data_identity"] != data_identity(cfg):
            raise ValueError("Existing data uses a different seed, prior or role")
        if len(manifest["tables"]) > count:
            raise ValueError("Refusing to shrink an existing fixed dataset")
    start = len(manifest["tables"])
    for item in manifest["tables"]:
        if file_hash(directory / item["file"]) != item["file_sha256"]:
            raise ValueError(f"Fixed table checksum mismatch: {item['file']}")
    if start < count:
        with table_stream(cfg, stream, start, count - start) as tables:
            for table in tables:
                task_id = table["metadata"]["task_id"]
                filename = f"{task_id:08d}.npz"
                save_table(directory / filename, table)
                manifest["tables"].append({"task_id": task_id, "file": filename,
                                            "file_sha256": file_hash(directory / filename),
                                            "table_sha256": table["metadata"]["sha256"]})
                if (task_id + 1) % 100 == 0 or task_id + 1 == count:
                    write_json(manifest_path, manifest)
                    print(f"{stream}: {task_id + 1}/{count}", flush=True)
    manifest["count"] = count
    manifest["identity"] = digest({k: manifest[k] for k in ("stream", "data_identity", "tables")})
    write_json(manifest_path, manifest)
    return manifest


class FixedTables:
    def __init__(self, directory, cfg, stream, expected_count=None, confirmation_prefix=False):
        self.directory = Path(directory)
        self.manifest = read_json(self.directory / "manifest.json")
        m = self.manifest
        if m["stream"] != stream or m["data_identity"] != data_identity(cfg):
            raise ValueError("Fixed table role or configuration mismatch")
        if confirmation_prefix:
            if stream != "stop_confirmation" or expected_count is None or not 0 < expected_count <= len(m["tables"]):
                raise ValueError("Only a saved stop-confirmation prefix may be restored")
            # An interrupted append may leave extra complete or partial tables in the pool.
            # The restored checkpoint controls how many previously accepted tables are used.
            m = {**m, "tables": m["tables"][:expected_count], "count": expected_count}
            m["identity"] = digest({k: m[k] for k in ("stream", "data_identity", "tables")})
            self.manifest = m
        if expected_count is not None and len(m["tables"]) != expected_count:
            raise ValueError("Fixed table count mismatch")
        if m.get("count") != len(m["tables"]):
            raise ValueError("Incomplete fixed dataset")
        if m.get("identity") != digest({k: m[k] for k in ("stream", "data_identity", "tables")}):
            raise ValueError("Fixed dataset manifest identity mismatch")
        if [t["task_id"] for t in m["tables"]] != list(range(len(m["tables"]))):
            raise ValueError("Fixed task indices are not complete and ordered")
        for item in m["tables"]:
            if file_hash(self.directory / item["file"]) != item["file_sha256"]:
                raise ValueError("Fixed data checksum mismatch")

    def __len__(self):
        return len(self.manifest["tables"])

    def __iter__(self):
        for item in self.manifest["tables"]:
            yield load_table(self.directory / item["file"])
