"""Verify prepared artifacts and all context preprocessing without evaluating a model."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
import pandas as pd

from nanopretrain.common import ROOT, file_hash, load_config, read_json, runtime_info, verify_vendor, write_json
from nanopretrain.data import FixedTables
from nanopretrain.real_data import ContextPreprocessor, real_identity, validate_split, verify_real_task


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=ROOT / "configs/pretrain.yaml")
    parser.add_argument("--synthetic-data", type=Path, required=True)
    parser.add_argument("--real-data", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    cfg = load_config(args.config)
    verify_vendor()
    report = {"environment": runtime_info(), "synthetic": {}}
    identities = {}
    for stream in ("validation", "test"):
        tables = FixedTables(args.synthetic_data / stream, cfg, stream, cfg["evaluation"][f"{stream}_tables"])
        branches, requested_classes, actual_classes = Counter(), Counter(), Counter()
        features, contexts, seeds, hashes = [], [], set(), set()
        retries = 0
        for table in tables:
            X, y, c, m = table["X"], table["y"], table["context_rows"], table["metadata"]
            assert X.shape[0] == len(y) == 1024 and np.isfinite(X).all()
            assert 1 <= X.shape[1] <= 100 and 102 <= c <= 921
            assert np.array_equal(np.unique(y[:c]), np.unique(y[c:]))
            assert 2 <= len(np.unique(y)) <= 10
            computed = hashlib.sha256(X.tobytes() + y.tobytes() + np.int64(c).tobytes()).hexdigest()
            assert computed == m["sha256"] and m["stream"] == stream
            branches[m["branch"]] += 1
            requested_classes[m["requested_classes"]] += 1
            actual_classes[m["actual_classes"]] += 1
            features.append(X.shape[1])
            contexts.append(c)
            retries += m["generation_attempts"] - 1
            seeds.add(tuple(m["seeds"]))
            hashes.add(computed)
        assert len(seeds) == len(hashes) == len(tables)
        identities[stream] = (seeds, hashes)
        report["synthetic"][stream] = {
            "tables": len(tables), "identity": tables.manifest["identity"], "branches": dict(branches),
            "requested_classes": dict(requested_classes), "actual_classes": dict(actual_classes),
            "actual_features_range": [min(features), max(features)],
            "context_rows_range": [min(contexts), max(contexts)], "regenerations": retries,
            "manifest_sha256": file_hash(args.synthetic_data / stream / "manifest.json")}
    assert not identities["validation"][0] & identities["test"][0]
    assert not identities["validation"][1] & identities["test"][1]
    report["synthetic"]["disjoint_seeds_and_contents"] = True
    if args.real_data:
        suite = read_json(args.real_data / "manifest.json")
        assert suite["complete"] and suite["protocol_identity"] == real_identity(cfg)
        folds = 0
        for task in suite["tasks"]:
            directory = args.real_data / str(task["task_id"])
            m = verify_real_task(directory, cfg)
            assert file_hash(directory / "manifest.json") == task["manifest_sha256"]
            X = pd.read_parquet(directory / "X.parquet")
            y = np.load(directory / "y.npy", allow_pickle=False)
            assert list(X.columns) == m["columns"] and m["target"] not in X.columns
            for split in m["splits"]:
                with np.load(directory / split["file"], allow_pickle=False) as indices:
                    train, context, query = indices["train"], indices["context"], indices["query"]
                validate_split(train, query, context, y)
                preprocessing = ContextPreprocessor(m["categorical"]).fit(X.iloc[context])
                assert preprocessing.transform(X.iloc[context]).shape == (len(context), X.shape[1])
                assert preprocessing.transform(X.iloc[query]).shape == (len(query), X.shape[1])
                folds += 1
            print(f"audited task {task['task_id']}", flush=True)
        assert len(suite["tasks"]) == 38 and folds == 594
        report["real"] = {"tasks": 38, "folds": folds, "all_context_preprocessing_finite": True,
                          "manifest_sha256": file_hash(args.real_data / "manifest.json")}
    junit = ROOT / "runs/preparation-20261125/tests.xml"
    if junit.exists():
        report["tests"] = ET.parse(junit).find("testsuite").attrib
    report["complete_for_requested_inputs"] = True
    write_json(args.output, report)
    print({k: v for k, v in report.items() if k != "environment"})


if __name__ == "__main__":
    main()
