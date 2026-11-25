"""Create portable deployment/data archives without environments, caches or credentials."""
from __future__ import annotations

import argparse
from pathlib import Path
import tarfile

from nanopretrain.common import (ROOT, code_identity, file_hash, read_json,
                                revision_record, source_files, write_json)


def archive(path, files):
    with tarfile.open(path, "w:gz") as output:
        for file, relative in files:
            output.add(file, arcname=relative, recursive=False)
    return {"file": path.name, "bytes": path.stat().st_size, "sha256": file_hash(path)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--include-data", action="store_true")
    args = parser.parse_args()
    if args.include_data:
        for stream in ("validation", "test"):
            record = read_json(ROOT / "DataSet/pretraining" / stream / "manifest.json")
            if record.get("count") != 1000 or len(record["tables"]) != 1000:
                raise ValueError(f"Incomplete synthetic {stream} data")
        real = read_json(ROOT / "DataSet/real38/manifest.json")
        if not real.get("complete") or len(real["tasks"]) != 38 or real["fold_evaluations"] != 594:
            raise ValueError("The complete real evaluation data must be prepared before packaging")
    args.output.mkdir(parents=True, exist_ok=True)
    files = source_files() + [ROOT / "README.md", ROOT / "environment/README.md",
                              ROOT / "experiment/evaluation.md", ROOT / "docs/research-agreement.md"]
    provenance = args.output / "deployment-revision.json"
    write_json(provenance, revision_record(code_identity()))
    manifest = [archive(args.output / "nanotabpfn-deployment.tar.gz",
                        [(p, p.relative_to(ROOT).as_posix()) for p in files]
                        + [(provenance, "deployment-revision.json")])]
    if args.include_data:
        for name, directory in [("synthetic-evaluation", ROOT / "DataSet/pretraining"),
                                ("real38-evaluation", ROOT / "DataSet/real38")]:
            paths = sorted(p for p in directory.rglob("*") if p.is_file() and not p.name.endswith(".tmp"))
            if not paths:
                raise ValueError(f"No data prepared at {directory}")
            manifest.append(archive(args.output / f"{name}.tar.gz",
                                    [(p, p.relative_to(ROOT).as_posix()) for p in paths]))
    write_json(args.output / "manifest.json", manifest)
    print(manifest)


if __name__ == "__main__":
    main()
