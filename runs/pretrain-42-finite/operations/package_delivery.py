"""Package completed research artifacts and preserve their file hashes."""
from pathlib import Path
import hashlib
import json
import shutil
import subprocess
import tarfile

root = Path(__file__).resolve().parents[3]
run = root / "runs/pretrain-42-finite"
destination = root / "runs/delivery-20261126"
destination.mkdir(parents=True, exist_ok=True)

def read(path):
    return json.loads(path.read_text(encoding="utf-8"))

def sha256(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()

assert read(run / "status.json")["status"] == "completed"
assert read(run / "final-evaluation/evaluation-audit.json")["folds"] == 594
assert sha256(run / "W0.pt") == read(run / "W0.json")["sha256"]
assets = []

def register(path, role):
    record = {"file": path.name, "bytes": path.stat().st_size, "sha256": sha256(path), "role": role}
    assets.append(record)
    print(json.dumps(record), flush=True)

def archive(name, paths, role):
    target = destination / name
    with tarfile.open(target, "w:gz", compresslevel=1) as bundle:
        for path in sorted(set(paths)):
            bundle.add(path, arcname=path.relative_to(root).as_posix(), recursive=False)
    register(target, role)

def run_files(directory, excluded=()):
    resume = sorted((directory / "resume").glob("step-*.pt"))[-2:]
    for path in directory.rglob("*"):
        if not path.is_file():
            continue
        relative = path.relative_to(directory)
        if relative.parts[0] in excluded or path.name.endswith(("-backup.tar.gz", "-backup.json", ".tmp")):
            continue
        if relative.parts[0] == "resume" and path not in resume:
            continue
        yield path

for name in ("W0.pt", "W0.json"):
    target = destination / name
    shutil.copy2(run / name, target)
    register(target, "selected inference weights" if name.endswith(".pt") else "weight identity and runtime")
archive("pretraining-run-20261126.tar.gz",
        run_files(run, ("final-evaluation", "evaluation-monitor.jsonl", "final-evaluation-launch.json")),
        "complete training: code, configuration, logs, snapshots, two latest resume states and stopping data")
archive("initial-attempt-20261125.tar.gz", run_files(root / "runs/pretrain-42"),
        "original run, finite-value incident and recovery evidence")
evaluation_files = [path for path in (run / "final-evaluation").rglob("*") if path.is_file()]
evaluation_files += [run / "final-evaluation-launch.json", run / "evaluation-monitor.jsonl",
                     run / "launch-records/pretrain-42-finite-evaluation.log"]
assert all(path.is_file() for path in evaluation_files)
archive("evaluation-results-20261126.tar.gz", evaluation_files,
        "independent synthetic test and all 594 real folds, predictions, preprocessing and audit")
verification = []
for directory in ("runs/preparation-20261125", "runs/launch-preparation-20261125", "runs/finite-fix-preflight"):
    verification.extend(path for path in (root / directory).rglob("*")
                        if path.is_file() and "bundles" not in path.parts)
archive("verification-records-20261126.tar.gz", verification,
        "environment, offline data and CPU/GPU acceptance records, including failed checks")
prepared = root / "runs/preparation-20261125/bundles"
prepared_manifest = {entry["file"]: entry for entry in read(prepared / "manifest.json")}
for name, role in (("synthetic-evaluation.tar.gz", "fixed validation and independent test tables"),
                   ("real38-evaluation.tar.gz", "38 public datasets, official splits and saved contexts")):
    source = prepared / name
    assert sha256(source) == prepared_manifest[name]["sha256"]
    shutil.copy2(source, destination / name)
    register(destination / name, role)
revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()
manifest = {"artifact_revision": revision, "training_revision": read(run / "revision.json"),
            "W0_sha256": read(run / "W0.json")["sha256"], "assets": assets}
(destination / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
checksums = "".join(f"{entry['sha256']}  {entry['file']}\n" for entry in assets)
checksums += f"{sha256(destination / 'manifest.json')}  manifest.json\n"
(destination / "SHA256SUMS").write_text(checksums, encoding="ascii")
print(json.dumps({"assets": len(assets), "total_bytes": sum(entry["bytes"] for entry in assets)}))
