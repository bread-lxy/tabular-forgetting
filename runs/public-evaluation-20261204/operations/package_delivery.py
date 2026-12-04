"""Archive the completed evaluation and verify each archived file."""
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import tarfile

root = Path(__file__).resolve().parents[3]
run = root / "runs/public-evaluation-20261204"
delivery = root / "runs/delivery-public-20261204"
delivery.mkdir(exist_ok=True)


def sha256(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


files = []
for dirname in ("public-reference-20261204", "public-preflight-20261204", "comparison", "operations"):
    for file in (run / dirname).rglob("*"):
        if file.is_file() and "__pycache__" not in file.parts:
            if dirname == "public-preflight-20261204" and file.name == "public-checkpoint.pth":
                continue
            files.append(file)
for name in ("evaluation.log", "evaluation-monitor.jsonl", "launch.json", "code-audit.json",
             "public-checkpoint-inspection.json", "artifact-README.md",
             "deployment/deployment.json", "deployment/input-manifest.json",
             "deployment/inference-install-transport.json", "deployment/install-final.log",
             "deployment/retrieval-audit.json"):
    files.append(run / name)
for name in ("evaluate_public_checkpoint.py", "compare_public_results.py", "plot_public_comparison.py",
             "monitor_public_evaluation.py", "prepare_public_evaluation.sh"):
    files.append(root / "scripts" / name)
for name in ("requirements-inference-linux.in", "requirements-inference-linux.lock"):
    files.append(root / "environment" / name)
files = sorted(set(files))
records = [{"path": f.relative_to(root).as_posix(), "bytes": f.stat().st_size, "sha256": sha256(f)}
           for f in files]
archive = delivery / "public-checkpoint-evaluation-20261204.tar.gz"
if archive.exists():
    raise FileExistsError("Preserve existing delivery archives; inspect before rebuilding")
with tarfile.open(archive, "w:gz", compresslevel=6) as tar:
    for file, record in zip(files, records, strict=True):
        tar.add(file, arcname=record["path"], recursive=False)
expected = {r["path"]: r for r in records}
with tarfile.open(archive, "r:gz") as tar:
    members = tar.getmembers()
    if len(members) != len(records) or {m.name for m in members} != set(expected):
        raise ValueError("Archive coverage mismatch")
    for member in members:
        with tar.extractfile(member) as f:
            actual = hashlib.file_digest(f, "sha256").hexdigest()
        if member.size != expected[member.name]["bytes"] or actual != expected[member.name]["sha256"]:
            raise ValueError(f"Archive content mismatch: {member.name}")
manifest = {"created_at": datetime.now(timezone.utc).isoformat(),
    "evaluation_source_commit": "9a18a0cdb622b5b23c48dcd140e28920af131704",
    "evaluation_scope": {"synthetic_test_tables": 1000, "real_tasks": 38, "real_folds": 594},
    "W0_inference_performed": False, "normalization": "original implementation matching saved W0",
    "archive": {"file": archive.name, "bytes": archive.stat().st_size, "sha256": sha256(archive)},
    "file_count": len(records), "all_archived_files_verified": True, "files": records}
manifest_path = delivery / "public-evaluation-manifest-20261204.json"
manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
(delivery / "public-evaluation-SHA256SUMS-20261204.txt").write_text(
    "".join(f"{sha256(p)}  {p.name}\n" for p in (archive, manifest_path)), encoding="utf-8")
print(json.dumps({k: v for k, v in manifest.items() if k != "files"}, indent=2))
