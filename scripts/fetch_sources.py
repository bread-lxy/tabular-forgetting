"""Download only pinned public sources; preserve original bytes and reviewed patches."""
from __future__ import annotations

import difflib
import hashlib
import io
import json
from pathlib import Path
import tarfile
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
VENDOR = ROOT / "src/nanopretrain/vendor"
SOURCES = {
    "nanotabpfn": ("automl/nanoTabPFN", "6071eec58a1a3225854480125001d5a62e279f6d"),
    "tabicl_prior": ("soda-inria/tabicl", "c4cd0d02feef7a8440bd7f656aa8f356a6ce0982"),
}


def main():
    manifest = {}
    VENDOR.mkdir(parents=True, exist_ok=True)
    (VENDOR / "__init__.py").touch()
    for name, (repo, commit) in SOURCES.items():
        url = f"https://codeload.github.com/{repo}/tar.gz/{commit}"
        archive = urllib.request.urlopen(url, timeout=120).read()
        target = VENDOR / name
        target.mkdir(exist_ok=True)
        records = []
        with tarfile.open(fileobj=io.BytesIO(archive), mode="r:gz") as tf:
            for member in tf.getmembers():
                relative = member.name.partition("/")[2]
                selected = (name == "nanotabpfn" and relative == "model.py") or (
                    name == "tabicl_prior" and relative.startswith("src/tabicl/prior/")
                    and relative.endswith(".py") and "/" not in relative.removeprefix("src/tabicl/prior/")
                )
                license_file = relative.upper() in ("LICENSE", "LICENSE.TXT", "LICENSE.MD")
                if not member.isfile() or not (selected or license_file):
                    continue
                original = tf.extractfile(member).read()
                filename = "LICENSE.txt" if license_file else Path(relative).name
                content = original
                if name == "tabicl_prior" and filename == "tree_scm.py":
                    # Restrict inner parallelism; generation algorithms remain upstream.
                    content = original.replace(b"n_jobs=-1", b"n_jobs=1")
                    if content == original:
                        raise RuntimeError("Pinned TreeSCM patch no longer matches")
                    patch = "".join(difflib.unified_diff(
                        original.decode().splitlines(True), content.decode().splitlines(True),
                        fromfile="upstream/tree_scm.py", tofile="local/tree_scm.py"))
                    (target / "resource_threads.patch").write_text(patch, encoding="utf-8", newline="\n")
                path = target / filename
                if path.exists() and path.read_bytes() != content:
                    raise RuntimeError(f"Refusing to replace edited source: {path}")
                path.write_bytes(content)
                records.append({"file": filename, "source_path": relative,
                                "upstream_sha256": hashlib.sha256(original).hexdigest(),
                                "sha256": hashlib.sha256(content).hexdigest()})
        if not any(r["file"] == "LICENSE.txt" for r in records):
            raise RuntimeError(f"Missing upstream license: {repo}")
        (target / "__init__.py").touch(exist_ok=True)
        manifest[name] = {"repository": f"https://github.com/{repo}", "commit": commit,
                          "archive_url": url, "archive_sha256": hashlib.sha256(archive).hexdigest(),
                          "files": records}
        print(f"{name}: {len(records)} source/license files verified")
    (VENDOR / "sources.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
