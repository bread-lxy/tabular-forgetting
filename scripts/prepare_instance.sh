#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
if [[ "$(uname -s)" != Linux || "$(uname -m)" != x86_64 ]]; then
  echo "This deployment lock targets Linux x86_64." >&2
  exit 1
fi
command -v nvidia-smi >/dev/null
PACKAGE_INDEX="${NANOPRETRAIN_PACKAGE_INDEX:-https://pypi.org/simple}"
if ! command -v python3 >/dev/null && [[ -x /root/miniconda3/bin/python ]]; then
  export PATH="/root/miniconda3/bin:$PATH"
fi
if ! command -v uv >/dev/null; then
  python3 -m venv .bootstrap
  .bootstrap/bin/python -m pip install --index-url "$PACKAGE_INDEX" --require-hashes -r environment/bootstrap-linux.lock
  UV="$PWD/.bootstrap/bin/uv"
else
  UV="$(command -v uv)"
fi
export UV_CACHE_DIR="$PWD/.cache/uv"
export UV_PYTHON_INSTALL_DIR="$PWD/.cache/python"
export OPENML_CACHE_DIR="$PWD/.cache/openml"
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
if [[ ! -x .venv/bin/python ]]; then
  # A supplied Python 3.12 interpreter is sufficient; uv downloads one if absent.
  "$UV" venv --python 3.12 .venv
fi
INDEX_ARGS=(--default-index https://pypi.org/simple)
if [[ "$PACKAGE_INDEX" != https://pypi.org/simple ]]; then
  # Every version and artifact hash is fixed; use PyPI when a mirror is not yet synchronized.
  INDEX_ARGS+=(--index "$PACKAGE_INDEX" --index-strategy unsafe-first-match)
fi
INSTALL_REQUIREMENTS=environment/requirements-linux.lock
if [[ -n "${NANOPRETRAIN_TORCH_MIRROR:-}" ]]; then
  .venv/bin/python - <<'PY'
import json
import os
from pathlib import Path
from urllib.parse import urlparse
mirror = os.environ['NANOPRETRAIN_TORCH_MIRROR'].rstrip('/')
parsed = urlparse(mirror)
if parsed.scheme != 'https' or parsed.username or parsed.password or parsed.query:
    raise ValueError('Use an HTTPS public mirror base URL without credentials or query parameters')
source = Path('environment/requirements-linux.lock').read_text()
original = 'https://download.pytorch.org/whl/'
if source.count(original) != 1:
    raise ValueError('Expected exactly one pinned PyTorch wheel URL')
Path('.cache/requirements-install.lock').write_text(source.replace(original, mirror + '/'))
Path('environment/install-transport.json').write_text(json.dumps({
    'pytorch_mirror': mirror, 'package_index': os.environ.get('NANOPRETRAIN_PACKAGE_INDEX'),
    'artifact_hashes_unchanged': True}, indent=2) + '\n')
PY
  INSTALL_REQUIREMENTS=.cache/requirements-install.lock
fi
"$UV" pip sync --python .venv/bin/python "${INDEX_ARGS[@]}" --require-hashes "$INSTALL_REQUIREMENTS"
"$UV" pip install --python .venv/bin/python --no-deps --no-build-isolation -e .
"$UV" pip check --python .venv/bin/python
.venv/bin/python -m nanopretrain.cli check-env --cuda --output environment/instance-check.json
echo "Environment installed and checked. Follow environment/README.md for CUDA preflight."
