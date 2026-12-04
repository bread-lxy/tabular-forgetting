#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
export UV_CACHE_DIR="$PWD/.cache/uv"
mkdir -p .cache environment
# The mirror transports the exact PyTorch artifact used for the original W0.
# Its known SHA-256 remains mandatory; all other versions use the original lock.
.venv/bin/python - <<'PY'
from pathlib import Path
source = Path('environment/requirements-inference-linux.in').read_text()
source = source.replace('https://pypi.org/simple', 'https://pypi.tuna.tsinghua.edu.cn/simple')
source = source.replace('https://download.pytorch.org/whl/', 'https://mirrors.aliyun.com/pytorch-wheels/')
Path('.cache/requirements-inference-transport.in').write_text(source)
constraints = Path('environment/requirements-linux.lock').read_text()
constraints = constraints.replace('https://pypi.org/simple', 'https://pypi.tuna.tsinghua.edu.cn/simple')
constraints = constraints.replace('https://download.pytorch.org/whl/', 'https://mirrors.aliyun.com/pytorch-wheels/')
Path('.cache/original-versions-transport.lock').write_text(constraints)
PY
.venv/bin/uv pip compile .cache/requirements-inference-transport.in \
  --constraint .cache/original-versions-transport.lock --python .venv/bin/python \
  --generate-hashes --output-file .cache/requirements-inference-transport.lock
.venv/bin/uv pip install --python .venv/bin/python \
  --index-url https://pypi.tuna.tsinghua.edu.cn/simple --require-hashes -r \
  .cache/requirements-inference-transport.lock
.venv/bin/uv pip check --python .venv/bin/python
.venv/bin/python - <<'PY'
import json
from pathlib import Path
source = Path('.cache/requirements-inference-transport.lock').read_text()
source = source.replace('https://pypi.tuna.tsinghua.edu.cn/simple', 'https://pypi.org/simple')
source = source.replace('https://mirrors.aliyun.com/pytorch-wheels/', 'https://download.pytorch.org/whl/')
Path('environment/requirements-inference-linux.lock').write_text(source)
Path('environment/inference-install-transport.json').write_text(json.dumps({
    'pytorch_mirror': 'https://mirrors.aliyun.com/pytorch-wheels',
    'package_index': 'https://pypi.tuna.tsinghua.edu.cn/simple',
    'torch_sha256': '67e9b1054f435d33af6fa67343f93d73dc2d37013623672d6ffb24ce39b666c2',
    'original_versions_constraint': 'environment/requirements-linux.lock',
}, indent=2) + '\n')
PY
