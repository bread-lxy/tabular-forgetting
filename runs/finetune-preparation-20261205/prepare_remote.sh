#!/usr/bin/env bash
set -euo pipefail
cd /root/autodl-tmp/nanotabpfn-finetune-20261205
previous=/root/autodl-tmp/nanotabpfn-public-20261204
uv="$previous/.venv/bin/uv"
export UV_CACHE_DIR="$previous/.cache/uv"
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
mkdir -p .cache runs/finetune-preparation-20261205
if [[ ! -x .venv/bin/python ]]; then
  "$uv" venv --python "$previous/.venv/bin/python" .venv
fi
.venv/bin/python - <<'PY'
from pathlib import Path
source = Path('environment/requirements-linux.lock').read_text()
Path('.cache/requirements-install.lock').write_text(source.replace(
    'https://download.pytorch.org/whl/', 'https://mirrors.aliyun.com/pytorch-wheels/'))
PY
"$uv" pip sync --python .venv/bin/python --require-hashes \
  --default-index https://pypi.org/simple --index https://pypi.tuna.tsinghua.edu.cn/simple \
  --index-strategy unsafe-first-match .cache/requirements-install.lock
"$uv" pip install --python .venv/bin/python --no-deps --no-build-isolation -e .
"$uv" pip check --python .venv/bin/python
cp -a "$previous/DataSet" ./
.venv/bin/python - <<'PY'
from pathlib import Path
import hashlib, json
from nanopretrain.common import runtime_info, verify_vendor, write_json
verify_vendor()
items = json.loads(Path('deployment-inputs.json').read_text())
for item in items:
    with Path(item['path']).open('rb') as stream:
        actual = hashlib.file_digest(stream, 'sha256').hexdigest()
    if actual != item['sha256']:
        raise ValueError(f"Input checksum mismatch: {item['path']}")
write_json('runs/finetune-preparation-20261205/remote-environment.json', {
    'environment': runtime_info(), 'verified_input_files': len(items),
    'all_input_hashes_matched': True, 'training_updates': 0,
    'package_versions_and_hashes': 'environment/requirements-linux.lock',
    'pytorch_transport': 'https://mirrors.aliyun.com/pytorch-wheels/',
    'package_index': 'https://pypi.tuna.tsinghua.edu.cn/simple',
})
PY
.venv/bin/python -m pytest tests/test_normalization.py tests/test_evaluation_identity.py \
  tests/test_provenance.py tests/test_real_data.py -q --tb=short \
  --junitxml=runs/finetune-preparation-20261205/tests.xml
.venv/bin/python scripts/evaluate_fixed_baseline.py --help
