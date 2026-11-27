"""Package verified metadata corrections, preserving original release assets."""
from pathlib import Path
import hashlib
import json
import subprocess
import tarfile

ROOT=Path(__file__).resolve().parents[2]
REPAIR=Path(__file__).resolve().parent
DEST=ROOT/'runs/delivery-metadata-20261127'
DEST.mkdir(exist_ok=True)
manifest=json.loads((REPAIR/'manifest.json').read_text(encoding='utf-8'))
assert manifest['status']=='applied_and_verified'


def sha(path):
    with open(path,'rb') as handle:return hashlib.file_digest(handle,'sha256').hexdigest()


files=[p for p in REPAIR.rglob('*') if p.is_file() and '__pycache__' not in p.parts]
for item in manifest['records']:
    path=ROOT/manifest['run']/'final-evaluation'/item['file']
    assert sha(path)==item['corrected_sha256']
    files.append(path)
files.append(ROOT/manifest['run']/'final-evaluation/preprocessing-repair.json')
files=sorted(set(files))
inventory={p.relative_to(ROOT).as_posix():sha(p) for p in files}
archive_path=DEST/'preprocessing-correction-20261127.tar.gz'
if archive_path.exists():raise ValueError('Correction archive already exists; inspect before changing')
with tarfile.open(archive_path,'w:gz') as archive:
    for p in files:archive.add(p,arcname=p.relative_to(ROOT).as_posix(),recursive=False)
with tarfile.open(archive_path,'r:gz') as archive:
    members=[m for m in archive.getmembers() if m.isfile()]
    assert len(members)==len(inventory)
    for member in members:
        assert hashlib.sha256(archive.extractfile(member).read()).hexdigest()==inventory[member.name]
result={'base_release':'nanotabpfn-w0-20261126','correction_commit':subprocess.check_output(
    ['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),'W0_sha256':manifest['W0_sha256'],
    'repair_manifest_sha256':sha(REPAIR/'manifest.json'),
    'archive':{'file':archive_path.name,'bytes':archive_path.stat().st_size,'sha256':sha(archive_path)},
    'files':inventory,'files_verified':len(inventory),
    'application':'After verifying the correction archive, extract into the previously unpacked project root. Only canonical preprocessing JSON records are replaced; predictions and W0 are unchanged. Originals and corrected copies are both retained in runs/preprocessing-repair-20261127.',
    'source':'Exact corrected source is in runs/preprocessing-repair-20261127/source.tar.gz; training source remains the original archived version.'}
record_path=DEST/'metadata-correction-manifest-20261127.json'
record_path.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
(DEST/'metadata-correction-SHA256SUMS-20261127.txt').write_text(
    f'{sha(archive_path)}  {archive_path.name}\n{sha(record_path)}  {record_path.name}\n',encoding='ascii')
print(json.dumps({k:v for k,v in result.items() if k!='files'},ensure_ascii=False))
