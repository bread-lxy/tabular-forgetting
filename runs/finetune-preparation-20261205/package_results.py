"""Archive the completed baseline and its preparation/audit evidence."""
from pathlib import Path
import hashlib
import json
import tarfile

ROOT = Path(__file__).resolve().parents[2]
delivery = ROOT / 'runs/delivery-w0-normalized-20261205'
delivery.mkdir(exist_ok=False)
archive_path = delivery / 'w0-normalized-evaluation-20261205.tar.gz'
files = []
for directory in (ROOT/'runs/w0-normalized-20261205', ROOT/'runs/finetune-preparation-20261205'):
    for path in sorted(directory.rglob('*')):
        if not path.is_file() or '__pycache__' in path.parts or path.suffix == '.tmp':
            continue
        if path.name in ('deployment.tar.gz','remote-results.tar.gz'):
            continue
        files.append(path)
def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()
records = [{'path':p.relative_to(ROOT).as_posix(),'bytes':p.stat().st_size,'sha256':sha(p)} for p in files]
with tarfile.open(archive_path,'w:gz') as archive:
    for path, record in zip(files,records,strict=True):
        archive.add(path,arcname=record['path'],recursive=False)
expected = {r['path']:r for r in records}
with tarfile.open(archive_path,'r:gz') as archive:
    members = archive.getmembers()
    assert len(members) == len(records)
    for member in members:
        assert member.isfile() and member.size == expected[member.name]['bytes']
        assert hashlib.file_digest(archive.extractfile(member),'sha256').hexdigest() == expected[member.name]['sha256']
archive_record = {'name':archive_path.name,'bytes':archive_path.stat().st_size,'sha256':sha(archive_path)}
manifest_path = delivery / 'w0-normalized-manifest-20261205.json'
manifest = {'archive':archive_record,'files':records,'all_archive_members_verified':True}
manifest_path.write_text(json.dumps(manifest,indent=2)+'\n',encoding='utf-8',newline='\n')
checksum_path = delivery / 'w0-normalized-SHA256SUMS-20261205.txt'
checksum_path.write_text('\n'.join(f'{sha(p)}  {p.name}' for p in (archive_path,manifest_path))+'\n',encoding='utf-8',newline='\n')
print(json.dumps({**archive_record,'members_verified':len(records)},indent=2))
