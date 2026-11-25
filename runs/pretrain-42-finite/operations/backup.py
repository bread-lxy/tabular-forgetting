from pathlib import Path
import json,tarfile,io,hashlib,time
root=Path.cwd(); run=root/'runs/pretrain-42-finite'; started=time.perf_counter()
latest=json.loads((run/'latest.json').read_text()); state=json.loads((run/'status.json').read_text())
assert latest['step']==state['step'], 'Checkpoint metadata is changing; retry backup'
target=root/'runs/launch-logs/pretrain-42-finite-backup.tar.gz'
with tarfile.open(target,'w:gz',compresslevel=1) as archive:
    checkpoint=run/latest['file']
    assert hashlib.sha256(checkpoint.read_bytes()).hexdigest()==latest['sha256']
    archive.add(checkpoint,arcname=checkpoint.relative_to(root))
    for name,record in [('latest.json',latest),('status.json',state)]:
        data=(json.dumps(record,indent=2)+'\n').encode()
        item=tarfile.TarInfo('runs/pretrain-42-finite/'+name); item.size=len(data); item.mtime=int(time.time())
        archive.addfile(item,io.BytesIO(data))
    for p in sorted(run.rglob('*')):
        if not p.is_file() or 'resume' in p.relative_to(run).parts or p.name in ('latest.json','status.json') or p.name.endswith('.tmp'):
            continue
        if p.parent.name in ('snapshots','evaluations') and p.name.startswith('step-'):
            if int(p.stem.split('-')[1])>state['step']: continue
        archive.add(p,arcname=p.relative_to(root))
    for p in [root/'runs/launch-logs/pretrain-42-finite.log',root/'runs/launch-logs/monitor.jsonl',root/'runs/launch-logs/pretrain-42-finite-launch.json']:
        archive.add(p,arcname='runs/pretrain-42-finite/launch-records/'+p.name)
record={'step':state['step'],'bytes':target.stat().st_size,'sha256':hashlib.sha256(target.read_bytes()).hexdigest(),'seconds':round(time.perf_counter()-started,2)}
(root/'runs/launch-logs/pretrain-42-finite-backup.json').write_text(json.dumps(record,indent=2)+'\n')
print(json.dumps(record))
