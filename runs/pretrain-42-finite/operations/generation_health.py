from pathlib import Path
import json,math,statistics,collections
root=Path(__file__).resolve().parents[3]
old=root/'runs/pretrain-42';run=root/'runs/pretrain-42-finite'
old_names={p.name for p in (old/'logs').glob('*.jsonl')}
count=0;last=0;updates=0.0;wait=0.0;branches=collections.Counter();bad=[]
for p in (run/'logs').glob('*.jsonl'):
    if p.name in old_names:continue
    with p.open() as f:
        for line in f:
            if not line.endswith('\n'):continue
            r=json.loads(line)
            assert math.isfinite(r['loss']) and math.isfinite(r['gradient_norm'])
            count+=1;last=max(last,r['step']);updates+=r['update_seconds'];wait+=r['data_wait_seconds'];branches[r['table']['branch']]+=1
            if r['table']['nonfinite_rejections']:
                bad.append({'step':r['step'],'task_id':r['table']['task_id'],'rejections':r['table']['nonfinite_rejections'],'generation_attempts':r['table']['generation_attempts']})
report={'updates_since_resume':count,'last_step':last,'nonfinite_rejections':sum(x['rejections'] for x in bad),'affected_tasks':bad,'all_logged_losses_and_gradients_finite':True,'mean_update_seconds':updates/count,'mean_data_wait_seconds':wait/count,'branch_counts':dict(branches)}
(run/'generation-health.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(report))
state=json.loads((run/'status.json').read_text())
step=state['history'][-1]['step']
print((run/'evaluations'/f'stopping-{step:09d}.json').read_text())

