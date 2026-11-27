"""Verify the installed normalization repair on existing inputs, without W0 inference."""
from pathlib import Path
import time
import numpy as np
import pandas as pd
import torch
from nanopretrain.common import capture_code, digest, file_hash, load_config, read_json, write_json
from nanopretrain.model import normalize_features
from nanopretrain.prior import prior_snapshot
from nanopretrain.real_data import ContextPreprocessor

ROOT=Path(__file__).resolve().parents[2]
OUT=Path(__file__).resolve().parent
torch.set_num_threads(1)
assert not torch.cuda.is_available(), 'This check must use the local CPU-only environment'
started=time.perf_counter()
run=ROOT/'runs/pretrain-42-finite'
cfg=load_config(run/'config.yaml')
w0=read_json(run/'W0.json')
assert file_hash(run/'W0.pt')==w0['sha256']
assert digest(cfg)==w0['identity']['config']
assert prior_snapshot(cfg)==read_json(run/'generator.json')
source_identity=capture_code(OUT)
evaluation=run/'final-evaluation'
protected=[run/'W0.pt',run/'W0.json',run/'config.yaml',run/'generator.json']
protected += list(evaluation.rglob('*-predictions.npz'))
protected += [p for p in evaluation.glob('*') if p.is_file()]
before={p.relative_to(ROOT).as_posix():file_hash(p) for p in protected}
rows=[]
for task in read_json(ROOT/'DataSet/real38/manifest.json')['tasks']:
    tid=task['task_id']
    directory=ROOT/f'DataSet/real38/{tid}'
    meta=read_json(directory/'manifest.json')
    frame=pd.read_parquet(directory/'X.parquet')
    expected={(x['repeat'],x['fold']):x for x in read_json(
        ROOT/f'runs/bioresponse-audit-20261127/task-{tid}.json')}
    for split in meta['splits']:
        with np.load(directory/split['file'],allow_pickle=False) as d:
            context,query=d['context'],d['query']
        preprocessing=ContextPreprocessor(meta['categorical']).fit(frame.iloc[context])
        values=np.concatenate([preprocessing.transform(frame.iloc[context]),preprocessing.transform(frame.iloc[query])])
        x=torch.from_numpy(values).unsqueeze(0)
        raw=x.unsqueeze(-1)
        c=raw[:,:len(context)]
        mean=c.mean(dim=1,keepdim=True)
        std=c.std(dim=1,keepdim=True)+1e-20
        constant=(c.amin(dim=1,keepdim=True)==c.amax(dim=1,keepdim=True))[0,0,:,0]
        original=torch.clip((raw-mean)/std,min=-100,max=100)
        fixed=normalize_features(x,len(context))
        assert fixed.shape==original.shape
        assert torch.equal(fixed[:,:,~constant],original[:,:,~constant])
        assert bool((fixed[:,:len(context),constant]==0).all())
        context_changed=int((fixed[:,:len(context)]!=original[:,:len(context)]).any(dim=2).sum())
        query_changed=int((fixed[:,len(context):]!=original[:,len(context):]).any(dim=2).sum())
        e=expected[(split['repeat'],split['fold'])]
        assert context_changed==e['context_rows_changed'] and query_changed==e['query_rows_changed']
        rows.append({'task_id':tid,'repeat':split['repeat'],'fold':split['fold'],
                     'context_rows_changed':context_changed,'query_rows_changed':query_changed})
    print(f'CPU normalization verified: task {tid}',flush=True)
assert all(file_hash(ROOT/path)==expected for path,expected in before.items())
write_json(OUT/'protected-files.json',before)
write_json(OUT/'folds.json',rows)
result={'device':'cpu','torch_version':torch.__version__,'source_identity':source_identity,
        'W0_sha256':w0['sha256'],'config_identity':digest(cfg),'generator_snapshot_equal':True,
        'folds':len(rows),'affected_folds':sum(bool(r['context_rows_changed'] or r['query_rows_changed']) for r in rows),
        'all_context_constants_normalized_to_zero':True,'all_nonconstant_columns_bitwise_unchanged':True,
        'all_features_and_rows_preserved':True,'all_original_predictions_and_results_unchanged':True,
        'W0_loaded':False,'model_prediction_calls':0,'training_updates':0,'GPU_used':False,
        'seconds':time.perf_counter()-started}
write_json(OUT/'audit.json',result)
print(result,flush=True)
