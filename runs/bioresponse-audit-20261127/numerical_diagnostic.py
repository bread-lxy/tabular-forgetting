"""User-authorized CPU normalization diagnostics; no model loading or inference."""
from pathlib import Path
import hashlib
import json
import time
import numpy as np
import pandas as pd
import torch
from nanopretrain.common import file_hash, read_json, write_json
from nanopretrain.real_data import ContextPreprocessor

ROOT=Path(__file__).resolve().parents[2]
OUT=Path(__file__).resolve().parent
torch.set_num_threads(1)


def inspect_task(task):
    tid=task['task_id']
    directory=ROOT/f'DataSet/real38/{tid}'
    manifest=read_json(directory/'manifest.json')
    frame=pd.read_parquet(directory/'X.parquet')
    records=[]
    for split in manifest['splits']:
        with np.load(directory/split['file'],allow_pickle=False) as data:
            context,query=data['context'],data['query']
        preprocessing=ContextPreprocessor(manifest['categorical']).fit(frame.iloc[context])
        c=torch.from_numpy(preprocessing.transform(frame.iloc[context])).unsqueeze(0).unsqueeze(-1)
        q=torch.from_numpy(preprocessing.transform(frame.iloc[query])).unsqueeze(0).unsqueeze(-1)
        # Exact operations in the pinned FeatureEncoder before its learned linear layer.
        mean=torch.mean(c,dim=1,keepdim=True)
        std=torch.std(c,dim=1,keepdim=True)+1e-20
        constant=torch.amin(c,dim=1,keepdim=True)==torch.amax(c,dim=1,keepdim=True)
        original_context=torch.clip((c-mean)/std,min=-100,max=100)
        original_query=torch.clip((q-mean)/std,min=-100,max=100)
        # Diagnostic counterfactual only. Nonconstant columns keep original operations.
        exact_mean=torch.where(constant,c[:,:1],mean)
        exact_std=torch.where(constant,torch.full_like(std,1e-20),std)
        corrected_context=torch.clip((c-exact_mean)/exact_std,min=-100,max=100)
        corrected_query=torch.clip((q-exact_mean)/exact_std,min=-100,max=100)
        mask=constant[0,0,:,0]
        assert torch.equal(original_context[:,:,~mask],corrected_context[:,:,~mask])
        assert torch.equal(original_query[:,:,~mask],corrected_query[:,:,~mask])
        assert bool((corrected_context[:,:,mask]==0).all())
        erroneous=mask & (original_context[0,0,:,0]!=0)
        details=[]
        for j in torch.nonzero(erroneous).flatten().tolist():
            details.append({'column':str(frame.columns[j]),'value':float(c[0,0,j,0]),
                'fp32_mean':float(mean[0,0,j,0]),'mean_residual':float(mean[0,0,j,0]-c[0,0,j,0]),
                'std_with_epsilon':float(std[0,0,j,0]),
                'original_context_normalized_value':float(original_context[0,0,j,0]),
                'corrected_context_normalized_value':float(corrected_context[0,0,j,0]),
                'query_original_range':[float(original_query[0,:,j,0].min()),float(original_query[0,:,j,0].max())],
                'query_corrected_range':[float(corrected_query[0,:,j,0].min()),float(corrected_query[0,:,j,0].max())],
                'query_values_equal_context_constant':int((q[0,:,j,0]==c[0,0,j,0]).sum())})
        changed_context=int((original_context!=corrected_context).any(dim=2).sum())
        changed_query=int((original_query!=corrected_query).any(dim=2).sum())
        records.append({'task_id':tid,'name':manifest['name'],'repeat':split['repeat'],'fold':split['fold'],
            'split_sha256':split['sha256'],'context_rows':len(context),'query_rows':len(query),
            'constant_columns':int(mask.sum()),'erroneous_constant_columns':int(erroneous.sum()),
            'context_rows_changed':changed_context,'query_rows_changed':changed_query,
            'nonconstant_columns_bitwise_equal':True,'details':details})
    return records


started=time.perf_counter()
suite=read_json(ROOT/'DataSet/real38/manifest.json')
tasks=sorted(suite['tasks'],key=lambda x:(x['task_id']!=363620,x['task_id']))
all_records=[]
for task in tasks:
    records=inspect_task(task)
    all_records.extend(records)
    write_json(OUT/f"task-{task['task_id']}.json",records)
    print(json.dumps({'task_id':task['task_id'],'folds':len(records),
                      'affected_folds':sum(r['erroneous_constant_columns']>0 for r in records)},ensure_ascii=False),flush=True)
affected=[r for r in all_records if r['erroneous_constant_columns']]
summary={'device':'cpu','torch_version':torch.__version__,'source_model_sha256':file_hash(
    ROOT/'src/nanopretrain/vendor/nanotabpfn/model.py'),'model_loaded':False,'model_predictions':0,'training_updates':0,
    'scope':'FP32 normalization arithmetic only; diagnostic correction is not installed in model code',
    'folds':len(all_records),'affected_folds':len(affected),
    'affected_tasks':sorted({r['task_id'] for r in affected}),
    'nonconstant_columns_bitwise_equal':True,'seconds':time.perf_counter()-started,
    'affected':[{'task_id':r['task_id'],'repeat':r['repeat'],'fold':r['fold'],'columns':r['erroneous_constant_columns']} for r in affected]}
write_json(OUT/'summary.json',summary)
print(json.dumps(summary,ensure_ascii=False),flush=True)
