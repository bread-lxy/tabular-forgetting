"""Describe existing raw inputs and split membership; no model or preprocessing fit."""
from pathlib import Path
import json
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[3]
OUT=Path(__file__).resolve().parent
records=[]
for tid in [363613,363630,363620,363683,363677,363711]:
    directory=ROOT/f'DataSet/real38/{tid}'
    manifest=json.loads((directory/'manifest.json').read_text(encoding='utf-8'))
    frame=pd.read_parquet(directory/'X.parquet')
    categorical=np.asarray(manifest['categorical'],dtype=bool)
    numeric=frame.iloc[:,~categorical].to_numpy(dtype=np.float64,na_value=np.nan)
    target=np.load(directory/'y.npy',allow_pickle=False)
    record=dict(task_id=tid,name=manifest['name'],class_counts=np.bincount(target).tolist(),
                class_labels=manifest['target_classes'],categorical_features=int(categorical.sum()),
                missing_fraction=float(frame.isna().to_numpy().mean()),folds=[])
    category_columns=np.array(frame.columns)[categorical].tolist()
    if tid==363677: category_columns=[]  # 1,617 binary columns; context class counts are handled elsewhere.
    for split in manifest['splits']:
        with np.load(directory/split['file'],allow_pickle=False) as data:
            context,query=data['context'],data['query']
        item=dict(repeat=split['repeat'],fold=split['fold'],unknown_categories={})
        any_unknown=np.zeros(len(query),dtype=bool)
        for column in category_columns:
            c,q=frame.iloc[context][column],frame.iloc[query][column]
            unknown=q.notna() & ~q.isin(c.dropna().unique())
            any_unknown|=unknown.to_numpy()
            item['unknown_categories'][column]=dict(context_unique=int(c.nunique()),all_unique=int(frame[column].nunique()),query_fraction=float(unknown.mean()))
        item['query_rows_with_any_unknown_category']=float(any_unknown.mean()) if category_columns else None
        if numeric.shape[1]:
            a,b=numeric[context].copy(),numeric[query].copy()
            empty=np.isnan(a).all(axis=0)
            a[:,empty]=0
            medians=np.nanmedian(a,axis=0)
            a=np.where(np.isnan(a),medians,a)
            b=np.where(np.isnan(b),medians,b)
            # Descriptive float64 statistics only; these are not newly evaluated model inputs.
            sd=a.std(axis=0,ddof=1)
            const=np.ptp(a,axis=0)==0
            z=np.abs((b-a.mean(axis=0))/(sd+1e-20))
            item['numeric']=dict(all_missing_context_columns=int(empty.sum()),constant_context_columns=int(const.sum()),
                query_rows_differing_from_context_constants=int(np.any(b[:,const]!=a[0,const],axis=1).sum()),
                query_rows_with_z_over_100=int((z>100).any(axis=1).sum()),
                max_z=float(z.max()),context_row_max_abs=float(np.abs(a).max()),
                z_over_100_columns=np.array(frame.columns)[~categorical][(z>100).any(axis=0)].tolist())
        record['folds'].append(item)
    records.append(record)
(OUT/'input_diagnostics.json').write_text(json.dumps(records,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
print('Saved raw-input descriptors; no model calls.')
