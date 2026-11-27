"""Prepared inference comparison. Run only after explicit user approval."""
from pathlib import Path
import argparse
import json
import time
import types
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import log_loss, roc_auc_score
from nanopretrain.common import capture_code, file_hash, load_config, read_json, runtime_info, write_json
from nanopretrain.evaluation import prediction_code_identity
from nanopretrain.model import make_model, predict_logits
from nanopretrain.real_data import ContextPreprocessor
from nanopretrain.training import load_inference
from nanopretrain.vendor.nanotabpfn.model import FeatureEncoder

ROOT=Path(__file__).resolve().parents[2]
FOLDS=[(363620,0,0),(363620,0,1),(363711,0,0),(363711,0,2),
       (363711,1,1),(363711,3,1),(363711,5,1),(363711,7,1)]


def main(output):
    if output.exists():raise ValueError('Use a new diagnostic output directory')
    if not torch.cuda.is_available():raise RuntimeError('This prepared run requires an approved CUDA GPU')
    free,total=torch.cuda.mem_get_info()
    if free<20*1024**3:raise RuntimeError('At least 20 GiB free GPU memory required for the unchanged evaluation dimensions')
    run=ROOT/'runs/pretrain-42-finite'
    cfg=load_config(run/'config.yaml')
    expected=read_json(run/'W0.json')['sha256']
    assert file_hash(run/'W0.pt')==expected
    model=make_model(cfg,'cuda')
    load_inference(model,run/'W0.pt')
    corrected_forward=model.feature_encoder.forward
    original_forward=types.MethodType(FeatureEncoder.forward,model.feature_encoder)
    original_state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
    output.mkdir(parents=True)
    write_json(output/'identity.json',{'W0_sha256':expected,'config_sha256':file_hash(run/'config.yaml'),
        'script_sha256':file_hash(Path(__file__)),'environment':runtime_info(),
        'source_identity':capture_code(output),'prediction_code_identity':prediction_code_identity(),
        'scope':'diagnostic inference only; original artifacts and model code are not overwritten',
        'folds':FOLDS,'query_batch_size':cfg['real_evaluation']['query_batch_size']})
    results=[]
    for tid,repeat,fold in FOLDS:
        directory=ROOT/f'DataSet/real38/{tid}'
        meta=read_json(directory/'manifest.json')
        frame=pd.read_parquet(directory/'X.parquet')
        y=np.load(directory/'y.npy',allow_pickle=False)
        stem=f'repeat-{repeat:02d}-fold-{fold}'
        split=directory/f'{stem}.npz'
        with np.load(split,allow_pickle=False) as d:context,query=d['context'],d['query']
        p=ContextPreprocessor(meta['categorical']).fit(frame.iloc[context])
        features=np.concatenate([p.transform(frame.iloc[context]),p.transform(frame.iloc[query])])
        stored_path=run/f'final-evaluation/real38/{tid}/{stem}-predictions.npz'
        stored_hash=file_hash(stored_path)
        with np.load(stored_path,allow_pickle=False) as d:
            stored=d['probabilities']; assert np.array_equal(d['row_ids'],query)
        row={'task_id':tid,'repeat':repeat,'fold':fold,'split_sha256':file_hash(split),
             'original_prediction_sha256':stored_hash}
        sample=torch.as_tensor(features[:len(context)+min(128,len(query))],device='cuda').unsqueeze(0).unsqueeze(-1)
        c=sample[:,:len(context)]
        mean=torch.mean(c,dim=1,keepdim=True)
        std=torch.std(c,dim=1,keepdim=True)+1e-20
        constant=c.amin(dim=1,keepdim=True)==c.amax(dim=1,keepdim=True)
        distorted=constant & (mean!=c[:,:1])
        row['cuda_constant_normalization']=[{
            'column':str(frame.columns[j]),'value':float(c[0,0,j,0]),
            'mean':float(mean[0,0,j,0]),'std_with_epsilon':float(std[0,0,j,0]),
            'original_normalized_value':float(torch.clamp((c[0,0,j,0]-mean[0,0,j,0])/std[0,0,j,0],-100,100))}
            for j in torch.nonzero(distorted[0,0,:,0]).flatten().tolist()]
        del sample,c,mean,std,constant,distorted
        for variant in ['original','constant_statistics']:
            model.feature_encoder.forward=(original_forward if variant=='original' else corrected_forward)
            started=time.perf_counter()
            torch.cuda.reset_peak_memory_stats()
            logits=predict_logits(model,features,y[context],'cuda',cfg['real_evaluation']['query_batch_size'])
            probabilities=torch.softmax(logits[:,:meta['classes']].double(),dim=-1).numpy()
            score=(roc_auc_score(y[query],probabilities[:,1]) if meta['classes']==2 else
                   log_loss(y[query],probabilities,labels=np.arange(meta['classes'])))
            filename=f'{tid}-{stem}-{variant}.npz'
            np.savez_compressed(output/filename,row_ids=query,y_true=y[query],probabilities=probabilities)
            row[variant]={'score':float(score),'seconds':time.perf_counter()-started,
                'max_abs_difference_from_stored':float(np.max(np.abs(probabilities-stored))),
                'peak_allocated_bytes':torch.cuda.max_memory_allocated(),
                'file':filename,'sha256':file_hash(output/filename)}
        assert file_hash(stored_path)==stored_hash
        results.append(row)
        write_json(output/f'{tid}-{stem}.json',row)
        print(json.dumps(row),flush=True)
    model.feature_encoder.forward=corrected_forward
    assert all(torch.equal(original_state[k],v.detach().cpu()) for k,v in model.state_dict().items())
    assert file_hash(run/'W0.pt')==expected
    write_json(output/'summary.json',{'W0_sha256':expected,'weights_unchanged':True,
        'formal_predictions_unchanged':True,'training_updates':0,'folds':results})


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    main(args.output.resolve())
