"""Descriptive review of saved results only: no model loading, fitting or inference."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from sklearn.metrics import log_loss, roc_auc_score, confusion_matrix, average_precision_score

ROOT = Path(__file__).resolve().parents[3]
RUN = ROOT / 'runs/pretrain-42-finite'
OUT = Path(__file__).resolve().parent


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def write(name, obj):
    (OUT / name).write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def sample_stats(values):
    a = np.asarray(values, dtype=float)
    return dict(n=len(a), mean=float(a.mean()), se=float(a.std(ddof=1) / np.sqrt(len(a))),
                median=float(np.median(a)), min=float(a.min()), max=float(a.max()))


def paired(start, end):
    a, b = np.asarray(start), np.asarray(end)
    delta = a - b
    se = delta.std(ddof=1) / np.sqrt(len(delta))
    return dict(n=len(a), start_mean=float(a.mean()), end_mean=float(b.mean()),
                mean_improvement=float(delta.mean()), se=float(se),
                relative_improvement=float(delta.mean()/a.mean()),
                relative_upper=float((delta.mean()+2*se)/a.mean()),
                tables_improved=int((delta > 0).sum()), tables_worsened=int((delta < 0).sum()))


def analyze_training():
    curve = pd.read_csv(RUN / 'figures/validation_curve.csv').set_index('step')
    blocks = pd.read_csv(RUN / 'figures/training_blocks.csv')
    summary = {'checkpoints': len(curve), 'ce_increases': int((curve.ce10.diff().dropna() > 0).sum()),
               'intervals': [], 'stopping_subsets': {}}
    for a,b in [(0,10000),(10000,100000),(100000,200000),(200000,300000),
                (250000,500000),(300000,400000),(400000,500000),(450000,500000),(490000,500000)]:
        q=blocks[(blocks.start_step>a)&(blocks.end_step<=b)]
        summary['intervals'].append(dict(start=a,end=b,start_ce=float(curve.loc[a,'ce10']),
            end_ce=float(curve.loc[b,'ce10']),relative_improvement=float(1-curve.loc[b,'ce10']/curve.loc[a,'ce10']),
            accuracy_gain=float(curve.loc[b,'accuracy']-curve.loc[a,'accuracy']),
            train_ce=float(q.train_ce10.mean()),clipping_fraction=float(q.clipping_fraction.mean())))
    vals={n:read(RUN / f'evaluations/step-{n:09d}.json') for n in [0,100000,250000,400000,500000]}
    summary['stopping_subsets']['fixed_validation'] = paired(vals[400000]['table_ce10'],vals[500000]['table_ce10'])
    extra=read(RUN/'evaluations/confirmation-000500000-2000.json')
    for name,sl in [('extra_first_1000',slice(0,1000)),('extra_second_1000',slice(1000,2000)),('extra_2000',slice(None))]:
        summary['stopping_subsets'][name] = paired(extra['start']['table_ce10'][sl],extra['end']['table_ce10'][sl])
    summary['stopping_subsets']['all_3000'] = paired(vals[400000]['table_ce10']+extra['start']['table_ce10'],vals[500000]['table_ce10']+extra['end']['table_ce10'])
    write('training_analysis.json', summary)
    return vals


def analyze_synthetic(vals):
    all_rows=[]
    summaries={}
    for stream,result in [('validation',vals[500000]),('test',read(RUN/'final-evaluation/synthetic_test.json'))]:
        manifest=read(ROOT/f'DataSet/pretraining/{stream}/manifest.json')
        for i,entry in enumerate(manifest['tables']):
            with np.load(ROOT/f'DataSet/pretraining/{stream}'/entry['file'], allow_pickle=False) as data:
                y,c=data['y'],int(data['context_rows'])
                meta=json.loads(str(data['metadata']))
            assert result['table_sha256'][i] == meta['sha256'] == entry['table_sha256']
            counts=np.bincount(y[:c],minlength=meta['actual_classes'])
            assert (counts > 0).all()
            context_probability=counts/counts.sum()
            row=dict(stream=stream,task_id=meta['task_id'],branch=meta['branch'],causal=meta['is_causal'],
                features=meta['actual_features'],classes=meta['actual_classes'],context=c,
                ce=result['table_ce10'][i],accuracy=result['table_accuracy'][i],
                frequency_ce=float(-np.log(context_probability[y[c:]]).mean()),
                majority_accuracy=float((y[c:]==counts.argmax()).mean()))
            if stream=='validation':
                for step in [0,100000,250000,400000]:
                    assert vals[step]['table_sha256'][i] == meta['sha256']
                    row[f'ce_{step}']=vals[step]['table_ce10'][i]
            all_rows.append(row)
        summaries[stream]={k:sample_stats(result[k]) for k in ['table_ce10','table_accuracy']}
    df=pd.DataFrame(all_rows)
    df['ce_gain_over_frequency']=df.frequency_ce-df.ce
    df['class_group']=np.where(df.classes==2,'2',np.where(df.classes<=4,'3-4','5-10'))
    df['context_group']=pd.cut(df.context,[0,307,512,716,1024],labels=['102-307','308-512','513-716','717-921']).astype(str)
    df['feature_group']=pd.cut(df.features,[0,25,50,75,100],labels=['1-25','26-50','51-75','76-100']).astype(str)
    df['mechanism']=np.where(df.branch=='tree_scm','tree',np.where(df.causal,'mlp_causal','mlp_noncausal'))
    grouped=[]
    for key in ['stream','mechanism','class_group','context_group','feature_group']:
        groupby=['stream'] if key=='stream' else ['stream',key]
        for labels,g in df.groupby(groupby,observed=True):
            labels=(labels,) if not isinstance(labels,tuple) else labels
            row=dict(stream=labels[0],group=key,value=labels[-1],tables=len(g),ce=float(g.ce.mean()),
                accuracy=float(g.accuracy.mean()),frequency_ce=float(g.frequency_ce.mean()),
                majority_accuracy=float(g.majority_accuracy.mean()),
                ce_gain_se=float(g.ce_gain_over_frequency.std(ddof=1)/np.sqrt(len(g))),
                tables_better_than_frequency=int((g.ce_gain_over_frequency>0).sum()))
            if labels[0]=='validation':
                row['last100k_relative_improvement']=float((g.ce_400000.mean()-g.ce.mean())/g.ce_400000.mean())
            grouped.append(row)
    df.to_csv(OUT/'synthetic_tables.csv',index=False)
    pd.DataFrame(grouped).to_csv(OUT/'synthetic_groups.csv',index=False)
    write('synthetic_analysis.json',summaries)


def analyze_real():
    tasks=pd.read_csv(RUN/'final-evaluation/real38_tasks.csv')
    rows=[]
    summaries=[]
    for task in tasks.to_dict('records'):
        task_id=task['task_id']
        directory=ROOT/f'DataSet/real38/{task_id}'
        manifest=read(directory/'manifest.json')
        y=np.load(directory/'y.npy',allow_pickle=False)
        classes=task['classes']
        counts=np.bincount(y,minlength=classes)
        recalls=[]
        pred_counts=[]
        for split in manifest['splits']:
            stem=Path(split['file']).stem
            meta=read(RUN/f'final-evaluation/real38/{task_id}/{stem}.json')
            with np.load(directory/split['file'],allow_pickle=False) as data:
                context,query=data['context'],data['query']
            with np.load(RUN/f'final-evaluation/real38/{task_id}/{stem}-predictions.npz',allow_pickle=False) as data:
                yt,prob=data['y_true'],data['probabilities']
                assert np.array_equal(query,data['row_ids']) and np.array_equal(y[query],yt)
            assert np.isfinite(prob).all() and np.allclose(prob.sum(1),1)
            cc=np.bincount(y[context],minlength=classes)
            cp=cc/cc.sum()
            pred=prob.argmax(1)
            cm=confusion_matrix(yt,pred,labels=np.arange(classes))
            recall=cm.diagonal()/cm.sum(1)
            pc=np.bincount(pred,minlength=classes)
            recalls.append(recall)
            pred_counts.append(pc)
            ll=float(log_loss(yt,prob,labels=np.arange(classes)))
            score=roc_auc_score(yt,prob[:,1]) if classes==2 else ll
            assert abs(score-meta['score'])<1e-12
            rows.append(dict(task_id=task_id,repeat=split['repeat'],fold=split['fold'],metric=meta['metric'],
                score=score,log_loss=ll,frequency_log_loss=float(-np.log(cp[yt]).mean()),
                accuracy=float((pred==yt).mean()),balanced_accuracy=float(recall.mean()),
                majority_accuracy=float((yt==cc.argmax()).mean()),context_rows=len(context),query_rows=len(query),
                context_minority_count=int(cc.min()),
                context_counts=json.dumps(cc.tolist()),recalls=json.dumps(recall.tolist()),prediction_counts=json.dumps(pc.tolist()),
                average_precision=float(average_precision_score(yt,prob[:,1])) if classes==2 else None,
                positive_query_fraction=float(yt.mean()) if classes==2 else None,
                max_probability_mean=float(prob.max(1).mean()),
                binary_positive_score_sd=float(prob[:,1].std()) if classes==2 else None))
        folds=pd.DataFrame([x for x in rows if x['task_id']==task_id])
        repeats=folds.groupby('repeat').mean(numeric_only=True)
        assert abs(repeats.score.mean()-task['score'])<1e-12
        summaries.append({**task,'class_counts':counts.tolist(),'class_labels':manifest['target_classes'],
            'categorical_features':sum(manifest['categorical']), 'repeat_scores':repeats.score.to_dict(),
            'repeat_min':float(repeats.score.min()),'repeat_max':float(repeats.score.max()),
            'fold_min':float(folds.score.min()),'fold_max':float(folds.score.max()),
            'fold_median':float(folds.score.median()),
            'frequency_log_loss':float(repeats.frequency_log_loss.mean()),'log_loss':float(repeats.log_loss.mean()),
            'relative_ll_gain':float(1-repeats.log_loss.mean()/repeats.frequency_log_loss.mean()),
            'accuracy':float(repeats.accuracy.mean()),'balanced_accuracy':float(repeats.balanced_accuracy.mean()),
            'majority_accuracy':float(repeats.majority_accuracy.mean()),'class_recalls':np.mean(recalls,axis=0).tolist(),
            'prediction_counts':np.sum(pred_counts,axis=0).tolist(),
            'context_minority_min':int(folds.context_minority_count.min()),'context_minority_max':int(folds.context_minority_count.max()),
            'context_rows_min':int(folds.context_rows.min()),'context_rows_max':int(folds.context_rows.max()),
            'average_precision':float(repeats.average_precision.mean()) if classes==2 else None})
    pd.DataFrame(rows).to_csv(OUT/'real_fold_diagnostics.csv',index=False)
    write('real_task_diagnostics.json',summaries)
    frame=pd.DataFrame(summaries)
    frame.drop(columns=['class_counts','class_labels','repeat_scores','class_recalls','prediction_counts']).to_csv(OUT/'real_task_diagnostics.csv',index=False)
    write('analysis_scope.json',{'input':'existing validation/stop/test losses; saved real predictions, labels and splits',
        'models_loaded':0,'models_fitted':0,'inference_calls':0,'new_experiments':0,
        'folds':len(rows),'tasks':len(summaries),
        'reference':'constant class probabilities from each existing context; no smoothing, all classes present',
        'aggregation':'fold mean within each repeat; repeat mean within each task; ranges are descriptive, not confidence intervals'})


def audit_metadata_records():
    counts={'folds':0,'numeric_statistics_reference_to_categorical':0,
            'folds_with_category_array_references':0,'affected_folds':0}
    examples=[]
    for path in (RUN/'final-evaluation/real38').glob('*/*.json'):
        metadata=read(path)['preprocessing']
        counts['folds']+=1
        wrong_numeric=(isinstance(metadata['numeric_statistics'],dict)
                       and metadata['numeric_statistics'].get('$ref')=='$/categorical')
        category_refs=[(i,x) for i,x in enumerate(metadata['categories']) if isinstance(x,dict) and '$ref' in x]
        counts['numeric_statistics_reference_to_categorical']+=int(wrong_numeric)
        counts['folds_with_category_array_references']+=bool(category_refs)
        counts['affected_folds']+=bool(wrong_numeric or category_refs)
        if (wrong_numeric or category_refs) and len(examples)<3:
            examples.append({'file':str(path.relative_to(ROOT)),
                'numeric_statistics':metadata['numeric_statistics'] if wrong_numeric else 'not affected',
                'category_reference_examples':category_refs[:3]})
    write('metadata_record_audit.json',{'counts':counts,'examples':examples,
        'finding':'Array-to-list temporaries are tracked by id in common.jsonable; reused object ids can emit invalid references.',
        'effect':'Evaluation calculates and saves predictions before serializing preprocessing metadata. This defect concerns saved metadata.',
        'repair_status':'Not repaired in this analysis-only review. Raw data, official/context row ids and source remain available.'})
    write('input_identity.json',{'W0_record':read(RUN/'W0.json'),
        'formal_evaluation_identity':read(RUN/'final-evaluation/identity.json'),
        'formal_evaluation_audit':str((RUN/'final-evaluation/evaluation-audit.json').relative_to(ROOT)),
        'analysis_scope':'Existing-result descriptive analysis only; formal metrics, model and evaluation settings unchanged.'})


if __name__=='__main__':
    values=analyze_training()
    analyze_synthetic(values)
    analyze_real()
    audit_metadata_records()
    print(json.dumps({'output':str(OUT),'status':'saved-result analysis complete','model_calls':0}))
