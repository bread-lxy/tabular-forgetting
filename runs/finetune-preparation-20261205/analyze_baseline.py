"""Audit saved fixed-W0 predictions and compare them with original saved results."""
from pathlib import Path
import json
import sys

import numpy as np
import pandas as pd
from scipy.special import logsumexp

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'scripts'))
from compare_public_results import metrics, read_json, sha256


def main():
    original = ROOT / 'runs/pretrain-42-finite/final-evaluation'
    corrected = ROOT / 'runs/w0-normalized-20261205'
    output = ROOT / 'runs/finetune-preparation-20261205/comparison'
    output.mkdir(exist_ok=True)
    summary = read_json(corrected / 'summary.json')
    assert summary['status'] == 'completed'
    tasks = pd.read_csv(original / 'real38_tasks.csv')
    rows, identities = [], []
    max_metric_error = 0.0
    queries = 0
    for task in tasks.to_dict(orient='records'):
        task_id = task['task_id']
        old_dir = original / 'real38' / str(task_id)
        new_dir = corrected / 'real38' / str(task_id)
        old_files = sorted(old_dir.glob('repeat-*-fold-*.json'))
        new_files = sorted(new_dir.glob('repeat-*-fold-*.json'))
        assert [p.name for p in old_files] == [p.name for p in new_files]
        for old_file, new_file in zip(old_files, new_files, strict=True):
            old_record, new_record = read_json(old_file), read_json(new_file)
            for key in ('task_id','repeat','fold','split_sha256','context_rows','query_rows','features','preprocessing'):
                assert old_record[key] == new_record[key], (new_file,key)
            arrays = {}
            values = {}
            for label, path, record in (('original',old_file,old_record),('corrected',new_file,new_record)):
                prediction_file = path.with_name(path.stem + '-predictions.npz')
                assert sha256(prediction_file) == record['predictions_sha256']
                with np.load(prediction_file, allow_pickle=False) as data:
                    arrays[label] = {k:data[k] for k in ('row_ids','y_true','probabilities')}
                p = arrays[label]['probabilities']
                assert p.shape == (record['query_rows'], task['classes'])
                assert np.isfinite(p).all() and (p >= 0).all()
                assert np.allclose(p.sum(1),1,rtol=0,atol=1e-12)
                values[label] = metrics(arrays[label]['y_true'], p)
                error = abs(values[label][record['metric']] - record['score'])
                max_metric_error = max(max_metric_error,error)
                assert error < 1e-12
            for key in ('row_ids','y_true'):
                assert np.array_equal(arrays['original'][key],arrays['corrected'][key])
            row = {'task_id':task_id,'name':task['name'],'classes':task['classes'],
                   'repeat':new_record['repeat'],'fold':new_record['fold'],
                   'metric':new_record['metric'],
                   'max_probability_change':float(np.max(np.abs(
                       arrays['original']['probabilities']-arrays['corrected']['probabilities'])))}
            for label in values:
                for key, value in values[label].items():
                    if key != 'class_recall':
                        row[label+'_'+key] = value
            row['score_change'] = new_record['score']-old_record['score']
            rows.append(row)
            queries += new_record['query_rows']
            identities.append({'task_id':task_id,'file':new_file.name,
                               'split_sha256':new_record['split_sha256'],
                               'original_predictions_sha256':old_record['predictions_sha256'],
                               'corrected_predictions_sha256':new_record['predictions_sha256']})
    assert len(rows) == 594 and len(tasks) == 38
    folds = pd.DataFrame(rows)
    folds.to_csv(output/'fold_comparison.csv',index=False)
    changed_folds = folds.loc[folds.max_probability_change > 0].copy()
    changed_folds.to_csv(output/'changed_folds.csv',index=False)
    metric_columns = [c for c in folds.columns if c.startswith(('original_','corrected_'))]
    scores = folds.groupby(['task_id','repeat'])[metric_columns].mean().groupby('task_id').mean()
    result = tasks.merge(scores,on='task_id')
    result['corrected_score'] = np.where(result.classes==2,result.corrected_roc_auc,result.corrected_log_loss)
    result['score_change'] = result.corrected_score-result.score
    original_scores = np.where(result.classes==2,result.original_roc_auc,result.original_log_loss)
    assert np.allclose(original_scores,result.score,rtol=0,atol=1e-12)
    result.to_csv(output/'task_comparison.csv',index=False)
    baseline_tasks = result[tasks.columns].copy()
    baseline_tasks['score'] = result.corrected_score
    baseline_tasks.to_csv(corrected/'real38_tasks.csv',index=False)
    real_means = {'roc_auc':float(result.loc[result.classes==2,'corrected_roc_auc'].mean()),
                  'log_loss':float(result.loc[result.classes>2,'corrected_log_loss'].mean())}
    for key, value in real_means.items():
        assert abs(value-summary['real_macro_means'][key]) < 1e-12
    synthetic = read_json(corrected/'synthetic_test.json')
    old_synthetic = read_json(original/'synthetic_test.json')
    assert synthetic['table_sha256'] == old_synthetic['table_sha256']
    synthetic_rows = []
    max_synthetic_error = 0.0
    for i in range(1000):
        name = f'{i:08d}'
        record = read_json(corrected/'synthetic-predictions'/f'{name}.json')
        path = corrected/'synthetic-predictions'/f'{name}.npz'
        assert sha256(path) == record['predictions_sha256']
        assert record['table_sha256'] == synthetic['table_sha256'][i]
        with np.load(path,allow_pickle=False) as data:
            logits, target = data['logits'].astype(np.float64), data['y_true']
        with np.load(ROOT/'DataSet/pretraining/test'/f'{name}.npz',allow_pickle=False) as data:
            y, c = data['y'], int(data['context_rows'])
        assert np.array_equal(target,y[c:]) and logits.shape == (len(target),10)
        assert np.isfinite(logits).all()
        classes = np.unique(y)
        restricted = logits[:,classes]
        recalculated = {
            'ce10':float(np.mean(logsumexp(logits,axis=1)-logits[np.arange(len(target)),target])),
            'ce_actual_classes':float(np.mean(logsumexp(restricted,axis=1)-logits[np.arange(len(target)),target])),
            'accuracy':float(np.mean(classes[restricted.argmax(1)]==target))}
        row = {'table_id':i}
        for metric, value in recalculated.items():
            error = abs(value-record[metric])
            max_synthetic_error = max(max_synthetic_error,error)
            assert error < 1e-5
            assert record[metric] == synthetic['table_'+metric][i]
            row['original_'+metric] = old_synthetic['table_'+metric][i]
            row['corrected_'+metric] = record[metric]
            row['change_'+metric] = row['corrected_'+metric]-row['original_'+metric]
        synthetic_rows.append(row)
    pd.DataFrame(synthetic_rows).to_csv(output/'synthetic_comparison.csv',index=False)
    w0_hash = sha256(ROOT/'runs/pretrain-42-finite/W0.pt')
    assert w0_hash == summary['W0_sha256'] == read_json(ROOT/'runs/pretrain-42-finite/W0.json')['sha256']
    audit = {'tasks':38,'folds':594,'query_predictions':queries,'synthetic_tables':1000,
             'matching_contexts_queries_labels_and_preprocessing':True,
             'all_prediction_hashes_verified':True,'W0_sha256':w0_hash,
             'max_real_metric_recalculation_error':max_metric_error,
             'max_synthetic_metric_recalculation_error':max_synthetic_error,
             'real_macro_means':real_means,
             'changed_prediction_folds':len(changed_folds),
             'changed_prediction_tasks':int(changed_folds.task_id.nunique()),
             'changed_folds_by_task':changed_folds.groupby('name').size().to_dict(),
             'synthetic_table_metrics_identical':all(synthetic['table_'+k] == old_synthetic['table_'+k]
                 for k in ('ce10','ce_actual_classes','accuracy')),
             'analysis_script_sha256':sha256(Path(__file__)),
             'fold_prediction_identities':identities}
    (output/'audit.json').write_text(json.dumps(audit,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({k:v for k,v in audit.items() if k!='fold_prediction_identities'},indent=2))
    print(result.loc[result.task_id.isin([363620,363711]),['name','score','corrected_score','score_change']].to_string(index=False))


if __name__ == '__main__':
    main()
