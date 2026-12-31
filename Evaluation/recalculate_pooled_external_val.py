#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Re-evaluate pooled JN(test)+CB(ext_val) from saved hierarchical inference NPZ.

No GPU, checkpoint, or training data needed. The ORIGINAL folders are read-only.
D1234/Full6 thresholds are frozen from internal validation.

Example:
 python recalculate_pooled_external_val.py \
   --source-dir /path/to/local/my_hier_infer \
   --output-dir /path/to/local/my_hier_infer_pooled
"""
import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

TOPKS = (5, 10, 15, 20, 30)


def jlist(items):
    return json.dumps(list(items), ensure_ascii=False)


def read_npz(folder):
    fp = folder / 'probabilities.npz'
    if not fp.is_file():
        raise FileNotFoundError(f'Required {fp}; plain Top-K CSV cannot recover ALL threshold metrics.')
    with np.load(fp, allow_pickle=False) as npz:
        expected = {'case_ids','codes4','codes6','y4','p4','y6','p6'}
        missing = expected - set(npz.files)
        if missing:
            raise ValueError(f'{fp}: missing arrays {sorted(missing)}')
        a = {k: npz[k].copy() for k in expected}
    a['case_ids'] = a['case_ids'].astype(str)
    for d in (4,6):
        y, p, codes = a[f'y{d}'], a[f'p{d}'], a[f'codes{d}']
        if y.ndim != 2 or y.shape != p.shape:
            raise ValueError(f'{fp}: inconsistent y{d}/p{d} shapes')
        if y.shape[0] != len(a['case_ids']) or y.shape[1] != len(codes):
            raise ValueError(f'{fp}: case / code dimensions inconsistent for d{d}')
        if not np.isin(y, [0,1]).all() or not np.isfinite(p).all() or ((p<0)|(p>1)).any():
            raise ValueError(f'{fp}: invalid truth/probabilities d{d}')
        if len(set(codes.tolist())) != len(codes):
            raise ValueError(f'{fp}: repeated label codes')
    if len(set(a['case_ids'])) != len(a['case_ids']):
        raise ValueError(f'{fp}: repeated case_id')
    return a


def validate_two(jn, cb):
    if len(jn['case_ids']) == 0 or len(cb['case_ids']) == 0:
        raise ValueError('Both test and extval need >=1 case')
    for key in ('codes4','codes6'):
        if not np.array_equal(jn[key], cb[key]):
            raise ValueError(f'{key} and its ORDER differ between JN and CB. Cannot concatenate probabilities.')
    overlaps = set(jn['case_ids']).intersection(cb['case_ids'])
    if overlaps:
        raise ValueError(f'JN and CB share case_id(s): {sorted(overlaps)[:5]}! Check case identity/hospital keys.')


def concatenate(jn, cb):
    validate_two(jn,cb)
    out = {'case_ids': np.concatenate([jn['case_ids'],cb['case_ids']])}
    for d in (4,6):
        out[f'codes{d}'] = jn[f'codes{d}'].copy()
        out[f'y{d}'] = np.concatenate([jn[f'y{d}'], cb[f'y{d}']], axis=0)
        out[f'p{d}'] = np.concatenate([jn[f'p{d}'], cb[f'p{d}']], axis=0)
    return out


def at_threshold(y,p,t):
    truth=y.astype(bool)
    pred=p>=t
    tp=int((pred & truth).sum())
    fp=int((pred & ~truth).sum())
    fn=int((~pred & truth).sum())
    precision=tp/(tp+fp) if tp+fp else 0.0
    recall=tp/(tp+fn) if tp+fn else 0.0
    f1=2*precision*recall/(precision+recall) if precision+recall else 0.0
    return {'threshold':float(t), 'micro_precision':precision, 'micro_recall':recall,
            'micro_f1':f1,
            'exact_match':float(np.all(pred==truth,axis=1).mean()),
            'sample_level_accuracy':float(np.any(pred & truth,axis=1).mean()),
            'inclusive_accuracy':float(np.all(~truth | pred,axis=1).mean()),
            'tp':tp, 'fp':fp, 'fn':fn,
            'n_cases':len(y), 'total_gt_codes':int(truth.sum())}


def evaluate_data(data, split, thresholds, outdir):
    outdir.mkdir(parents=True, exist_ok=True)
    n = len(data['case_ids'])
    case_rows = [{'split':split,'case_id':cid} for cid in data['case_ids']]
    report_metrics, topk_rows = [], []
    long_rows={4:[],6:[]}
    for d, tag in ((4,'d1234'),(6,'full6')):
        codes=data[f'codes{d}'].tolist()
        y=data[f'y{d}'].astype(bool)
        p=data[f'p{d}']
        t=thresholds[d]
        order=np.argsort(-p, axis=1, kind='stable')
        m=at_threshold(y,p,t)
        m.update({'split':split,'level':tag,
                  'threshold_source':'internal_val_global_micro_f1',
                  'n_labels':len(codes)})
        for k in TOPKS:
            ix=order[:,:min(k,len(codes))]
            h=np.take_along_axis(y,ix,axis=1)
            hits=int(h.sum())
            total=int(y.sum())
            rec=hits/total if total else 0.0
            sample_hit=float(h.any(axis=1).mean())
            m[f'micro_recall_at_{k}']=rec
            m[f'sample_hit_at_{k}']=sample_hit
            topk_rows.append({'split':split,'level':tag,'top_k':k,'n_cases':n,
                              'total_gt_codes':total,'recovered_gt_codes':hits,
                              'micro_recall_at_k':rec,'sample_hit_at_k':sample_hit})
        report_metrics.append(m)
        for i,cid in enumerate(data['case_ids']):
            row=case_rows[i]
            gt_idx=np.flatnonzero(y[i])
            pred_idx=np.flatnonzero(p[i]>=t)
            row[f'gt_{tag}']=jlist([codes[j] for j in gt_idx])
            row[f'pred_{tag}_threshold']=jlist([codes[j] for j in pred_idx])
            row[f'pred_{tag}_threshold_probs']=jlist([round(float(p[i,j]),8) for j in pred_idx])
            row[f'threshold_{tag}']=t
            row[f'n_gt_{tag}']=len(gt_idx)
            row[f'n_pred_{tag}_threshold']=len(pred_idx)
            pred_bool=p[i]>=t
            row[f'sample_hit_{tag}_threshold']=int(bool(np.any(pred_bool & y[i])))
            row[f'inclusive_{tag}_threshold']=int(bool(np.all(~y[i] | pred_bool)))
            row[f'exact_match_{tag}_threshold']=int(bool(np.array_equal(pred_bool,y[i])))
            for k in TOPKS:
                ix=order[i,:min(k,len(codes))]
                row[f'top{k}_{tag}']=jlist([codes[j] for j in ix])
                row[f'top{k}_{tag}_probabilities']=jlist([round(float(p[i,j]),8) for j in ix])
                row[f'top{k}_{tag}_hits']=int(y[i,ix].sum())
            for rank,j in enumerate(order[i,:30],1):
                score=float(p[i,j])
                long_rows[d].append({'split':split,'case_id':cid,'rank':rank,
                                     'code':codes[j],'probability':score,
                                     'log_score':float(np.log(max(score,1e-38))),
                                     'is_true':int(y[i,j])})
    pd.DataFrame(case_rows).to_csv(outdir/'case_predictions.csv',index=False,encoding='utf-8-sig')
    pd.DataFrame(report_metrics).to_csv(outdir/'threshold_metrics.csv',index=False,encoding='utf-8-sig')
    (outdir/'threshold_metrics.json').write_text(json.dumps(report_metrics,indent=2,ensure_ascii=False),encoding='utf-8')
    pd.DataFrame(topk_rows).to_csv(outdir/'topk_summary.csv',index=False,encoding='utf-8-sig')
    for d, filename in ((4,'d1234_ranked_top30.csv'),(6,'full6_ranked_top30.csv')):
        pd.DataFrame(long_rows[d]).to_csv(outdir/filename,index=False,encoding='utf-8-sig')
    np.savez_compressed(outdir/'probabilities.npz',**data)
    return report_metrics, topk_rows


def preserve_case_metadata(combined_dir, jn_dir, cb_dir):
    """Retain n_exams and optional existing Full7 candidates when available."""
    out_file=combined_dir/'case_predictions.csv'
    result=pd.read_csv(out_file,dtype={'case_id':str})
    original=[]
    for folder in (jn_dir,cb_dir):
        fp=folder/'case_predictions.csv'
        if not fp.exists():
            continue
        old=pd.read_csv(fp,dtype={'case_id':str})
        keep=['case_id']+[c for c in old.columns if c=='n_exams' or c.startswith('top') and c.endswith('_full7')]
        if len(keep)>1:
            original.append(old[keep])
    if original:
        extra=pd.concat(original,ignore_index=True)
        if extra['case_id'].duplicated().any():
            raise ValueError('Duplicate case_id in existing case_predictions.csv')
        result=result.merge(extra,how='left',on='case_id',validate='one_to_one',sort=False)
        result.to_csv(out_file,index=False,encoding='utf-8-sig')


def verify_original(saved, folder, thresholds, tolerance=1e-6):
    """Reproduce existing metrics (if saved) before trusting pooled calculation."""
    f=folder/'threshold_metrics.csv'
    if not f.is_file():
        print(f'[WARN] Cannot verify original threshold metrics: {f}',flush=True)
        return
    old=pd.read_csv(f)
    for d,level in ((4,'d1234'),(6,'full6')):
        row=old[old['level'].astype(str)==level]
        if len(row)!=1:
            raise ValueError(f'{f}: expected one row for {level}')
        row=row.iloc[0]
        if abs(float(row['threshold'])-thresholds[d]) > 1e-9:
            raise ValueError(f'{f}: threshold for {level} differs from selected_thresholds.json')
        calc=at_threshold(saved[f'y{d}'],saved[f'p{d}'],thresholds[d])
        for key in ('tp','fp','fn','micro_precision','micro_recall','micro_f1',
                    'exact_match','sample_level_accuracy','inclusive_accuracy'):
            if key in row and abs(float(row[key])-calc[key]) > tolerance:
                raise ValueError(f'{f}: mismatch for {level}/{key}: old {row[key]}, recomputed {calc[key]}')
        ranking=np.argsort(-saved[f'p{d}'],axis=1,kind='stable')
        for k in TOPKS:
            ix=ranking[:,:min(k,saved[f'p{d}'].shape[1])]
            hits=int(np.take_along_axis(saved[f'y{d}'],ix,axis=1).sum())
            tot=int(saved[f'y{d}'].sum())
            value=hits/tot if tot else 0.0
            key=f'micro_recall_at_{k}'
            if key in row and abs(float(row[key])-value)>tolerance:
                raise ValueError(f'{f}: mismatch {level}/{key}: old {row[key]}, recomputed {value}')
    print(f'[OK] Reproduced original metrics for {folder}',flush=True)


def load_thresholds(path):
    if not path.is_file():
        raise FileNotFoundError(f'Missing {path}; thresholds MUST come from internal validation.')
    obj=json.loads(path.read_text(encoding='utf-8'))
    d={4:float(obj['d1234']),6:float(obj['full6'])}
    if any(not np.isfinite(t) or t<0 or t>1 for t in d.values()):
        raise ValueError('Invalid saved threshold')
    return d


def main():
    ap=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--source-dir',required=True,help='Original inference output root')
    ap.add_argument('--output-dir',required=True,help='NEW output root; external_val will be pooled JN+CB')
    ap.add_argument('--test-split',default='internal_test')
    ap.add_argument('--ext-split',default='external_val')
    ap.add_argument('--thresholds-json',default='',help='Defaults to source-dir/selected_thresholds.json')
    ap.add_argument('--skip-original-validation',action='store_true',help='Skip comparisons with saved original metrics')
    args=ap.parse_args()
    src=Path(args.source_dir).resolve()
    dest=Path(args.output_dir).resolve()
    if src==dest or src in dest.parents or dest in src.parents:
        raise ValueError('Output folder must be a separate, non-nested directory to protect original results.')
    if dest.exists() and any(dest.iterdir()):
        raise ValueError(f'Output directory is not empty: {dest}. Choose a NEW path to avoid stale results.')
    jn_folder=src/args.test_split
    cb_folder=src/args.ext_split
    jn=read_npz(jn_folder)
    cb=read_npz(cb_folder)
    thresholds=load_thresholds(Path(args.thresholds_json) if args.thresholds_json else src/'selected_thresholds.json')
    if not args.skip_original_validation:
        verify_original(jn,jn_folder,thresholds)
        verify_original(cb,cb_folder,thresholds)
    combined=concatenate(jn,cb)
    dest.mkdir(parents=True,exist_ok=True)
    for d in (4,6):
        print(f'[COMBINED] d{d} n_cases={len(combined["case_ids"])} '
              f'n_labels={len(combined[f"codes{d}"])} total_GT={int(combined[f"y{d}"].sum())}',flush=True)
    # Existing original result folders are NEVER modified.
    report,topk=evaluate_data(combined,'external_val',thresholds,dest/'external_val')
    preserve_case_metadata(dest/'external_val',jn_folder,cb_folder)
    (dest/'selected_thresholds.json').write_text(json.dumps({'d1234':thresholds[4],
        'full6':thresholds[6],'source':'internal_val_global_micro_f1 (original)'} ,indent=2),encoding='utf-8')
    # Optionally retain internal validation rows and original institution results in supplementary tables.
    supplement=dest/'supplementary'
    supplement.mkdir(exist_ok=True)
    old_thr_frames=[]
    old_topk_frames=[]
    for folder,tag in ((jn_folder,'jn_original_test'),(cb_folder,'cb_original_extval')):
        for filename,outlist in (('threshold_metrics.csv',old_thr_frames),('topk_summary.csv',old_topk_frames)):
            f=folder/filename
            if f.exists():
                frame=pd.read_csv(f)
                frame['split']=tag
                outlist.append(frame)
    for frames,filename in ((old_thr_frames,'hospital_threshold_metrics.csv'),
                            (old_topk_frames,'hospital_topk_summary.csv')):
        if frames:
            pd.concat(frames,ignore_index=True).to_csv(supplement/filename,index=False,encoding='utf-8-sig')
    # Main summary: internal_val (if saved) + pooled external_val. Never show old CB as pooled.
    main_thr=[]
    main_tk=[]
    for filename,target in (('threshold_metrics.csv',main_thr),('topk_summary.csv',main_tk)):
        file=src/'internal_val'/filename
        if file.exists():
            target.append(pd.read_csv(file))
    main_thr.append(pd.DataFrame(report))
    main_tk.append(pd.DataFrame(topk))
    t=pd.concat(main_thr,ignore_index=True)
    k=pd.concat(main_tk,ignore_index=True)
    t.to_csv(dest/'final_threshold_metrics.csv',index=False,encoding='utf-8-sig')
    t.to_excel(dest/'final_threshold_metrics.xlsx',index=False)
    k.to_csv(dest/'final_topk_summary.csv',index=False,encoding='utf-8-sig')
    k.to_excel(dest/'final_topk_summary.xlsx',index=False)
    print('\n[COMPLETED] pooled external_val (JN + CB):',flush=True)
    print(t[t['split']=='external_val'][['split','level','n_cases','threshold','micro_precision',
         'micro_recall','micro_f1','exact_match','sample_level_accuracy',
         'inclusive_accuracy','micro_recall_at_5','micro_recall_at_10','micro_recall_at_15',
         'micro_recall_at_20','micro_recall_at_30']].to_string(index=False),flush=True)
    print(f'Output: {dest}',flush=True)


if __name__=='__main__':
    main()
