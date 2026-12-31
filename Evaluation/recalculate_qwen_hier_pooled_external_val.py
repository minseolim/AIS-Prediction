#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Recalculate Qwen hierarchical evaluation: JN internal_test + CB external_val -> external_val.

Use existing qwen_two_models_infer outputs (saved probabilities.npz); NO GPU or model loading.
Thresholds are from selected_thresholds.json (d4/d6) and NEVER refit on JN/CB.
Original source folders are read-only.

python recalculate_qwen_hier_pooled_external_val.py \
 --source-dir /path/to/local/Qwen_Hier/outputs/qwen_direct_full/infer \
 --output-dir /path/to/local/Qwen_Hier/outputs/qwen_direct_full/infer_POOLED
"""
import argparse
import json
import shutil
from pathlib import Path
import numpy as np
import pandas as pd

TOPKS=(5,10,15,20,30)
LEVELS=((4,'d1234'),(6,'full6'))
EXPECTED={'case_ids','codes4','codes6','y4','p4','y6','p6'}


def load_npz(folder):
    path=folder/'probabilities.npz'
    if not path.is_file(): raise FileNotFoundError(f'Missing {path}')
    with np.load(path,allow_pickle=False) as f:
        if not EXPECTED.issubset(f.files): raise ValueError(f'{path} missing {EXPECTED-set(f.files)}')
        d={key:f[key].copy() for key in EXPECTED}
    d['case_ids']=d['case_ids'].astype(str)
    if len(set(d['case_ids']))!=len(d['case_ids']):raise ValueError(f'Duplicate IDs in {folder}')
    for depth,_ in LEVELS:
        y=d[f'y{depth}'];p=d[f'p{depth}'];codes=d[f'codes{depth}']
        if y.shape!=p.shape or y.ndim!=2 or y.shape!=(len(d['case_ids']),len(codes)):
            raise ValueError(f'{folder}: invalid {depth} shape')
        if not np.isfinite(p).all() or np.any((p<0)|(p>1)) or not np.isin(y,[0,1]).all():
            raise ValueError(f'{folder}: invalid values depth {depth}')
        if len(set(codes.tolist()))!=len(codes):raise ValueError(f'Duplicate codes at {depth}')
    return d


def read_thresholds(src):
    fp=src/'selected_thresholds.json'
    if not fp.is_file():raise FileNotFoundError(f'Missing {fp}')
    raw=json.loads(fp.read_text(encoding='utf-8'))
    if raw.get('mode')!='hier':
        raise ValueError(f'Expected Qwen mode=hier, got {raw.get("mode")!r}. Do not mix direct and hier outputs.')
    if raw.get('calibration')!='internal_val_micro_f1':
        raise ValueError(f'Unexpected threshold calibration: {raw.get("calibration")!r}')
    thresholds={4:float(raw['d4']),6:float(raw['d6'])}
    if any(not np.isfinite(t) or t<0 or t>1 for t in thresholds.values()):raise ValueError('Invalid thresholds')
    return thresholds,raw


def metrics(data,depth,threshold,split):
    y=data[f'y{depth}'].astype(bool);p=data[f'p{depth}'];pred=p>=threshold
    tp=int((pred&y).sum());fp=int((pred&~y).sum());fn=int((~pred&y).sum())
    prec=tp/(tp+fp) if tp+fp else 0.
    recall=tp/(tp+fn) if tp+fn else 0.
    f1=2*prec*recall/(prec+recall) if prec+recall else 0.
    level='d1234' if depth==4 else 'full6'
    m={'threshold':float(threshold),'micro_precision':prec,'micro_recall':recall,'micro_f1':f1,
       'tp':tp,'fp':fp,'fn':fn,'exact_match':float(np.all(pred==y,axis=1).mean()),
       'sample_hit_threshold':float(np.any(pred&y,axis=1).mean()),
       'inclusive_accuracy':float(np.all(~y|pred,axis=1).mean()),
       'split':split,'level':level,'n_cases':len(y),'total_gt_codes':int(y.sum()),
       'threshold_source':'internal_val_micro_f1','d4_definition':'prefix-path'}
    topk=[]
    order=np.argsort(-p,axis=1,kind='stable')
    for k in TOPKS:
        idx=order[:,:min(k,y.shape[1])]
        hit=np.take_along_axis(y,idx,axis=1)
        hits=int(hit.sum());total=int(y.sum())
        rec=hits/total if total else 0.
        sample=float(hit.any(axis=1).mean())
        m[f'micro_recall_at_{k}']=rec
        m[f'sample_hit_at_{k}']=sample
        topk.append({'split':split,'level':level,'top_k':k,'micro_recall_at_k':rec,
                     'sample_hit_at_k':sample,'hits':hits,'total_gt':total,'n_cases':len(y)})
    return m,topk


def check_original(src,tag,data,thresholds):
    folder=src/tag
    old_thr=pd.read_csv(folder/'threshold_metrics.csv')
    old_top=pd.read_csv(folder/'topk_summary.csv')
    for depth,level in LEVELS:
        m,t=metrics(data,depth,thresholds[depth],tag)
        rows=old_thr.loc[old_thr['level'].eq(level)]
        if len(rows)!=1: raise ValueError(f'{folder}: expected exactly one {level} metrics row')
        old=rows.iloc[0]
        for key,value in m.items():
            if key not in old.index or key in ('split','level','threshold_source','d4_definition'):continue
            if not np.isclose(float(old[key]),float(value),rtol=0,atol=2e-6):
                raise ValueError(f'{tag}/{level}/{key}: old={old[key]} new={value}')
        if not np.isclose(float(old['threshold']),thresholds[depth],atol=1e-9):
            raise ValueError(f'{folder}: threshold differs from calibration file')
        for row in t:
            found=old_top[(old_top.level==level)&(old_top.top_k==row['top_k'])]
            if len(found)!=1:raise ValueError(f'{folder}: missing topk {level}/{row["top_k"]}')
            for key in ('hits','total_gt','n_cases','micro_recall_at_k','sample_hit_at_k'):
                if not np.isclose(float(found.iloc[0][key]),float(row[key]),atol=2e-6,rtol=0):
                    raise ValueError(f'{folder}: saved topk differs for {level}/{row["top_k"]}/{key}')
    # ensure case-level CSV matches NPZ rows, not just aggregate metrics
    fp=folder/'case_predictions.csv'
    if fp.is_file():
        cases=pd.read_csv(fp,usecols=['case_id'],dtype=str,encoding='utf-8-sig')
        if cases.case_id.tolist()!=data['case_ids'].tolist():
            raise ValueError(f'{fp}: case ordering does not match probabilities.npz')
    print(f'[VERIFY OK] {tag}: {len(data["case_ids"])} cases; original metrics reproduced',flush=True)


def combined_data(jn,cb):
    for key in ('codes4','codes6'):
        if not np.array_equal(jn[key],cb[key]):
            raise ValueError(f'{key}: label columns/order inconsistent between hospitals')
    duplicates=set(jn['case_ids'])&set(cb['case_ids'])
    if duplicates: raise ValueError(f'Duplicate case_id between hospitals: {sorted(duplicates)[:5]}')
    result={'case_ids':np.r_[jn['case_ids'],cb['case_ids']]}
    for depth,_ in LEVELS:
        result[f'codes{depth}']=jn[f'codes{depth}']
        for x in ('y','p'):
            result[f'{x}{depth}']=np.concatenate([jn[f'{x}{depth}'],cb[f'{x}{depth}']],axis=0)
    return result


def save_xlsx(df,path):
    # artifact_tool is the spreadsheet-authoring backend; CSV remains the canonical output.
    try:
        from artifact_tool import Workbook,SpreadsheetFile
        wb=Workbook.create();ws=wb.worksheets.add('Summary')
        rows=[list(map(str,df.columns))]
        for row in df.itertuples(index=False,name=None):
            rows.append([None if pd.isna(x) else (x.item() if isinstance(x,np.generic) else x) for x in row])
        ws.get_range_by_indexes(0,0,len(rows),len(rows[0])).values=rows
        ws.freeze_panes.freeze_rows(1)
        hdr=ws.get_range_by_indexes(0,0,1,len(rows[0]))
        hdr.format={'fill':'#17324F','font':{'bold':True,'color':'#FFFFFF'},'row_height':28}
        ws.get_range_by_indexes(0,0,len(rows),len(rows[0])).format.column_width=17
        for i,col in enumerate(df.columns):
            if col in ('split','level','threshold_source','d4_definition'):
                ws.get_range_by_indexes(0,i,len(rows),1).format.column_width=25
        SpreadsheetFile.export_xlsx(wb).save(str(path))
    except ImportError:
        print('[WARN] artifact_tool missing; CSV saved but XLSX not produced',flush=True)


def merge_case_csv(src,dest):
    files=[src/tag/'case_predictions.csv' for tag in ('internal_test','external_val')]
    if not all(f.is_file() for f in files):return
    with (dest/'case_predictions.csv').open('w',encoding='utf-8-sig',newline='') as out:
        header=None
        for j,fp in enumerate(files):
            with fp.open('r',encoding='utf-8-sig',newline='') as inf:
                for ix,line in enumerate(inf):
                    if ix==0:
                        if header is None:header=line;out.write(header)
                        elif header!=line:raise ValueError('Source case_predictions CSV columns do not match')
                        continue
                    # first CSV column is split; preserve remaining original values
                    oldsplit='internal_test' if j==0 else 'external_val'
                    if not line.startswith(oldsplit+','):
                        raise ValueError(f'{fp}: unexpected split at line {ix+1}')
                    out.write('external_val,'+line[len(oldsplit)+1:])
    # Keep original pairwise ranking rows, adding same pooled split label.
    for name in ('d1234_ranked_top30.csv','full6_ranked_top30.csv'):
        files2=[src/tag/name for tag in ('internal_test','external_val')]
        if not all(f.is_file() for f in files2):continue
        with (dest/name).open('w',encoding='utf-8-sig',newline='') as out:
            header=None
            for j,fp in enumerate(files2):
                with fp.open('r',encoding='utf-8-sig',newline='') as inf:
                    for ix,line in enumerate(inf):
                        if ix==0:
                            if header is None:header=line;out.write(header)
                            elif header!=line:raise ValueError(f'{name}: inconsistent headers')
                            continue
                        # qwen_long files have no split column: append verbatim.
                        out.write(line)


def main():
    ap=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--source-dir',required=True)
    ap.add_argument('--output-dir',required=True)
    args=ap.parse_args()
    src=Path(args.source_dir).expanduser().resolve()
    dest=Path(args.output_dir).expanduser().resolve()
    if not src.is_dir():raise FileNotFoundError(f'Cannot find source: {src}')
    if src==dest or src in dest.parents or dest in src.parents:
        # Output may be nested sibling under parent, but never in source.
        raise ValueError('Output must be an independent sibling directory, not inside source.')
    if dest.exists() and any(dest.iterdir()):raise FileExistsError(f'Output not empty: {dest}')
    thresholds,threshold_json=read_thresholds(src)
    jn=load_npz(src/'internal_test');cb=load_npz(src/'external_val')
    check_original(src,'internal_test',jn,thresholds)
    check_original(src,'external_val',cb,thresholds)
    both=combined_data(jn,cb)
    n=len(both['case_ids'])
    print(f'[POOLED] cases={n} JN={len(jn["case_ids"])} CB={len(cb["case_ids"])}',flush=True)
    summary=[];topks=[]
    for depth,level in LEVELS:
        m,t=metrics(both,depth,thresholds[depth],'external_val')
        summary.append(m);topks.extend(t)
        print(f'[POOLED {level}] threshold={thresholds[depth]} F1={m["micro_f1"]:.6f} Recall@10={m["micro_recall_at_10"]:.6f}',flush=True)
    dest.mkdir(parents=True,exist_ok=True)
    ext=dest/'external_val';ext.mkdir()
    pd.DataFrame(summary).to_csv(ext/'threshold_metrics.csv',index=False,encoding='utf-8-sig')
    pd.DataFrame(topks).to_csv(ext/'topk_summary.csv',index=False,encoding='utf-8-sig')
    np.savez_compressed(ext/'probabilities.npz',**both)
    merge_case_csv(src,ext)
    (dest/'selected_thresholds.json').write_text(json.dumps(threshold_json,indent=2,ensure_ascii=False),encoding='utf-8')
    supplementary=dest/'supplementary';supplementary.mkdir()
    for name in ('threshold_metrics.csv','topk_summary.csv'):
        parts=[]
        for tag,label in (('internal_test','JN_original_test'),('external_val','CB_original_extval')):
            fp=src/tag/name
            if fp.exists():
                df=pd.read_csv(fp);df['split']=label;parts.append(df)
        if parts:pd.concat(parts,ignore_index=True).to_csv(supplementary/('hospital_'+name),index=False,encoding='utf-8-sig')
    for name,pooled in (('threshold_metrics.csv',summary),('topk_summary.csv',topks)):
        val=src/'internal_val'/name
        frames=([pd.read_csv(val)] if val.is_file() else [])+[pd.DataFrame(pooled)]
        df=pd.concat(frames,ignore_index=True)
        stem='final_threshold_metrics' if name.startswith('threshold') else 'final_topk_summary'
        df.to_csv(dest/(stem+'.csv'),index=False,encoding='utf-8-sig')
        save_xlsx(df,dest/(stem+'.xlsx'))
    (dest/'README.txt').write_text('Qwen Hierarchical: internal_test JN + external_val CB pooled as external_val.\n'
       f'Cases: {n}; thresholds d4={thresholds[4]}, d6={thresholds[6]} (internal validation).\n'
       'Original source files remain untouched; hospital-level metrics are in supplementary.\n'
       'Model identity: selected_thresholds.json mode=hier. Check training run_config.json to prove checkpoint provenance.\n',encoding='utf-8')
    print(f'[DONE] {dest}',flush=True)

if __name__=='__main__':main()
