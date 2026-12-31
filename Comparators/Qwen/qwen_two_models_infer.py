"""Consistent threshold micro P/R/F1 and independent D4/D6 Recall@K for both Qwen MIL models."""
import argparse,json,time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from qwen_two_models_common import (MODEL,TOPKS,get_codebook,make_tokenizer,
 QwenCodeConditionedMIL,compute_logits_scores,target_probs)
from main_only_dynamic_n_model import CaseDataset as DirectDataset, ExamCollator as DirectCollator
from hier_main_6stage_model import HospitalExamDataset as HierDataset,ExamCollator as HierCollator


def scores_at_t(y,p,t):
    pred=p>=t
    tp=int((pred & y).sum());fp=int((pred & ~y).sum());fn=int((~pred & y).sum())
    precision=tp/max(1,tp+fp);recall=tp/max(1,tp+fn)
    f1=2*precision*recall/(precision+recall) if precision+recall else 0.
    return {'threshold':float(t),'micro_precision':precision,'micro_recall':recall,'micro_f1':f1,
       'tp':tp,'fp':fp,'fn':fn,'exact_match':float(np.all(pred==y,axis=1).mean()),
       'sample_hit_threshold':float(np.any(pred & y,axis=1).mean()),
       'inclusive_accuracy':float(np.all(~y | pred,axis=1).mean())}


def pick_threshold(y,p,mode,grid_size):
    # Direct sigmoid probabilities have a different scale from hierarchical path products.
    grid=np.unique(np.r_[np.linspace(0.,1.,grid_size),
                     np.geomspace(1e-10,.1,161) if mode=='hier' else []])
    records=[scores_at_t(y,p,float(t)) for t in grid]
    best=max(records,key=lambda row:(row['micro_f1'],row['micro_recall'],row['threshold']))
    return best['threshold'],pd.DataFrame(records)


@torch.inference_mode()
def collect_split(name,path,model,tree,tok,args,device):
    if args.mode=='direct':
        dataset=DirectDataset(path,{c:i for i,c in enumerate(tree.codes)})
        collate=DirectCollator(tok,args.max_tokens)
    else:
        dataset=HierDataset(path,tree)
        collate=HierCollator(tok,args.max_tokens)
    loader=DataLoader(dataset,batch_size=args.batch_size,shuffle=False,
      collate_fn=collate,num_workers=0,pin_memory=True)
    collected={d:{'y':[],'p':[]} for d in (4,6)}
    ids=[];num_exam=[];start=time.perf_counter()
    for step,batch in enumerate(loader,1):
        tokens={k:v.to(device,non_blocking=True) for k,v in batch['tokens'].items()}
        mask=batch['exam_mask'].to(device,non_blocking=True)
        with torch.autocast('cuda',dtype=torch.bfloat16):logits=model(tokens,mask)
        scores=compute_logits_scores(args.mode,logits,tree)
        labels=target_probs(args.mode,tree,batch['labels'].to(device),device)
        for d in (4,6):
            y=labels[d].bool().cpu().numpy()
            p=scores[d].float().cpu().numpy()
            if not np.isfinite(p).all():raise FloatingPointError(f'Nonfinite {name} {d} batch={step}')
            collected[d]['y'].append(y);collected[d]['p'].append(p)
        ids.extend(batch['case_ids']);num_exam.extend(batch['exam_mask'].sum(1).tolist())
        if step%50==0 or step==len(loader):
            print(f'[INFER] {name} {step}/{len(loader)} cases={len(ids)} seconds={time.perf_counter()-start:.1f}',flush=True)
    if len(ids)!=len(set(ids)):raise ValueError(f'Duplicate case IDs {name}')
    return {'name':name,'ids':ids,'num_exam':num_exam,
            'd':{d:{key:np.concatenate(collected[d][key]) for key in ('y','p')} for d in (4,6)}}


def serialize(x):return json.dumps(list(x),ensure_ascii=False)


def write_split(record,tree,thresholds,output,mode):
    folder=output/record['name'];folder.mkdir(parents=True,exist_ok=True)
    summary=[];topk=[];detail=[];long4=[];long6=[]
    names={4:[tree.nodes[j] for j in tree.depth_indices[4]],6:tree.codes}
    ranked={d:np.argsort(-record['d'][d]['p'],axis=1,kind='stable') for d in (4,6)}
    for d,level in ((4,'d1234'),(6,'full6')):
        y=record['d'][d]['y'];p=record['d'][d]['p']
        metric=scores_at_t(y,p,thresholds[d]);metric.update({'split':record['name'],'level':level,
          'n_cases':len(y),'total_gt_codes':int(y.sum()),'threshold_source':'internal_val_micro_f1',
          'd4_definition':'OR-from-D6' if mode=='direct' and d==4 else 'prefix-path'})
        for k in TOPKS:
            hit=np.take_along_axis(y,ranked[d][:,:k],axis=1)
            recall=int(hit.sum())/max(1,int(y.sum()))
            sample=float(hit.any(1).mean())
            metric[f'micro_recall_at_{k}']=recall
            metric[f'sample_hit_at_{k}']=sample
            topk.append({'split':record['name'],'level':level,'top_k':k,
                  'micro_recall_at_k':recall,'sample_hit_at_k':sample,
                  'hits':int(hit.sum()),'total_gt':int(y.sum()),'n_cases':len(y)})
        summary.append(metric)
    for i,cid in enumerate(record['ids']):
        row={'split':record['name'],'case_id':cid,'n_exams':record['num_exam'][i]}
        for d,label,long in ((4,'d1234',long4),(6,'full6',long6)):
            p=record['d'][d]['p'][i];y=record['d'][d]['y'][i]
            selected=np.flatnonzero(p>=thresholds[d]);gold=np.flatnonzero(y)
            row[f'gt_{label}']=serialize([names[d][j] for j in gold])
            row[f'pred_{label}_threshold']=serialize([names[d][j] for j in selected])
            row[f'pred_{label}_threshold_probabilities']=serialize([round(float(p[j]),8) for j in selected])
            row[f'threshold_{label}']=thresholds[d]
            row[f'exact_match_{label}']=int(np.array_equal(p>=thresholds[d],y))
            row[f'sample_hit_{label}']=int(np.any((p>=thresholds[d]) & y))
            row[f'inclusive_{label}']=int(np.all((~y) | (p>=thresholds[d])))
            for k in TOPKS:
                inds=ranked[d][i,:k]
                row[f'top{k}_{label}']=serialize([names[d][j] for j in inds])
                row[f'top{k}_{label}_probabilities']=serialize([round(float(p[j]),8) for j in inds])
                row[f'top{k}_{label}_hits']=int(y[inds].sum())
            for rank,j in enumerate(ranked[d][i,:30],1):
                long.append({'case_id':cid,'rank':rank,'code':names[d][j],
                    'probability':float(p[j]),'is_true':int(y[j])})
        detail.append(row)
    pd.DataFrame(summary).to_csv(folder/'threshold_metrics.csv',index=False,encoding='utf-8-sig')
    pd.DataFrame(topk).to_csv(folder/'topk_summary.csv',index=False,encoding='utf-8-sig')
    pd.DataFrame(detail).to_csv(folder/'case_predictions.csv',index=False,encoding='utf-8-sig')
    pd.DataFrame(long4).to_csv(folder/'d1234_ranked_top30.csv',index=False,encoding='utf-8-sig')
    pd.DataFrame(long6).to_csv(folder/'full6_ranked_top30.csv',index=False,encoding='utf-8-sig')
    np.savez_compressed(folder/'probabilities.npz',case_ids=np.array(record['ids'],dtype=str),
        codes4=np.array(names[4],dtype=str),codes6=np.array(names[6],dtype=str),
        y4=record['d'][4]['y'],p4=record['d'][4]['p'],
        y6=record['d'][6]['y'],p6=record['d'][6]['p'])
    for line in summary:
        print(f"[METRIC] {line['split']} {line['level']} P={line['micro_precision']:.4f} R={line['micro_recall']:.4f} F1={line['micro_f1']:.4f} THR={line['threshold']:.6g} R@10={line['micro_recall_at_10']:.4f}",flush=True)
    return summary,topk


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--training-dir',required=True,help='Directory containing run_config.json, best/, codebook_tree.json')
    ap.add_argument('--output-dir',required=True)
    ap.add_argument('--val-csv',required=True)
    ap.add_argument('--test-csv',required=True)
    ap.add_argument('--ext-val-csv',required=True)
    ap.add_argument('--batch-size',type=int,default=2)
    ap.add_argument('--node-chunk',type=int,default=64)
    ap.add_argument('--grid-size',type=int,default=201)
    ap.add_argument('--threshold-d4',type=float,default=None)
    ap.add_argument('--threshold-d6',type=float,default=None)
    ap.add_argument('--splits',nargs='+',choices=['internal_val','internal_test','external_val'],default=['internal_val','internal_test','external_val'])
    args=ap.parse_args()
    if not torch.cuda.is_available() or torch.cuda.device_count()!=1:raise EnvironmentError('Set CUDA_VISIBLE_DEVICES=0')
    train_dir=Path(args.training_dir);out=Path(args.output_dir);out.mkdir(parents=True,exist_ok=True)
    cfg=json.loads((train_dir/'run_config.json').read_text())
    mode=cfg['mode'];args.mode=mode;args.max_tokens=int(cfg['max_tokens'])
    tree,desc=get_codebook(cfg['codebook_csv'])
    stored=json.loads((train_dir/'codebook_tree.json').read_text())
    if stored['codes']!=tree.codes or stored['nodes']!=tree.nodes:raise ValueError('Training tree/codebook mismatch')
    weightdir=train_dir/'best'
    state=torch.load(weightdir/'head.pt',map_location='cpu',weights_only=True)
    query=state['query_embeddings']
    expected=len(tree.codes) if mode=='direct' else len(tree.nodes)
    if len(query)!=expected:raise ValueError('Query size does not match checkpoint')
    model=QwenCodeConditionedMIL(cfg['model'],query,mode,args.node_chunk,cfg['lora_r'],cfg['lora_alpha']).to('cuda:0')
    model.load_weights(weightdir);model.eval()
    tok=make_tokenizer(cfg['model'])
    print(f'[LOAD] mode={mode} checkpoint={weightdir} best_metrics={(train_dir/"best_metrics.json")}',flush=True)
    # Validation ALWAYS collected to calibrate thresholds. No calibration on test/external.
    val=collect_split('internal_val',args.val_csv,model,tree,tok,args,torch.device('cuda:0'))
    thresholds={};tables=[]
    for d,manual in ((4,args.threshold_d4),(6,args.threshold_d6)):
        if manual is None:
            thresholds[d],table=pick_threshold(val['d'][d]['y'],val['d'][d]['p'],mode,args.grid_size)
            table['level']=d;tables.append(table)
        else:
            if not 0<=manual<=1:raise ValueError('Invalid threshold override')
            thresholds[d]=float(manual)
    if tables:pd.concat(tables).to_csv(out/'val_threshold_grid.csv',index=False,encoding='utf-8-sig')
    (out/'selected_thresholds.json').write_text(json.dumps({'d4':thresholds[4],'d6':thresholds[6],
        'calibration':'internal_val_micro_f1','mode':mode},indent=2),encoding='utf-8')
    paths={'internal_val':args.val_csv,'internal_test':args.test_csv,'external_val':args.ext_val_csv}
    all_summary=[];all_topk=[]
    for name in args.splits:
        result=val if name=='internal_val' else collect_split(name,paths[name],model,tree,tok,args,torch.device('cuda:0'))
        metrics,topk=write_split(result,tree,thresholds,out,mode)
        all_summary+=metrics;all_topk+=topk
    pd.DataFrame(all_summary).to_csv(out/'final_threshold_metrics.csv',index=False,encoding='utf-8-sig')
    pd.DataFrame(all_topk).to_csv(out/'final_topk_summary.csv',index=False,encoding='utf-8-sig')
    try:
        pd.DataFrame(all_summary).to_excel(out/'final_threshold_metrics.xlsx',index=False)
        pd.DataFrame(all_topk).to_excel(out/'final_topk_summary.xlsx',index=False)
    except ImportError:
        print('[NOTICE] openpyxl unavailable: CSV metrics were saved successfully',flush=True)
    print('[DONE] '+str(out),flush=True)

if __name__=='__main__':main()
