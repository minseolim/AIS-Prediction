"""Exhaustive hierarchy-valid cumulative log-sigmoid Top-K inference.

Uses ONE encoder pass per exam bag and ALL prefix nodes, with no threshold/pruning.
Ranks D1234 and full6 separately; optional full7 via validated external mapping CSV.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer

from hier_main_dynamic_n_model import (PrefixTree, HospitalExamDataset, ExamCollator,
                               HierarchicalPrefixMainMIL)
from hier_main_dynamic_n_train import move, TOPKS


def jlist(items):
    return json.dumps(list(items), ensure_ascii=False)


def full7_map_from_csv(path, six_codes):
    if not path:
        return None
    tab = pd.read_csv(path, dtype=str, encoding='utf-8-sig').fillna('')
    if 'full7' not in tab.columns:
        raise ValueError('Full7 lookup CSV must have full7 column of 7 digit numeric strings')
    valid = tab['full7'].str.fullmatch(r'\d{7}')
    if not valid.all():
        raise ValueError('Invalid 7 digit code in full7 lookup')
    mapping = {}
    for c in tab['full7']:
        mapping.setdefault(c[:6], set()).add(c)
    if set(mapping) - set(six_codes):
        raise ValueError('Full7 lookup contains six-digit prefixes outside checkpoint codebook')
    return {k: sorted(v) for k,v in mapping.items()}


@torch.inference_mode()
def run_split(split, csv_path, model, tree, tokenizer, device, amp_dtype,
              batch_size, max_tokens, out, hospital, hospital_column, full7_map=None):
    data = HospitalExamDataset(csv_path, tree, hospital, hospital_column)
    loader = DataLoader(data, batch_size=batch_size, shuffle=False,
                        collate_fn=ExamCollator(tokenizer, max_tokens), num_workers=0,
                        pin_memory=device.type=='cuda')
    node_groups = {4: tree.depth_indices[4], 6: tree.depth_indices[6]}
    code_groups = {d:[tree.nodes[i] for i in inds] for d,inds in node_groups.items()}
    case_rows, long4, long6, long7 = [], [], [], []
    summary = {(d,k):{'hits':0, 'total':0, 'sample_hits':0} for d in (4,6) for k in TOPKS}
    full7_summary = {k:{'hits':0, 'total':0, 'sample_hits':0} for k in TOPKS}
    model.eval()
    num_cases = 0
    for batch_id, batch in enumerate(loader, 1):
        tokens, exam_mask, _, _ = move(batch, device)
        with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
            logits = model(tokens, exam_mask)
        cumulative = tree.cumulative_log_scores(logits).cpu().numpy()
        for i, cid in enumerate(batch['case_ids']):
            num_cases += 1
            truth6 = set(batch['codes'][i])
            truth4 = {c[:4] for c in truth6}
            row = {'split':split, 'case_id':cid, 'gt_full6':jlist(sorted(truth6)),
                   'gt_d1234':jlist(sorted(truth4)), 'n_gt_full6':len(truth6),
                   'n_gt_d1234':len(truth4)}
            for d, truth, long_rows in ((4,truth4,long4), (6,truth6,long6)):
                idx = node_groups[d]
                codes = code_groups[d]
                vals = cumulative[i, idx]
                order = np.argsort(-vals, kind='stable')
                ranked = [codes[j] for j in order]
                ranked_sc = [float(vals[j]) for j in order]
                tag = 'd1234' if d==4 else 'full6'
                for k in TOPKS:
                    preds = ranked[:k]
                    hits = sorted(truth.intersection(preds))
                    metric = summary[(d,k)]
                    metric['hits'] += len(hits)
                    metric['total'] += len(truth)
                    metric['sample_hits'] += int(bool(hits))
                    row[f'top{k}_{tag}'] = jlist(preds)
                    row[f'top{k}_{tag}_log_scores'] = jlist([round(x,7) for x in ranked_sc[:k]])
                    row[f'top{k}_{tag}_hits'] = len(hits)
                    row[f'top{k}_{tag}_matched'] = jlist(hits)
                for rank,(code,score) in enumerate(zip(ranked[:30], ranked_sc[:30]),1):
                    long_rows.append({'split':split,'case_id':cid,'rank':rank,'code':code,
                                      'log_score':score,'path_probability_product':float(np.exp(score)),
                                      'is_true':int(code in truth)})
            # Optional full7 inherits full6 log score. Ambiguous mappings share score.
            if full7_map is not None:
                ranked7 = []
                for j,code in enumerate(code_groups[6]):
                    score = float(cumulative[i,node_groups[6][j]])
                    ranked7.extend((f7,score) for f7 in full7_map.get(code,[]))
                ranked7.sort(key=lambda x:(-x[1],x[0]))
                # No actual full7 ground truth in the current six-digit CaseDataset.
                # Export candidate ranking only; do not invent full7 GT metrics.
                for k in TOPKS:
                    row[f'top{k}_full7'] = jlist([c for c,_ in ranked7[:k]])
                for rank,(code,score) in enumerate(ranked7[:30],1):
                    long7.append({'split':split,'case_id':cid,'rank':rank,'full7':code,
                                  'log_score':score,'path_probability_product':float(np.exp(score))})
            case_rows.append(row)
        if batch_id%25==0 or batch_id==len(loader):
            print(f'[{split}] cases={num_cases}/{len(data)} batches={batch_id}/{len(loader)}',flush=True)
    splitdir = out/split
    splitdir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(case_rows).to_csv(splitdir/'case_predictions.csv',index=False,encoding='utf-8-sig')
    pd.DataFrame(long4).to_csv(splitdir/'d1234_ranked_top30.csv',index=False,encoding='utf-8-sig')
    pd.DataFrame(long6).to_csv(splitdir/'full6_ranked_top30.csv',index=False,encoding='utf-8-sig')
    if full7_map is not None:
        pd.DataFrame(long7).to_csv(splitdir/'full7_ranked_top30.csv',index=False,encoding='utf-8-sig')
    result=[]
    for d,tag in ((4,'d1234'),(6,'full6')):
        for k in TOPKS:
            m=summary[(d,k)]
            result.append({'split':split,'level':tag,'top_k':k,'n_cases':num_cases,
                           'total_gt_codes':m['total'],'recovered_gt_codes':m['hits'],
                           'micro_recall_at_k':m['hits']/m['total'] if m['total'] else 0,
                           'sample_hit_at_k':m['sample_hits']/num_cases})
    pd.DataFrame(result).to_csv(splitdir/'topk_summary.csv', index=False,encoding='utf-8-sig')
    return result


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--checkpoint',required=True)
    ap.add_argument('--val-csv',required=True)
    ap.add_argument('--test-csv',required=True)
    ap.add_argument('--ext-val-csv',required=True)
    ap.add_argument('--output-dir',required=True)
    ap.add_argument('--batch-size',type=int,default=1)
    ap.add_argument('--hospital',default=None)
    ap.add_argument('--hospital-column',default='hospital')
    ap.add_argument('--full7-lookup-csv',default=None,
                    help='Optional validated codebook CSV with full7 column; candidate ranks only')
    args=ap.parse_args()
    if args.batch_size<1:
        raise ValueError('batch-size must be >= 1')
    ckpt=torch.load(args.checkpoint,map_location='cpu',weights_only=False)
    if ckpt.get('architecture')!='hier_prefix_main_only_dynamic_n_v1':
        raise ValueError('Checkpoint architecture mismatch')
    tree=PrefixTree(ckpt['codes'])
    if tree.nodes != ckpt['nodes']:
        raise ValueError('Checkpoint prefix tree mismatch')
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    dtype=torch.bfloat16 if device.type=='cuda' and torch.cuda.is_bf16_supported() else None
    model=HierarchicalPrefixMainMIL(ckpt['model_name'],ckpt['model_state']['prefix_embeddings'],
                                    code_chunk=int(ckpt['node_chunk'])).to(device)
    model.load_state_dict(ckpt['model_state'],strict=True)
    model.eval()
    tokenizer=AutoTokenizer.from_pretrained(ckpt['model_name'],use_fast=True)
    out=Path(args.output_dir)
    out.mkdir(parents=True,exist_ok=True)
    full7=full7_map_from_csv(args.full7_lookup_csv,tree.codes)
    all_rows=[]
    for name,path in [('internal_val',args.val_csv),('internal_test',args.test_csv),
                      ('external_val',args.ext_val_csv)]:
        if not Path(path).is_file():
            raise FileNotFoundError(f'{name}: {path}')
        all_rows.extend(run_split(name,path,model,tree,tokenizer,device,dtype,args.batch_size,
                                  int(ckpt['max_tokens']),out,args.hospital,args.hospital_column,full7))
    df=pd.DataFrame(all_rows)
    df.to_csv(out/'final_topk_summary.csv',index=False,encoding='utf-8-sig')
    df.to_excel(out/'final_topk_summary.xlsx',index=False)
    print('[DONE]\n'+df.to_string(index=False),flush=True)


if __name__=='__main__':
    main()
