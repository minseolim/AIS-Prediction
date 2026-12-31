# -*- coding: utf-8 -*-
"""Dynamic-N hierarchical Hierarchical Main-only inference: threshold metrics + independent Top-K.
Thresholds are fitted on internal_val micro-F1 separately for D1234 and Full6,
then frozen for internal_test and external_val. No model retraining is required.
"""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer

from hier_main_dynamic_n_model import PrefixTree, HospitalExamDataset, ExamCollator, HierarchicalPrefixMainMIL

TOPKS = (5, 10, 15, 20, 30)


def jlist(seq):
    return json.dumps(list(seq), ensure_ascii=False)


def full7_map_from_csv(path, six_codes):
    if not path:
        return None
    df = pd.read_csv(path, dtype=str, encoding='utf-8-sig').fillna('')
    if 'full7' not in df.columns or not df['full7'].str.fullmatch(r'\d{7}').all():
        raise ValueError('Full7 lookup requires a valid full7 column of 7-digit codes')
    mp = {}
    for c in df['full7']:
        mp.setdefault(c[:6], set()).add(c)
    if set(mp) - set(six_codes):
        raise ValueError('Lookup has 6-digit prefixes outside model codebook')
    return {k: sorted(v) for k, v in mp.items()}


def threshold_grid():
    # Hierarchical path probabilities can be much smaller than 0.05.
    return np.unique(np.r_[np.geomspace(1e-9, 0.1, 161),
                              np.arange(0.105, 0.951, 0.005), 0.99])


def metrics_at_threshold(y, p, threshold):
    truth = y.astype(bool)
    pred = p >= threshold
    tp = int(np.logical_and(pred, truth).sum())
    fp = int(np.logical_and(pred, ~truth).sum())
    fn = int(np.logical_and(~pred, truth).sum())
    precision = tp/(tp+fp) if tp+fp else 0.0
    recall = tp/(tp+fn) if tp+fn else 0.0
    f1 = 2*precision*recall/(precision+recall) if precision+recall else 0.0
    return {'threshold': float(threshold), 'micro_precision': precision,
            'micro_recall': recall, 'micro_f1': f1,
            'exact_match': float(np.all(pred == truth, axis=1).mean()),
            'sample_level_accuracy': float(np.any(pred & truth, axis=1).mean()),
            'inclusive_accuracy': float(np.all(~truth | pred, axis=1).mean()),
            'tp': tp, 'fp': fp, 'fn': fn, 'n_cases': len(y),
            'total_gt_codes': int(truth.sum())}


def select_threshold(y, p, grid):
    # Deterministic tie breaking: F1, recall, then higher threshold.
    records = [metrics_at_threshold(y, p, float(t)) for t in grid]
    best = max(records, key=lambda r: (r['micro_f1'], r['micro_recall'], r['threshold']))
    return float(best['threshold']), pd.DataFrame(records)


@torch.inference_mode()
def collect_split(name, path, model, tree, tokenizer, device, amp_dtype,
                  batch_size, max_tokens, hospital, hospital_column):
    dataset = HospitalExamDataset(path, tree, hospital, hospital_column)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False,
                        collate_fn=ExamCollator(tokenizer, max_tokens), num_workers=0,
                        pin_memory=device.type == 'cuda')
    depth_idx = {4: tree.depth_indices[4], 6: tree.depth_indices[6]}
    truth = {4: [], 6: []}
    prob = {4: [], 6: []}
    case_ids, n_exams = [], []
    model.eval()
    for step, batch in enumerate(loader, 1):
        tokens = {k: v.to(device, non_blocking=True) for k, v in batch['tokens'].items()}
        mask = batch['exam_mask'].to(device, non_blocking=True)
        with torch.autocast(device_type=device.type, dtype=amp_dtype,
                            enabled=amp_dtype is not None):
            logits = model(tokens, mask)
        cumulative = tree.cumulative_log_scores(logits).float()
        if not torch.isfinite(cumulative).all():
            raise ValueError(f'Nonfinite scores in {name}, batch {step}')
        case_ids.extend(batch['case_ids'])
        n_exams.extend(batch['exam_mask'].sum(1).tolist())
        labels = batch['labels'].numpy()
        for d in (4, 6):
            idx = depth_idx[d]
            truth[d].append(labels[:, idx].astype(np.uint8))
            prob[d].append(torch.exp(cumulative[:, idx]).cpu().numpy().astype(np.float32))
        if step % 25 == 0 or step == len(loader):
            print(f'[{name}] batches={step}/{len(loader)} cases={len(case_ids)}', flush=True)
    if len(case_ids) != len(set(case_ids)):
        raise ValueError(f'Duplicate cases in {name}')
    return {'name': name, 'case_ids': case_ids, 'n_exams': n_exams,
            'y': {d: np.concatenate(truth[d]) for d in (4, 6)},
            'p': {d: np.concatenate(prob[d]) for d in (4, 6)}}


def save_split(data, tree, thresholds, out_root, full7_map=None):
    name = data['name']
    dest = out_root / name
    dest.mkdir(parents=True, exist_ok=True)
    code_groups = {d: [tree.nodes[j] for j in tree.depth_indices[d]] for d in (4, 6)}
    report_metrics, topk_rows, long_rows = [], [], {4: [], 6: [], 7: []}
    orders = {d: np.argsort(-data['p'][d], axis=1, kind='stable') for d in (4, 6)}
    for d, level in ((4, 'd1234'), (6, 'full6')):
        y, p = data['y'][d], data['p'][d]
        t = thresholds[d]
        met = metrics_at_threshold(y, p, t)
        met.update({'split': name, 'level': level,
                    'threshold_source': 'internal_val_global_micro_f1',
                    'n_labels': len(code_groups[d])})
        for k in TOPKS:
            selected = orders[d][:, :min(k, y.shape[1])]
            hit = np.take_along_axis(y, selected, axis=1).astype(bool)
            hits = int(hit.sum())
            total = int(y.sum())
            recall = hits/total if total else 0.0
            sample_hit = float(hit.any(axis=1).mean())
            met[f'micro_recall_at_{k}'] = recall
            met[f'sample_hit_at_{k}'] = sample_hit
            topk_rows.append({'split': name, 'level': level, 'top_k': k,
                              'n_cases': len(y), 'total_gt_codes': total,
                              'recovered_gt_codes': hits, 'micro_recall_at_k': recall,
                              'sample_hit_at_k': sample_hit})
        report_metrics.append(met)

    case_rows = []
    for i, cid in enumerate(data['case_ids']):
        row = {'split': name, 'case_id': cid, 'n_exams': data['n_exams'][i]}
        for d, level in ((4, 'd1234'), (6, 'full6')):
            y = data['y'][d][i].astype(bool)
            p = data['p'][d][i]
            codes = code_groups[d]
            threshold = thresholds[d]
            pred = p >= threshold
            pred_idx = np.flatnonzero(pred)
            gt_idx = np.flatnonzero(y)
            row[f'gt_{level}'] = jlist([codes[j] for j in gt_idx])
            row[f'pred_{level}_threshold'] = jlist([codes[j] for j in pred_idx])
            row[f'pred_{level}_threshold_probs'] = jlist([round(float(p[j]), 8) for j in pred_idx])
            row[f'threshold_{level}'] = threshold
            row[f'n_gt_{level}'] = len(gt_idx)
            row[f'n_pred_{level}_threshold'] = len(pred_idx)
            row[f'sample_hit_{level}_threshold'] = int(bool(np.any(pred & y)))
            row[f'inclusive_{level}_threshold'] = int(bool(np.all(~y | pred)))
            row[f'exact_match_{level}_threshold'] = int(bool(np.array_equal(pred, y)))
            rank = orders[d][i]
            for k in TOPKS:
                idx = rank[:min(k, len(rank))]
                row[f'top{k}_{level}'] = jlist([codes[j] for j in idx])
                row[f'top{k}_{level}_probabilities'] = jlist([round(float(p[j]), 8) for j in idx])
                row[f'top{k}_{level}_hits'] = int(y[idx].sum())
            for place, j in enumerate(rank[:30], 1):
                long_rows[d].append({'split': name, 'case_id': cid, 'rank': place,
                                     'code': codes[j], 'probability': float(p[j]),
                                     'log_score': float(np.log(max(p[j], 1e-38))),
                                     'is_true': int(y[j])})
        if full7_map is not None:
            # Only predicted candidate list: no 7-digit truth available in this dataset.
            ranking = []
            for j in orders[6][i]:
                c6 = code_groups[6][j]
                ranking.extend((c7, float(data['p'][6][i, j]))
                               for c7 in full7_map.get(c6, []))
            ranking.sort(key=lambda e: (-e[1], e[0]))
            for k in TOPKS:
                row[f'top{k}_full7'] = jlist([code for code, _ in ranking[:k]])
            for place, (code, score) in enumerate(ranking[:30], 1):
                long_rows[7].append({'split': name, 'case_id': cid, 'rank': place,
                                     'full7': code, 'probability': score})
        case_rows.append(row)

    pd.DataFrame(case_rows).to_csv(dest/'case_predictions.csv', index=False, encoding='utf-8-sig')
    pd.DataFrame(report_metrics).to_csv(dest/'threshold_metrics.csv', index=False, encoding='utf-8-sig')
    (dest/'threshold_metrics.json').write_text(json.dumps(report_metrics, indent=2), encoding='utf-8')
    pd.DataFrame(topk_rows).to_csv(dest/'topk_summary.csv', index=False, encoding='utf-8-sig')
    for d, filename in ((4, 'd1234_ranked_top30.csv'), (6, 'full6_ranked_top30.csv'),
                        (7, 'full7_ranked_top30.csv')):
        if d != 7 or full7_map is not None:
            pd.DataFrame(long_rows[d]).to_csv(dest/filename, index=False, encoding='utf-8-sig')
    np.savez_compressed(dest/'probabilities.npz',
                        case_ids=np.asarray(data['case_ids'], dtype=str),
                        codes4=np.asarray(code_groups[4], dtype=str),
                        codes6=np.asarray(code_groups[6], dtype=str),
                        y4=data['y'][4], p4=data['p'][4],
                        y6=data['y'][6], p6=data['p'][6])
    for m in report_metrics:
        print(f"[METRIC] {name} {m['level']}: thr={m['threshold']:.8g} "
              f"P={m['micro_precision']:.4f} R={m['micro_recall']:.4f} "
              f"F1={m['micro_f1']:.4f} top10_R={m['micro_recall_at_10']:.4f}", flush=True)
    return report_metrics, topk_rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--checkpoint', required=True)
    ap.add_argument('--val-csv', required=True)
    ap.add_argument('--test-csv', required=True)
    ap.add_argument('--ext-val-csv', required=True)
    ap.add_argument('--output-dir', required=True)
    ap.add_argument('--batch-size', type=int, default=1)
    ap.add_argument('--hospital', default=None)
    ap.add_argument('--hospital-column', default='hospital')
    ap.add_argument('--full7-lookup-csv', default=None)
    ap.add_argument('--threshold-full6', type=float, default=None,
                    help='Optional fixed Full6 threshold instead of selecting on validation')
    ap.add_argument('--threshold-d1234', type=float, default=None,
                    help='Optional fixed D1234 threshold instead of selecting on validation')
    args = ap.parse_args()
    if args.batch_size < 1:
        raise ValueError('batch-size must be >= 1')
    ckpt = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
    if ckpt.get('architecture') != 'hier_prefix_main_only_dynamic_n_v1':
        raise ValueError(f"Checkpoint architecture mismatch: {ckpt.get('architecture')}")
    tree = PrefixTree(ckpt['codes'])
    if tree.nodes != ckpt['nodes']:
        raise ValueError('Checkpoint tree mismatch')
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    amp_dtype = torch.bfloat16 if device.type == 'cuda' and torch.cuda.is_bf16_supported() else None
    model = HierarchicalPrefixMainMIL(ckpt['model_name'], ckpt['model_state']['prefix_embeddings'],
                    code_chunk=int(ckpt['node_chunk'])).to(device)
    model.load_state_dict(ckpt['model_state'], strict=True)
    tokenizer = AutoTokenizer.from_pretrained(ckpt['model_name'], use_fast=True)
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    full7_map = full7_map_from_csv(args.full7_lookup_csv, tree.codes)
    files = [('internal_val', args.val_csv), ('internal_test', args.test_csv),
             ('external_val', args.ext_val_csv)]
    for label, path in files:
        if not Path(path).is_file():
            raise FileNotFoundError(f'{label}: {path}')

    val = collect_split('internal_val', args.val_csv, model, tree, tokenizer, device,
                        amp_dtype, args.batch_size, int(ckpt['max_tokens']),
                        args.hospital, args.hospital_column)
    thresholds = {}
    for d, override in ((4, args.threshold_d1234), (6, args.threshold_full6)):
        if override is None:
            thresholds[d], table = select_threshold(val['y'][d], val['p'][d], threshold_grid())
            table.to_csv(out/('val_threshold_grid_d1234.csv' if d == 4 else 'val_threshold_grid_full6.csv'),
                         index=False, encoding='utf-8-sig')
        else:
            if not 0 <= override <= 1:
                raise ValueError('Threshold must be within [0,1]')
            thresholds[d] = override
    (out/'selected_thresholds.json').write_text(
        json.dumps({'d1234': thresholds[4], 'full6': thresholds[6],
                    'source': 'internal_val_global_micro_f1_or_user_override'}, indent=2),
        encoding='utf-8')
    print(f'[THRESHOLDS] D1234={thresholds[4]:.8g} Full6={thresholds[6]:.8g}', flush=True)

    all_metrics, all_topk = [], []
    for ix, (split, path) in enumerate(files):
        ds = val if ix == 0 else collect_split(split, path, model, tree, tokenizer, device,
                                               amp_dtype, args.batch_size, int(ckpt['max_tokens']),
                                               args.hospital, args.hospital_column)
        metrics, topk = save_split(ds, tree, thresholds, out, full7_map)
        all_metrics.extend(metrics)
        all_topk.extend(topk)
    frame = pd.DataFrame(all_metrics)
    frame.to_csv(out/'final_threshold_metrics.csv', index=False, encoding='utf-8-sig')
    frame.to_excel(out/'final_threshold_metrics.xlsx', index=False)
    tk = pd.DataFrame(all_topk)
    tk.to_csv(out/'final_topk_summary.csv', index=False, encoding='utf-8-sig')
    tk.to_excel(out/'final_topk_summary.xlsx', index=False)
    print('[DONE] Threshold and Top-K inference completed.', flush=True)
    print(frame[['split','level','threshold','micro_precision','micro_recall','micro_f1',
                 'exact_match','sample_level_accuracy','inclusive_accuracy','micro_recall_at_10']]
          .to_string(index=False), flush=True)


if __name__ == '__main__':
    main()
