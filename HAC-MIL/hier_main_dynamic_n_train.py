"""Hospital exam-MIL prefix hierarchy training; main-only, six digit-by-digit stages."""
import argparse
import json
import math
import os
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, AutoConfig

from hier_main_dynamic_n_model import (MODEL_NAME, PrefixTree, HospitalExamDataset,
    ExamCollator, frozen_code_embeddings, make_prefix_embeddings,
    HierarchicalPrefixMainMIL, conditional_bce)

TOPKS = (5, 10, 15, 20, 30)


def move(batch, device):
    tokens = {k: v.to(device, non_blocking=True) for k, v in batch['tokens'].items()}
    return tokens, batch['exam_mask'].to(device), batch['labels'].to(device), batch['eligible'].to(device)


def topk_summary(y, scores, tree):
    out = {}
    for label, indices in [('d1234', tree.depth_indices[4]), ('full6', tree.depth_indices[6])]:
        truth = y[:, indices].bool()
        sc = scores[:, indices]
        order = torch.argsort(sc, dim=1, descending=True, stable=True)
        total = int(truth.sum())
        out[label + '_total_gt'] = total
        for k in TOPKS:
            pred = order[:, :min(k, len(indices))]
            hits = truth.gather(1, pred)
            out[f'{label}_recall_at_{k}'] = int(hits.sum()) / total if total else 0.0
            out[f'{label}_sample_hit_at_{k}'] = float(hits.any(1).float().mean())
    return out


@torch.inference_mode()
def evaluate(model, loader, device, amp_dtype, tree):
    model.eval()
    ys, scs = [], []
    loss_sum = 0.0
    for num, batch in enumerate(loader, 1):
        tokens, exam_mask, y, eligible = move(batch, device)
        with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
            logits = model(tokens, exam_mask)
            idx = torch.arange(len(tree.nodes), device=device)
            loss = conditional_bce(logits, y, eligible, idx, tree)
        scores = tree.cumulative_log_scores(logits)
        ys.append(y.cpu())
        scs.append(scores.cpu())
        loss_sum += float(loss) * y.shape[0]
    y, scores = torch.cat(ys), torch.cat(scs)
    return {'conditional_bce': loss_sum/len(loader.dataset), 'n_cases': len(loader.dataset),
            **topk_summary(y, scores, tree)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--train-csv', required=True)
    ap.add_argument('--val-csv', required=True)
    ap.add_argument('--codebook-csv', required=True)
    ap.add_argument('--output-dir', required=True)
    ap.add_argument('--hospital', default=None)
    ap.add_argument('--hospital-column', default='hospital')
    ap.add_argument('--model', default=MODEL_NAME)
    ap.add_argument('--epochs', type=int, default=30)
    ap.add_argument('--batch-size', type=int, default=1)
    ap.add_argument('--eval-batch-size', type=int, default=1)
    ap.add_argument('--grad-accum', type=int, default=8)
    ap.add_argument('--max-tokens', type=int, default=4096)
    ap.add_argument('--node-chunk', type=int, default=16)
    ap.add_argument('--lr', type=float, default=2e-5)
    ap.add_argument('--weight-decay', type=float, default=0.01)
    ap.add_argument('--warmup-ratio', type=float, default=0.05)
    ap.add_argument('--patience', type=int, default=5)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--log-every', type=int, default=100)
    ap.add_argument('--num-workers', type=int, default=0)
    ap.add_argument('--no-gradient-checkpointing', action='store_true')
    args = ap.parse_args()
    if min(args.batch_size, args.eval_batch_size, args.grad_accum, args.node_chunk) < 1:
        raise ValueError('Batch sizes, accum and node chunk must be positive')
    os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
        torch.set_float32_matmul_precision('high')
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    dtype = torch.bfloat16 if device.type == 'cuda' and torch.cuda.is_bf16_supported() else None
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    cb = pd.read_csv(args.codebook_csv, dtype=str, encoding='utf-8-sig').fillna('')
    if not {'code','description'}.issubset(cb.columns) or cb['description'].str.strip().eq('').any():
        raise ValueError('Need nonblank code,description in codebook')
    codes, descriptions = cb['code'].tolist(), cb['description'].tolist()
    tree = PrefixTree(codes)
    print(f'[TREE] codes={len(codes)} nodes={len(tree.nodes)} depth_counts=' +
          str({d:len(tree.depth_indices[d]) for d in range(1,7)}), flush=True)
    train = HospitalExamDataset(args.train_csv, tree, args.hospital, args.hospital_column)
    val = HospitalExamDataset(args.val_csv, tree, args.hospital, args.hospital_column)
    print(f'[DATA] train={len(train)} val={len(val)} device={device}', flush=True)
    tokenizer = AutoTokenizer.from_pretrained(args.model, use_fast=True)
    config = AutoConfig.from_pretrained(args.model)
    if args.max_tokens > int(config.max_position_embeddings):
        raise ValueError('max_tokens exceeds backbone capacity')
    collate = ExamCollator(tokenizer, args.max_tokens)
    train_loader = DataLoader(train, batch_size=args.batch_size, shuffle=True, collate_fn=collate,
                              num_workers=args.num_workers, pin_memory=device.type == 'cuda')
    val_loader = DataLoader(val, batch_size=args.eval_batch_size, shuffle=False, collate_fn=collate,
                            num_workers=args.num_workers, pin_memory=device.type == 'cuda')
    cache = out / 'frozen_code_embeddings.pt'
    if cache.exists():
        obj = torch.load(cache, map_location='cpu', weights_only=False)
        if obj['codes'] != codes or obj['descriptions'] != descriptions or obj['model_name'] != args.model:
            raise ValueError('Cache codebook/model mismatch')
        vectors = obj['embeddings']
        print('[CACHE] frozen code embeddings loaded', flush=True)
    else:
        vectors = frozen_code_embeddings(args.model, tokenizer, descriptions, device)
        torch.save({'codes':codes, 'descriptions':descriptions, 'model_name':args.model,
                    'embeddings':vectors}, cache)
    prefixes = make_prefix_embeddings(vectors, tree)
    model = HierarchicalPrefixMainMIL(args.model, prefixes, code_chunk=args.node_chunk).to(device)
    if not args.no_gradient_checkpointing:
        model.encoder.gradient_checkpointing_enable()
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad),
                                  lr=args.lr, weight_decay=args.weight_decay)
    updates_epoch = math.ceil(len(train_loader)/args.grad_accum)
    updates_total = updates_epoch * args.epochs
    warmup = int(updates_total*args.warmup_ratio)
    def lr_factor(step):
        if step < warmup:
            return (step+1)/max(warmup, 1)
        r = (step-warmup)/max(updates_total-warmup, 1)
        return max(0.0, 0.5*(1+math.cos(math.pi*r)))
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_factor)
    (out/'run_config.json').write_text(json.dumps(vars(args), indent=2, ensure_ascii=False), encoding='utf-8')
    (out/'prefix_tree.json').write_text(json.dumps({'codes': codes, 'nodes': tree.nodes}, ensure_ascii=False), encoding='utf-8')
    history = []
    best = -1.0
    bad = 0
    global_step = 0
    for epoch in range(1, args.epochs+1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        running = 0.0
        seen = 0
        for step, batch in enumerate(train_loader):
            tokens, exam_mask, y, eligible = move(batch, device)
            # Only compute children whose parents are GT-positive (plus first digit).
            idx = torch.where(eligible.any(dim=0))[0]
            group_start = (step//args.grad_accum)*args.grad_accum
            group_size = min(args.grad_accum, len(train_loader)-group_start)
            with torch.autocast(device_type=device.type, dtype=dtype, enabled=dtype is not None):
                logits = model(tokens, exam_mask, node_indices=idx)
                loss = conditional_bce(logits, y, eligible, idx, tree)
            (loss/group_size).backward()
            running += float(loss.detach())*len(batch['case_ids'])
            seen += len(batch['case_ids'])
            if (step+1)%args.grad_accum==0 or step+1==len(train_loader):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1
            if (step+1)%args.log_every == 0:
                print(f'[TRAIN] epoch={epoch} step={step+1}/{len(train_loader)} loss={running/seen:.6f}', flush=True)
        metrics = evaluate(model, val_loader, device, dtype, tree)
        metrics.update({'epoch': epoch, 'train_loss':running/seen, 'global_step':global_step})
        history.append(metrics)
        pd.DataFrame(history).to_csv(out/'history.csv', index=False)
        print('[EPOCH] '+json.dumps(metrics, ensure_ascii=False), flush=True)
        # No threshold. Select on cumulative-path full6 Recall@10 (tie: lower loss).
        objective = metrics['full6_recall_at_10']
        if objective > best + 1e-10:
            best, bad = objective, 0
            checkpoint = {'architecture':'hier_prefix_main_only_dynamic_n_v1', 'model_state':model.state_dict(),
                          'codes':codes, 'descriptions':descriptions, 'nodes':tree.nodes,
                          'model_name':args.model, 'node_chunk':args.node_chunk,
                          'max_tokens':args.max_tokens, 'exam_padding':'dynamic_batch_max',
                          'best_epoch':epoch, 'val_metrics':metrics}
            temp = out/'best_model.tmp'
            torch.save(checkpoint, temp)
            os.replace(temp, out/'best_model.pt')
            (out/'best_val_metrics.json').write_text(json.dumps(metrics, indent=2), encoding='utf-8')
            print(f'[BEST] epoch={epoch} full6_recall@10={best:.6f}', flush=True)
        else:
            bad += 1
            if bad >= args.patience:
                print(f'[EARLY STOP] epoch={epoch}', flush=True)
                break
    print(f'[DONE] best_full6_recall@10={best:.6f} checkpoint={out/"best_model.pt"}', flush=True)


if __name__=='__main__':
    main()
