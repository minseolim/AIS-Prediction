"""Qwen3-8B LoRA + exam-MIL: direct 6-digit and 6-depth prefix hierarchy."""
import argparse,json,math,os,random,time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader
from qwen_two_models_common import (MODEL,TOPKS,get_codebook,make_tokenizer,
    prepare_queries,QwenCodeConditionedMIL,compute_logits_scores,target_probs)
from main_only_dynamic_n_model import CaseDataset as DirectDataset, ExamCollator as DirectCollator
from hier_main_6stage_model import HospitalExamDataset as HierDataset, ExamCollator as HierCollator,conditional_bce


def move(batch,device):
    return ({k:v.to(device,non_blocking=True) for k,v in batch['tokens'].items()},
        batch['exam_mask'].to(device,non_blocking=True),batch['labels'].to(device,non_blocking=True),
        batch.get('eligible',None).to(device,non_blocking=True) if 'eligible' in batch else None)

@torch.inference_mode()
def evaluate(model,loader,mode,tree,device):
    model.eval();record={d:{'truth':[],'prob':[]} for d in (4,6)};loss_sum=0.;seen=0
    for count,batch in enumerate(loader,1):
        tokens,mask,y,elig=move(batch,device)
        with torch.autocast('cuda',dtype=torch.bfloat16):
            logits=model(tokens,mask)
            if mode=='direct': loss=F.binary_cross_entropy_with_logits(logits.float(),y.float())
            else: loss=conditional_bce(logits,y,elig,torch.arange(len(tree.nodes),device=device),tree)
        if not torch.isfinite(loss):raise FloatingPointError('Nonfinite validation BCE')
        ps=compute_logits_scores(mode,logits,tree)
        ys=target_probs(mode,tree,y,device)
        for d in (4,6):
            record[d]['truth'].append(ys[d].bool().cpu())
            record[d]['prob'].append(ps[d].float().cpu())
        seen+=len(y);loss_sum+=float(loss)*len(y)
        if count%50==0:print(f'[VAL] batches={count}/{len(loader)}',flush=True)
    summary={'conditional_bce':loss_sum/seen,'n_cases':seen}
    for d,tag in ((4,'d1234'),(6,'full6')):
        truth=torch.cat(record[d]['truth']);p=torch.cat(record[d]['prob'])
        order=torch.argsort(p,dim=1,descending=True,stable=True)
        total=int(truth.sum())
        for k in TOPKS:
            matches=truth.gather(1,order[:,:min(k,len(order[0]))])
            summary[f'{tag}_recall_at_{k}']=int(matches.sum())/total if total else 0.
            summary[f'{tag}_sample_hit_at_{k}']=float(matches.any(1).float().mean())
    return summary


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--mode',choices=['direct','hier'],required=True)
    ap.add_argument('--model',default=MODEL)
    ap.add_argument('--train-csv',required=True)
    ap.add_argument('--val-csv',required=True)
    ap.add_argument('--codebook-csv',required=True)
    ap.add_argument('--knowledge-csv',default=None,help='Required for --mode hier, output of build_6stage_knowledge.py')
    ap.add_argument('--knowledge-text-column',default='knowledge_text_pdf_augmented')
    ap.add_argument('--output-dir',required=True)
    ap.add_argument('--cache-dir',required=True)
    ap.add_argument('--code-max-tokens',type=int,default=256)
    ap.add_argument('--max-tokens',type=int,default=4096)
    ap.add_argument('--batch-size',type=int,default=8)
    ap.add_argument('--eval-batch-size',type=int,default=2)
    ap.add_argument('--grad-accum',type=int,default=1)
    ap.add_argument('--node-chunk',type=int,default=64)
    ap.add_argument('--lora-r',type=int,default=16)
    ap.add_argument('--lora-alpha',type=int,default=32)
    ap.add_argument('--epochs',type=int,default=30)
    ap.add_argument('--patience',type=int,default=5)
    ap.add_argument('--lr',type=float,default=1e-5)
    ap.add_argument('--weight-decay',type=float,default=.01)
    ap.add_argument('--warmup-ratio',type=float,default=.05)
    ap.add_argument('--seed',type=int,default=42)
    ap.add_argument('--train-limit',type=int,default=0)
    ap.add_argument('--val-limit',type=int,default=0)
    ap.add_argument('--log-every',type=int,default=50)
    ap.add_argument('--no-gradient-checkpointing',action='store_true')
    args=ap.parse_args()
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported() or torch.cuda.device_count()!=1:
        raise EnvironmentError('Use A100 with CUDA_VISIBLE_DEVICES=0 (one visible GPU)')
    if min(args.batch_size,args.eval_batch_size,args.grad_accum,args.epochs,args.node_chunk,args.lora_r,args.code_max_tokens)<1:
        raise ValueError('Positive hyperparameters required')
    random.seed(args.seed);np.random.seed(args.seed);torch.manual_seed(args.seed);torch.cuda.manual_seed_all(args.seed)
    torch.set_float32_matmul_precision('high')
    os.environ.setdefault('TOKENIZERS_PARALLELISM','false')
    out=Path(args.output_dir)
    if (out/'history.jsonl').exists():raise FileExistsError('Output dir already trained. Choose new output-dir to prevent overwrite')
    out.mkdir(parents=True,exist_ok=True)
    device=torch.device('cuda:0')
    tree,descriptions=get_codebook(args.codebook_csv)
    if args.mode=='direct':
        dictionary={c:j for j,c in enumerate(tree.codes)}
        train=DirectDataset(args.train_csv,dictionary);val=DirectDataset(args.val_csv,dictionary)
        collator_cls=DirectCollator
    else:
        train=HierDataset(args.train_csv,tree);val=HierDataset(args.val_csv,tree)
        collator_cls=HierCollator
    if args.train_limit:train.items=train.items[:args.train_limit]
    if args.val_limit:val.items=val.items[:args.val_limit]
    print(f'[DATA] mode={args.mode} train={len(train)} val={len(val)} leaf={len(tree.codes)} nodes={len(tree.nodes)}',flush=True)
    tok=make_tokenizer(args.model);collate=collator_cls(tok,args.max_tokens)
    tr=DataLoader(train,batch_size=args.batch_size,shuffle=True,collate_fn=collate,num_workers=0,pin_memory=True)
    va=DataLoader(val,batch_size=args.eval_batch_size,shuffle=False,collate_fn=collate,num_workers=0,pin_memory=True)
    queries=prepare_queries(args.mode,tree,descriptions,args,tok,device)
    model=QwenCodeConditionedMIL(args.model,queries,args.mode,args.node_chunk,args.lora_r,args.lora_alpha).to(device)
    if not args.no_gradient_checkpointing:
        model.encoder.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
    trainable=sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f'[MODEL] trainable_parameters={trainable:,} (LoRA and full MIL head)',flush=True)
    opt=torch.optim.AdamW((p for p in model.parameters() if p.requires_grad),lr=args.lr,weight_decay=args.weight_decay)
    total=math.ceil(len(tr)/args.grad_accum)*args.epochs
    warmup=max(1,int(total*args.warmup_ratio))
    def factor(step):
        if step<warmup:return (step+1)/warmup
        progress=(step-warmup)/max(1,total-warmup)
        return max(0.,.5*(1+math.cos(math.pi*progress)))
    scheduler=torch.optim.lr_scheduler.LambdaLR(opt,factor)
    (out/'run_config.json').write_text(json.dumps(vars(args),indent=2,ensure_ascii=False),encoding='utf-8')
    (out/'codebook_tree.json').write_text(json.dumps({'codes':tree.codes,'nodes':tree.nodes},ensure_ascii=False),encoding='utf-8')
    best=-1.;bad=0;updates=0
    for epoch in range(1,args.epochs+1):
        model.train();opt.zero_grad(set_to_none=True);total_loss=0.;cases=0
        t0=time.perf_counter();torch.cuda.reset_peak_memory_stats()
        for step,batch in enumerate(tr):
            tokens,mask,y,eligible=move(batch,device)
            if args.mode=='hier':
                indices=torch.where(eligible.any(0))[0]
            else: indices=None
            with torch.autocast('cuda',dtype=torch.bfloat16):
                logits=model(tokens,mask,node_indices=indices)
                if args.mode=='direct':loss=F.binary_cross_entropy_with_logits(logits.float(),y.float())
                else:loss=conditional_bce(logits,y,eligible,indices,tree)
            if not torch.isfinite(loss):raise FloatingPointError(f'Nonfinite loss epoch={epoch} batch={step}')
            group_start=(step//args.grad_accum)*args.grad_accum
            divisor=min(args.grad_accum,len(tr)-group_start)
            (loss/divisor).backward()
            total_loss+=float(loss.detach())*len(y);cases+=len(y)
            if (step+1)%args.grad_accum==0 or step+1==len(tr):
                gn=torch.nn.utils.clip_grad_norm_((p for p in model.parameters() if p.requires_grad),1.,error_if_nonfinite=True)
                opt.step();scheduler.step();opt.zero_grad(set_to_none=True);updates+=1
            if (step+1)%args.log_every==0 or step+1==len(tr):
                print(f'[TRAIN] mode={args.mode} ep={epoch} batch={step+1}/{len(tr)} loss={total_loss/cases:.5f} peakGiB={torch.cuda.max_memory_allocated()/2**30:.2f}',flush=True)
        train_sec=time.perf_counter()-t0
        metrics=evaluate(model,va,args.mode,tree,device)
        metrics.update({'epoch':epoch,'train_loss':total_loss/cases,'train_seconds':train_sec,'cases_per_sec':cases/train_sec,'global_step':updates})
        print('[EPOCH] '+json.dumps(metrics),flush=True)
        with (out/'history.jsonl').open('a') as f:f.write(json.dumps(metrics)+'\n')
        score=metrics['full6_recall_at_10']
        if score>best+1e-10:
            best=score;bad=0
            model.save_weights(out/'best')
            (out/'best_metrics.json').write_text(json.dumps(metrics,indent=2),encoding='utf-8')
            print(f'[BEST] epoch={epoch} full6_recall@10={score:.6f}',flush=True)
        else:
            bad+=1
            if bad>=args.patience:
                print(f'[EARLY STOP] epoch={epoch} patience={args.patience}',flush=True)
                break
    print(f'[DONE] best_full6_recall@10={best:.6f}',flush=True)

if __name__=='__main__':main()
