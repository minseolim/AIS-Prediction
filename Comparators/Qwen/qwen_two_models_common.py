"""Shared AIS codebook, case bag, and model definitions for Qwen direct/hier experiments."""
import hashlib, json, os
from pathlib import Path
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
from transformers import AutoModel, AutoTokenizer
from peft import LoraConfig, get_peft_model, set_peft_model_state_dict
from peft.utils import load_peft_weights
from hier_main_6stage_model import PrefixTree, HospitalExamDataset, ExamCollator, conditional_bce

MODEL='Qwen/Qwen3-8B'
TOPKS=(5,10,15,20,30)

def make_tokenizer(name):
    tok=AutoTokenizer.from_pretrained(name,use_fast=True)
    tok.padding_side='right'
    if tok.pad_token_id is None: tok.pad_token=tok.eos_token
    return tok

def get_codebook(path):
    df=pd.read_csv(path,dtype=str,encoding='utf-8-sig').fillna('')
    if not {'code','description'}.issubset(df.columns) or df.empty:
        raise ValueError('Codebook requires code and description')
    if df['description'].str.strip().eq('').any(): raise ValueError('Blank code description')
    tree=PrefixTree(df['code'].tolist())
    return tree,df['description'].tolist()

@torch.inference_mode()
def embed_texts(model_name, tokenizer, texts, device, batch_size=4, max_length=256):
    """Qwen decoder last non-padding token pooling of full descriptions / knowledge texts."""
    encoder=AutoModel.from_pretrained(model_name,dtype=torch.bfloat16,
              attn_implementation='sdpa',low_cpu_mem_usage=True).to(device).eval()
    vectors=[]
    for i in range(0,len(texts),batch_size):
        batch=tokenizer(texts[i:i+batch_size],padding=True,truncation=True,
                        max_length=max_length,return_tensors='pt').to(device)
        h=encoder(**batch,use_cache=False).last_hidden_state
        final=batch['attention_mask'].sum(1)-1
        vectors.append(h[torch.arange(len(final),device=device),final].float().cpu())
        if i%(batch_size*100)==0: print(f'[EMBED] {min(i+batch_size,len(texts))}/{len(texts)}',flush=True)
    del encoder
    torch.cuda.empty_cache()
    result=torch.cat(vectors,0)
    if not torch.isfinite(result).all():raise FloatingPointError('Nonfinite code embeddings')
    return result

def prepare_queries(mode, tree, descriptions, args, tokenizer, device):
    if mode=='direct':
        labels=tree.codes
        texts=descriptions
    else:
        if not args.knowledge_csv:
            raise ValueError('--knowledge-csv required for hierarchy mode')
        tab=pd.read_csv(args.knowledge_csv,dtype=str,encoding='utf-8-sig').fillna('')
        if not {'prefix',args.knowledge_text_column}.issubset(tab):
            raise ValueError('Missing knowledge prefix / text column')
        if tab['prefix'].duplicated().any() or set(tab['prefix'])!=set(tree.nodes):
            raise ValueError('Knowledge prefixes differ from AIS tree')
        tab=tab.set_index('prefix').loc[tree.nodes]
        texts=tab[args.knowledge_text_column].tolist()
        if any(not s.strip() for s in texts):raise ValueError('Empty knowledge text')
        labels=tree.nodes
    fingerprint=hashlib.sha256(json.dumps({'model':args.model,'labels':labels,'texts':texts,
       'pool':'decoder_last_valid_token','max_length':args.code_max_tokens},ensure_ascii=False).encode()).hexdigest()[:20]
    root=Path(args.cache_dir);root.mkdir(parents=True,exist_ok=True)
    cache=root/f'qwen_{mode}_queries_{fingerprint}.pt'
    if cache.exists():
        obj=torch.load(cache,map_location='cpu',weights_only=True)
        if obj['labels']!=labels or obj['texts']!=texts or obj['model']!=args.model:raise ValueError('Cache mismatch')
        print(f'[CACHE HIT] {cache}',flush=True)
        return obj['embeddings']
    print(f'[CACHE MISS] {cache}',flush=True)
    emb=embed_texts(args.model,tokenizer,texts,device,max_length=args.code_max_tokens)
    tmp=cache.with_suffix('.tmp')
    torch.save({'labels':labels,'texts':texts,'model':args.model,'embeddings':emb},tmp)
    os.replace(tmp,cache)
    return emb

class QwenCodeConditionedMIL(nn.Module):
    """Shared decoder+LoRA and identical label-wise token/exam MIL for either output space.

    direct: 1999 full-description code queries, independent BCE, NO hierarchical scoring.
    hierarchy: all D1..D6 knowledge-text queries + trainable node offsets, conditional BCE.
    """
    def __init__(self, name, query_embeddings, mode, node_chunk=64, lora_r=16,
                 lora_alpha=32, head_dim=None):
        super().__init__()
        if mode not in ('direct','hier'):raise ValueError(mode)
        self.mode=mode
        base=AutoModel.from_pretrained(name,dtype=torch.bfloat16,
                     attn_implementation='sdpa',low_cpu_mem_usage=True)
        base.config.use_cache=False
        config=LoraConfig(r=lora_r,lora_alpha=lora_alpha,lora_dropout=.05,
               target_modules=['q_proj','k_proj','v_proj','o_proj','gate_proj','up_proj','down_proj'],bias='none')
        self.encoder=get_peft_model(base,config)
        d=int(base.config.hidden_size)
        if query_embeddings.ndim!=2 or query_embeddings.shape[1]!=d:raise ValueError('Wrong query shape')
        m=query_embeddings.shape[0]
        self.register_buffer('query_embeddings',query_embeddings.float().clone())
        self.node_id_embeddings=None
        if mode=='hier':
            self.node_id_embeddings=nn.Parameter(torch.empty(m,d))
            nn.init.normal_(self.node_id_embeddings,std=.02)
        # Default full 4096-dimension head, matching reference MIL configuration.
        self.head_dim=head_dim or d
        h=self.head_dim
        if h%8:raise ValueError('head_dim must divisible by 8')
        self.q_proj=nn.Linear(d,h,bias=False)
        self.k_proj=nn.Linear(d,h,bias=False)
        self.v_proj=nn.Linear(d,h,bias=False)
        lay=nn.TransformerEncoderLayer(d_model=h,nhead=8,dim_feedforward=4*h,batch_first=True)
        self.exam_transformer=nn.TransformerEncoder(lay,1)
        self.pool_query=nn.Parameter(torch.empty(m,h))
        self.node_weight=nn.Parameter(torch.empty(m,h))
        self.node_bias=nn.Parameter(torch.zeros(m))
        nn.init.normal_(self.pool_query,std=.02)
        nn.init.normal_(self.node_weight,std=.02)
        self.scale=h**(-.5)
        self.code_chunk=int(node_chunk)

    def forward(self,tokens,exam_mask,node_indices=None):
        valid_exam=exam_mask.bool()
        if not valid_exam.any(1).all() or int(valid_exam.sum())!=tokens['input_ids'].size(0):
            raise ValueError('Malformed exam_mask')
        h=self.encoder(**tokens,use_cache=False).last_hidden_state
        k=self.k_proj(h.float());v=self.v_proj(h.float())
        tmask=tokens['attention_mask'].bool()
        nodes=torch.arange(self.query_embeddings.size(0),device=h.device) if node_indices is None else node_indices.to(h.device,dtype=torch.long)
        b,e=valid_exam.shape
        outputs=[]
        for ids in nodes.split(self.code_chunk):
            query=self.query_embeddings[ids]
            if self.node_id_embeddings is not None:query=query+self.node_id_embeddings[ids]
            q=self.q_proj(query)
            scores=torch.einsum('ntd,md->ntm',k,q)*self.scale
            scores=scores.masked_fill(~tmask[:,:,None],torch.finfo(scores.dtype).min)
            attention=F.softmax(scores.float(),dim=1).to(v.dtype)
            pooled_tokens=torch.einsum('ntm,ntd->nmd',attention,v)
            grid=pooled_tokens.new_zeros((b,e,len(ids),self.head_dim))
            grid[valid_exam]=pooled_tokens
            sequence=grid.permute(0,2,1,3).reshape(b*len(ids),e,-1)
            valid=valid_exam[:,None,:].expand(b,len(ids),e).reshape(-1,e)
            sequence=self.exam_transformer(sequence,src_key_padding_mask=~valid)
            transformed=sequence.reshape(b,len(ids),e,-1).permute(0,2,1,3)
            pool_scores=torch.einsum('bemd,md->bem',transformed,self.pool_query[ids])*self.scale
            pool_scores=pool_scores.masked_fill(~valid_exam[:,:,None],torch.finfo(pool_scores.dtype).min)
            alpha=F.softmax(pool_scores.float(),dim=1).to(transformed.dtype)
            pooled=(alpha[:,:,:,None]*transformed).sum(1)
            logits=(pooled*self.node_weight[ids]).sum(-1)+self.node_bias[ids]
            outputs.append(logits)
        out=torch.cat(outputs,1)
        if not torch.isfinite(out).all():raise FloatingPointError('Nonfinite MIL logits')
        return out

    def head_state_dict(self):
        return {k:v.detach().cpu() for k,v in self.state_dict().items() if not k.startswith('encoder.')}

    def save_weights(self,directory):
        directory=Path(directory);directory.mkdir(parents=True,exist_ok=True)
        self.encoder.save_pretrained(str(directory/'adapter'))
        tmp=directory/'head.tmp';torch.save(self.head_state_dict(),tmp)
        os.replace(tmp,directory/'head.pt')

    def load_weights(self,directory):
        directory=Path(directory)
        outcome=set_peft_model_state_dict(self.encoder,load_peft_weights(str(directory/'adapter'),device='cpu'),adapter_name='default')
        if outcome is not None and getattr(outcome,'unexpected_keys',None):
            raise RuntimeError(f'Unexpected adapter weights: {outcome.unexpected_keys}')
        state=torch.load(directory/'head.pt',map_location='cpu',weights_only=True)
        incompat=self.load_state_dict(state,strict=False)
        if incompat.unexpected_keys or any(not k.startswith('encoder.') for k in incompat.missing_keys):
            raise RuntimeError(f'Head state incompatible: {incompat}')

def compute_logits_scores(mode,logits,tree):
    if mode=='direct':
        p6=torch.sigmoid(logits.float())
        # D4: probabilistic OR across full6 codes sharing the same four-digit prefix.
        # This is a DERIVED auxiliary D4 output, not a separately trained classifier.
        codes4=[tree.nodes[i] for i in tree.depth_indices[4]]
        groups=[[j for j,c in enumerate(tree.codes) if c.startswith(p)] for p in codes4]
        p4=torch.stack([1.0-torch.prod(1-p6[:,idx],dim=1) for idx in groups],dim=1)
        return {4:p4,6:p6}
    logscore=tree.cumulative_log_scores(logits).float()
    return {d:torch.exp(logscore[:,tree.depth_indices[d]]) for d in (4,6)}

def target_probs(mode, tree, labels, device):
    if mode=='hier':
        labels4=labels[:,tree.depth_indices[4]]
        labels6=labels[:,tree.depth_indices[6]]
    else:
        labels6=labels
        m4=len(tree.depth_indices[4]);labels4=torch.zeros((len(labels),m4),device=device)
        parent_to_pos={tree.nodes[k]:i for i,k in enumerate(tree.depth_indices[4])}
        for j,code in enumerate(tree.codes):
            labels4[:,parent_to_pos[code[:4]]]=torch.maximum(labels4[:,parent_to_pos[code[:4]]],labels[:,j])
    return {4:labels4,6:labels6}
