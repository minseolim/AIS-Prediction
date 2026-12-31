"""Shared-encoder, main-only, prefix-conditioned exam MIL. No skip branch.

One query per *valid prefix node* (depth 1..6), frozen prefix query formed
by averaging the embeddings of DESCENDANT full-code descriptions.
For each node, output sigmoid P(node positive | its parent positive, report).
"""
import ast
import json
import re
from collections import defaultdict

import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import Dataset
from transformers import AutoModel

MODEL_NAME = 'thomas-sounack/BioClinical-ModernBERT-base'
MAX_TOKENS = 4096


def parse_codes(value):
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return []
    if isinstance(value, (list, tuple, set)):
        return [code for item in value for code in parse_codes(item)]
    s = str(value).strip()
    if not s or s.lower() in ('nan', 'none', 'null'):
        return []
    if s.startswith(('[', '(')):
        try:
            return parse_codes(json.loads(s))
        except (ValueError, TypeError):
            return parse_codes(ast.literal_eval(s))
    if not re.fullmatch(r'\d{6,7}(?:\.\d)?', s):
        raise ValueError(f'Invalid AIS code: {s!r}')
    return [s[:6]]


class PrefixTree:
    def __init__(self, codes):
        self.codes = [str(c) for c in codes]
        if len(set(self.codes)) != len(self.codes) or any(not re.fullmatch(r'\d{6}', c) for c in self.codes):
            raise ValueError('Codebook must have unique six-digit codes')
        self.nodes = sorted({c[:i] for c in self.codes for i in range(1, 7)}, key=lambda x: (len(x), x))
        self.node_to_idx = {node: i for i, node in enumerate(self.nodes)}
        self.children = defaultdict(list)
        for node in self.nodes:
            self.children[node[:-1]].append(node)
        self.depth_indices = {d: [self.node_to_idx[n] for n in self.nodes if len(n) == d]
                              for d in range(1, 7)}
        self.parent_idx = [self.node_to_idx.get(n[:-1], -1) for n in self.nodes]
        self.leaf_node_idx = [self.node_to_idx[c] for c in self.codes]
        self.paths = [[self.node_to_idx[c[:d]] for d in range(1, 7)] for c in self.codes]
        self.descendant_code_indices = [[i for i, c in enumerate(self.codes) if c.startswith(n)]
                                        for n in self.nodes]

    def target_and_mask(self, codes):
        """Conditional BCE only at root children and children of positive GT parents."""
        positives = {c[:d] for c in codes for d in range(1, 7)}
        y = torch.tensor([float(n in positives) for n in self.nodes], dtype=torch.float32)
        eligible = torch.tensor([n[:-1] == '' or n[:-1] in positives for n in self.nodes], dtype=torch.bool)
        return y, eligible

    def cumulative_log_scores(self, conditional_logits):
        """[B,M] conditional logits -> [B,M] cumulative log sigmoid (no pruning)."""
        lp = F.logsigmoid(conditional_logits.float())
        out = torch.empty_like(lp)
        # topological order is depth-ascending
        for d in range(1, 7):
            idx = self.depth_indices[d]
            if d == 1:
                out[:, idx] = lp[:, idx]
            else:
                parents = [self.parent_idx[j] for j in idx]
                out[:, idx] = out[:, parents] + lp[:, idx]
        return out


class HospitalExamDataset(Dataset):
    def __init__(self, path, tree, hospital=None, hospital_column='hospital'):
        df = pd.read_csv(path, encoding='utf-8-sig', dtype=str, low_memory=False)
        for col in ('case_id', '검사명_clean_edit', '판독결과', 'AIS'):
            if col not in df.columns:
                raise ValueError(f'Missing CSV column {col}: {path}')
        if hospital is not None:
            if hospital_column not in df:
                raise ValueError(f'Missing hospital column {hospital_column}')
            df = df[df[hospital_column].fillna('').str.strip() == hospital].copy()
        if df.empty:
            raise ValueError(f'No cases in {path}')
        if df[['case_id', '검사명_clean_edit']].isna().any().any():
            raise ValueError('Missing case_id or examination name')
        if 'instance_rank' in df.columns:
            df['instance_rank'] = pd.to_numeric(df['instance_rank'], errors='raise')
            df = df.sort_values(['case_id', 'instance_rank'], kind='stable')
        self.items = []
        known = set(tree.codes)
        for cid, group in df.groupby('case_id', sort=False):
            exams = group['판독결과'].fillna('').astype(str).tolist()
            if len(exams) < 1 or any(not s.strip() for s in exams):
                raise ValueError(f'Case {cid}: expected >=1 nonempty examination, got {len(exams)}')
            labels = set()
            for raw in group['AIS']:
                labels.update(parse_codes(raw))
            if not labels:
                raise ValueError(f'No AIS label in case {cid}')
            if labels - known:
                raise ValueError(f'Unknown code in case {cid}: {sorted(labels-known)[:5]}')
            y, eligibility = tree.target_and_mask(labels)
            self.items.append((str(cid), exams, y, eligibility, sorted(labels)))

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        return self.items[idx]


class ExamCollator:
    def __init__(self, tokenizer, max_tokens=MAX_TOKENS):
        self.tokenizer = tokenizer
        self.max_tokens = max_tokens

    def __call__(self, items):
        ids, bags, y, eligible, codes = zip(*items)
        counts = [len(b) for b in bags]
        flat = [s for bag in bags for s in bag]
        tokens = self.tokenizer(flat, padding=True, truncation=True,
                                max_length=self.max_tokens, return_tensors='pt')
        mask = torch.arange(max(counts))[None, :] < torch.tensor(counts)[:, None]
        return {'case_ids': list(ids), 'codes': list(codes), 'tokens': dict(tokens),
                'exam_mask': mask, 'labels': torch.stack(y), 'eligible': torch.stack(eligible)}


@torch.inference_mode()
def frozen_code_embeddings(model_name, tokenizer, descriptions, device, batch_size=16):
    encoder = AutoModel.from_pretrained(model_name).to(device).eval()
    limit = min(512, int(encoder.config.max_position_embeddings))
    vectors = []
    for start in range(0, len(descriptions), batch_size):
        toks = tokenizer(descriptions[start:start+batch_size], padding=True,
                         truncation=True, max_length=limit, return_tensors='pt').to(device)
        h = encoder(**toks).last_hidden_state
        m = toks['attention_mask'].unsqueeze(-1)
        vectors.append(((h*m).sum(1)/m.sum(1).clamp_min(1)).float().cpu())
    del encoder
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return torch.cat(vectors, 0)


def make_prefix_embeddings(code_vectors, tree):
    """Same full-code dictionary for all six depths; no stage-specific codebook."""
    return torch.stack([code_vectors[idx].mean(0) for idx in tree.descendant_code_indices])


class HierarchicalPrefixMainMIL(nn.Module):
    def __init__(self, model_name, prefix_embeddings, code_chunk=16, n_heads=8):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(model_name)
        d = self.encoder.config.hidden_size
        if prefix_embeddings.ndim != 2 or prefix_embeddings.size(-1) != d:
            raise ValueError(f'Prefix embedding shape must be [M,{d}]')
        if d % n_heads:
            raise ValueError('Hidden size not divisible by head count')
        self.register_buffer('prefix_embeddings', prefix_embeddings.float().clone())
        self.node_id_embeddings = nn.Parameter(torch.empty(prefix_embeddings.shape[0], d))
        nn.init.normal_(self.node_id_embeddings, std=0.02)
        self.q_proj = nn.Linear(d, d, bias=False)
        self.k_proj = nn.Linear(d, d, bias=False)
        self.v_proj = nn.Linear(d, d, bias=False)
        layer = nn.TransformerEncoderLayer(d_model=d, nhead=n_heads,
                                           dim_feedforward=4*d, batch_first=True)
        self.exam_transformer = nn.TransformerEncoder(layer, num_layers=1)
        m = prefix_embeddings.shape[0]
        self.pool_query = nn.Parameter(torch.empty(m, d))
        self.node_weight = nn.Parameter(torch.empty(m, d))
        self.node_bias = nn.Parameter(torch.zeros(m))
        nn.init.normal_(self.pool_query, std=0.02)
        nn.init.normal_(self.node_weight, std=0.02)
        self.scale = d ** -0.5
        self.code_chunk = int(code_chunk)

    def forward(self, tokens, exam_mask, node_indices=None):
        # node_indices is optional: train on eligible nodes only; infer on ALL nodes.
        if exam_mask.ndim != 2 or exam_mask.shape[1] < 1:
            raise ValueError('exam_mask must be [B, N_batch] with N_batch>=1')
        mask = exam_mask.bool()
        if not mask.any(1).all() or int(mask.sum()) != tokens['input_ids'].shape[0]:
            raise ValueError('Invalid exam mask / flattened token count')
        h = self.encoder(**tokens).last_hidden_state
        k = self.k_proj(h)
        v = self.v_proj(h)
        tmask = tokens['attention_mask'].bool()
        nidx = (torch.arange(self.prefix_embeddings.shape[0], device=k.device)
                if node_indices is None else node_indices.to(k.device, dtype=torch.long))
        if nidx.numel() == 0:
            raise ValueError('No nodes requested')
        b, e = mask.shape
        result = []
        for idx in nidx.split(self.code_chunk):
            q = self.q_proj(self.prefix_embeddings[idx] + self.node_id_embeddings[idx])
            scores = torch.einsum('ntd,md->ntm', k, q) * self.scale
            scores = scores.masked_fill(~tmask[:, :, None], torch.finfo(scores.dtype).min)
            a = torch.softmax(scores.float(), dim=1).to(v.dtype)
            f = torch.einsum('ntm,ntd->nmd', a, v)
            z = f.new_zeros((b, e, len(idx), v.shape[-1]))
            z[mask] = f
            seq = z.permute(0, 2, 1, 3).reshape(b*len(idx), e, -1)
            valid = mask[:, None, :].expand(b, len(idx), e).reshape(-1, e)
            seq = self.exam_transformer(seq, src_key_padding_mask=~valid)
            tr = seq.reshape(b, len(idx), e, -1).permute(0, 2, 1, 3)
            pool = torch.einsum('bemd,md->bem', tr, self.pool_query[idx]) * self.scale
            pool = pool.masked_fill(~mask[:, :, None], torch.finfo(pool.dtype).min)
            alpha = torch.softmax(pool.float(), dim=1).to(tr.dtype)
            pooled = (alpha[:, :, :, None] * tr).sum(1)
            logits = (pooled * self.node_weight[idx]).sum(-1) + self.node_bias[idx]
            result.append(logits)
        return torch.cat(result, dim=1)


def conditional_bce(logits, targets, eligible, node_indices, tree):
    """Depth-balanced average across eligible (parent-positive) targets."""
    y = targets[:, node_indices]
    m = eligible[:, node_indices]
    bce = F.binary_cross_entropy_with_logits(logits.float(), y.float(), reduction='none')
    depth_losses = []
    for d in range(1, 7):
        local = torch.tensor([i for i, original in enumerate(node_indices.tolist())
                              if len(tree.nodes[original]) == d], device=logits.device)
        if len(local):
            mask = m[:, local]
            if mask.any():
                depth_losses.append((bce[:, local]*mask).sum()/mask.sum())
    if not depth_losses:
        raise ValueError('No eligible training nodes')
    return torch.stack(depth_losses).mean()
