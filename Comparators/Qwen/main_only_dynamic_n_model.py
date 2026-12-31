"""Code-conditioned, main-only exam MIL, dynamic batch-wise exam slots.

Only real examinations enter ModernBERT. Missing slots exist solely in the
[B,N_batch] exam_mask and are ignored in transformer and labelwise pooling.
"""
import ast
import json
import re
import pandas as pd
import torch
from torch import nn
from torch.utils.data import Dataset
from transformers import AutoModel

MODEL_NAME = 'thomas-sounack/BioClinical-ModernBERT-base'
MAX_TOKENS = 4096


def parse_codes(value):
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return []
    if isinstance(value, (list, tuple, set)):
        return [c for v in value for c in parse_codes(v)]
    text = str(value).strip()
    if not text or text.lower() in ('nan', 'none', 'null'):
        return []
    if text.startswith(('[', '(')):
        try:
            obj = json.loads(text)
        except (ValueError, TypeError):
            obj = ast.literal_eval(text)
        return parse_codes(obj)
    if not re.fullmatch(r'\d{6,7}(?:\.\d)?', text):
        raise ValueError(f'Unexpected AIS code format: {text!r}')
    return [text[:6]]


class CaseDataset(Dataset):
    def __init__(self, merged_csv, code_to_index):
        df = pd.read_csv(merged_csv, encoding='utf-8-sig', dtype=str, low_memory=False)
        required = ('case_id', '검사명_clean_edit', '판독결과', 'AIS')
        for col in required:
            if col not in df.columns:
                raise ValueError(f'Missing CSV column {col}: {merged_csv}')
        if df[['case_id', '검사명_clean_edit']].isna().any().any():
            raise ValueError(f'Missing case_id or exam name: {merged_csv}')
        if 'instance_rank' in df.columns:
            df['instance_rank'] = pd.to_numeric(df['instance_rank'], errors='raise')
            df = df.sort_values(['case_id', 'instance_rank'], kind='stable')
        self.items = []
        for cid, group in df.groupby('case_id', sort=False):
            exams = group['판독결과'].fillna('').astype(str).tolist()
            if len(exams) < 1:
                raise ValueError(f'Case {cid} has {len(exams)} exams; expected >=1')
            if any(not s.strip() for s in exams):
                raise ValueError(f'Blank report in case {cid}; blank exams must not be treated as real')
            codes = set()
            for raw in group['AIS']:
                codes.update(parse_codes(raw))
            unknown = codes - code_to_index.keys()
            if unknown:
                raise ValueError(f'Unknown 6-digit AIS in case {cid}: {sorted(unknown)[:8]}')
            label = torch.zeros(len(code_to_index), dtype=torch.float32)
            for code in codes:
                label[code_to_index[code]] = 1.0
            self.items.append((cid, exams, label))

    def __len__(self):
        return len(self.items)

    def __getitem__(self, index):
        return self.items[index]


class ExamCollator:
    def __init__(self, tokenizer, max_tokens=MAX_TOKENS):
        self.tokenizer = tokenizer
        self.max_tokens = max_tokens

    def __call__(self, items):
        ids, bags, ys = zip(*items)
        counts = [len(bag) for bag in bags]
        if any(n < 1 for n in counts):
            raise ValueError(f'Invalid exam counts {counts}')
        # Flatten real reports only. Thus empty slots cost no ModernBERT computation.
        flat = [report for bag in bags for report in bag]
        encoded = self.tokenizer(flat, padding=True, truncation=True,
                                 max_length=self.max_tokens, return_tensors='pt')
        mask = torch.arange(max(counts))[None, :] < torch.tensor(counts)[:, None]
        assert mask.shape == (len(items), max(counts))
        return {'case_ids': list(ids), 'tokens': dict(encoded),
                'exam_mask': mask, 'labels': torch.stack(ys), 'counts': counts}


@torch.no_grad()
def make_frozen_code_queries(model_name, tokenizer, descriptions, device, batch_size=16):
    """Encode short code descriptions once; 512 here is ONLY the code description cap."""
    encoder = AutoModel.from_pretrained(model_name).to(device).eval()
    max_len = min(512, int(encoder.config.max_position_embeddings))
    pooled = []
    for start in range(0, len(descriptions), batch_size):
        toks = tokenizer(descriptions[start:start+batch_size], padding=True,
                         truncation=True, max_length=max_len,
                         return_tensors='pt').to(device)
        hidden = encoder(**toks).last_hidden_state
        m = toks['attention_mask'].unsqueeze(-1)
        pooled.append(((hidden*m).sum(1)/m.sum(1).clamp_min(1)).cpu())
    del encoder
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return torch.cat(pooled)


class CodeConditionedExamMIL(nn.Module):
    def __init__(self, model_name, code_embeddings, n_heads=8, code_chunk=64):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(model_name)
        d = self.encoder.config.hidden_size
        if d % n_heads:
            raise ValueError('hidden size must be divisible by n_heads')
        self.register_buffer('code_embeddings', code_embeddings.float().clone())
        self.q_proj = nn.Linear(d, d, bias=False)
        self.k_proj = nn.Linear(d, d, bias=False)
        self.v_proj = nn.Linear(d, d, bias=False)
        self.exam_layer = nn.TransformerEncoderLayer(
            d_model=d, nhead=n_heads, dim_feedforward=4*d,
            batch_first=True, norm_first=False)
        self.exam_transformer = nn.TransformerEncoder(self.exam_layer, num_layers=1)
        self.exam_pool_query = nn.Parameter(torch.empty(code_embeddings.shape[0], d))
        nn.init.normal_(self.exam_pool_query, std=0.02)
        self.main_weight = nn.Parameter(torch.empty(code_embeddings.shape[0], d))
        nn.init.normal_(self.main_weight, std=0.02)
        self.main_bias = nn.Parameter(torch.zeros(code_embeddings.shape[0]))
        self.code_chunk = code_chunk
        self.scale = d ** -0.5

    def forward(self, tokens, exam_mask, counts=None):
        if exam_mask.ndim != 2 or exam_mask.size(1) < 1:
            raise ValueError('exam_mask must be [B, N_batch] with N_batch>=1')
        exam_mask = exam_mask.bool()
        if not exam_mask.any(dim=1).all():
            raise ValueError('Every case must have >=1 real exam')
        if tokens['input_ids'].size(0) != int(exam_mask.sum()):
            raise ValueError('Real exam count and token batch count disagree')
        hidden = self.encoder(**tokens).last_hidden_state
        key = self.k_proj(hidden)
        value = self.v_proj(hidden)
        token_mask = tokens['attention_mask'].bool()
        b, e = exam_mask.shape
        c_total = self.code_embeddings.shape[0]
        outputs = []
        for start in range(0, c_total, self.code_chunk):
            end = min(start + self.code_chunk, c_total)
            q = self.q_proj(self.code_embeddings[start:end])
            scores = torch.einsum('ntd,cd->ntc', key, q)*self.scale
            scores = scores.masked_fill(~token_mask[:, :, None], torch.finfo(scores.dtype).min)
            attn = torch.softmax(scores.float(), dim=1).to(value.dtype)
            exam_features = torch.einsum('ntc,ntd->ncd', attn, value)
            h = exam_features.new_zeros((b, e, end-start, value.size(-1)))
            h[exam_mask] = exam_features
            seq = h.permute(0, 2, 1, 3).reshape(b*(end-start), e, -1)
            valid = exam_mask[:, None, :].expand(b, end-start, e).reshape(-1, e)
            transformed = self.exam_transformer(seq, src_key_padding_mask=~valid)
            transformed = transformed.reshape(b, end-start, e, -1).permute(0, 2, 1, 3)
            weights = self.exam_pool_query[start:end]
            pool_scores = torch.einsum('becd,cd->bec', transformed, weights)*self.scale
            pool_scores = pool_scores.masked_fill(~exam_mask[:, :, None], torch.finfo(pool_scores.dtype).min)
            alpha = torch.softmax(pool_scores.float(), dim=1).to(transformed.dtype)
            z = (alpha[:, :, :, None]*transformed).sum(dim=1)
            outputs.append((z*self.main_weight[start:end]).sum(-1)+self.main_bias[start:end])
        return torch.cat(outputs, dim=1)
