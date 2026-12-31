#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Single-call, hierarchy-guided GPT-6.1 AIS6 prediction.

Two outputs per encounter:
  (1) ranked_codes: 30 distinct AIS6 candidates for Top-K retrieval
  (2) assigned_codes: variable-length AIS6 codes judged present, for P/R/F1
Six ordered prefix stages are requested in ONE structured JSON response.
IMPORTANT: This is prompt-guided hierarchy with post-hoc consistency validation,
NOT token-by-token conditional masking or 6 separate API calls.

Requires companion file gpt61_test_resume_explicit_cache.py in the same folder.
The historical SYSTEM string is preserved verbatim; verify the AIS edition
against the locally supplied codebook, not the phrase 'AIS 1999' alone.
No API call is made in --dry-run / --offline-eval mode.
"""
import argparse
import copy
import hashlib
import json
import os
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv
from openai import OpenAI
import gpt61_test_resume_explicit_cache as base

STAGES = [(1, 'd1'), (2, 'd12'), (3, 'd123'), (4, 'd1234'), (5, 'd12345')]
SCHEMA_NAME = 'hier_d1_d6_rank30_independent4_variable_assign_v2'
POSTPROCESS_VERSION = 'ancestor_closure_v1'

SYSTEM = """You are an AIS (Abbreviated Injury Scale) 1999 coding assistant.
Use ONLY traumatic injuries supported by the CT radiology reports and supplied AIS 1999 codebook.
Do not invent clinical data or injuries from mechanisms, prior surgeries, chronic degeneration,
or incidental findings. Handle negation and historical injuries carefully. Treat uncertain
or suspected traumatic findings conservatively and consistently. Avoid duplicate injuries.

Perform HIERARCHY-GUIDED selection in this precise order:
Step 1: identify relevant 1-digit region prefixes (d1).
Step 2: expand ONLY selected d1 parents into relevant 2-digit prefixes (d12).
Step 3: expand ONLY selected d12 parents into relevant 3-digit prefixes (d123).
Step 4: expand ONLY selected d123 parents into relevant 4-digit prefixes (d1234).
Step 5: expand ONLY selected d1234 parents into relevant 5-digit prefixes (d12345).
Step 6: use ONLY selected d12345 parents to rank exactly 30 distinct AIS6 codes.
Keep enough plausible intermediate branches to support all 30 final candidates;
ranking is a retrieval task, so lower ranks may be weak candidates, NOT diagnosed injuries.
Each intermediate list must include the prefixes of every ranked and assigned 6-digit code.
Independently rank exactly 30 distinct valid four-digit prefixes in ranked_d1234.
These are a separate four-digit ranking for fair Top-K comparison.
All intermediate prefixes and the final codes must exist in the supplied codebook.

Separately decide which six-digit injuries are ACTUALLY present according to the report.
Return these in assigned_codes, WITHOUT ANY FIXED NUMBER; empty [] is permitted.
Do not fill assigned_codes with speculative codes to reach a quota. Assigned codes are NOT limited to the Top-30: they may contain any number of
valid codebook codes, and their ancestors must appear in all prefix lists.
Where assigned codes are also in ranked_codes, prioritize them near the top, then
fill remaining ranks with less likely candidates for Top-K evaluation.
Return only the JSON requested by the schema, no explanations.
"""


def create_schema(code_set):
    props = {}
    required = []
    for depth, key in STAGES:
        allowed = sorted({c[:depth] for c in code_set})
        props[key] = {'type': 'array', 'items': {'type': 'string', 'enum': allowed}}
        required.append(key)
    allowed6 = sorted(code_set)
    props['ranked_codes'] = {'type': 'array', 'items': {'type': 'string', 'enum': allowed6}}
    props['assigned_codes'] = {'type': 'array', 'items': {'type': 'string', 'enum': allowed6}}
    props['ranked_d1234'] = {'type': 'array', 'items': {'type': 'string', 'enum': sorted({c[:4] for c in code_set})}}
    required += ['ranked_codes', 'assigned_codes', 'ranked_d1234']
    return {'type': 'json_schema', 'name': SCHEMA_NAME, 'strict': True,
            'schema': {'type': 'object', 'additionalProperties': False,
                       'properties': props, 'required': required}}


def close_hierarchy(data, code_set):
    """Deterministically add missing ancestors without changing AIS6 predictions.

    No ground-truth labels are used. This does not constitute strict
    dynamically conditioned hierarchical decoding: it is post-hoc closure.
    """
    sources = list(data['ranked_codes']) + list(data['assigned_codes'])
    ranked4 = list(data['ranked_d1234'])
    repaired = copy.deepcopy(data)
    additions = {}
    for depth, key in STAGES:
        original = list(repaired[key])
        valid = {c[:depth] for c in code_set}
        if len(original) != len(set(original)) or not set(original).issubset(valid):
            raise ValueError(f'{key} contains invalid or repeated prefixes')
        required = {c[:depth] for c in sources}
        if depth <= 4:
            required.update(c[:depth] for c in ranked4)
        # Any explicitly selected lower-level node also requires its parents.
        for deeper, deeper_key in STAGES:
            if deeper > depth:
                required.update(c[:depth] for c in repaired[deeper_key])
        missing = sorted(required - set(original))
        repaired[key] = original + missing
        additions[key] = len(missing)
    return repaired, additions


def check_response(data, code_set):
    if not isinstance(data, dict):
        raise ValueError('Response not an object')
    rank = data['ranked_codes']
    assign = data['assigned_codes']
    if not isinstance(rank, list) or len(rank) != 30 or len(set(rank)) != 30:
        raise ValueError('ranked_codes must contain exactly 30 unique codes')
    if not isinstance(assign, list) or len(assign) != len(set(assign)):
        raise ValueError('assigned_codes contains duplicates or is not a list')
    if any(not isinstance(x, str) or x not in code_set for x in rank + assign):
        raise ValueError('AIS6 code outside codebook')
    four = data['ranked_d1234']
    if not isinstance(four, list) or len(four) != 30 or len(set(four)) != 30:
        raise ValueError('ranked_d1234 must contain exactly 30 distinct prefixes')
    if not set(four).issubset({c[:4] for c in code_set}):
        raise ValueError('ranked_d1234 contains invalid prefixes')
    previous = None
    for depth, key in STAGES:
        arr = data[key]
        if not isinstance(arr, list) or not arr or len(arr) != len(set(arr)):
            raise ValueError(f'{key} must be nonempty with unique prefixes')
        valid = {c[:depth] for c in code_set}
        if not set(arr).issubset(valid):
            raise ValueError(f'{key} contains invalid prefixes')
        if previous is not None and any(x[:-1] not in previous for x in arr):
            raise ValueError(f'{key} contains a child without a selected parent')
        if not {c[:depth] for c in rank + assign}.issubset(set(arr)):
            raise ValueError(f'{key} omits ancestors of ranked or assigned codes')
        if depth <= 4 and not {x[:depth] for x in four}.issubset(set(arr)):
            raise ValueError(f'{key} omits ancestors of ranked_d1234')
        previous = set(arr)
    return rank, assign


def use_response(client, model, reasoning, reports, cb_text, code_set, schema):
    # Shared prefix is the ONLY cache breakpoint, preserving earlier cache economics.
    shared = 'ALLOWED SIX-DIGIT AIS CODES (code | description):\n' + cb_text
    sections = '\n\n'.join(f'[EXAM {i} | {exam}]\n{txt}' for i, (exam, txt) in enumerate(reports, 1))
    user_input = [{'role': 'user', 'content': [
        {'type': 'input_text', 'text': shared, 'prompt_cache_breakpoint': {'mode': 'explicit'}},
        {'type': 'input_text', 'text': '\n\nRADIOLOGY REPORTS FOR ONE CASE:\n' + sections}
    ]}]
    kwargs = {'model': model, 'instructions': SYSTEM, 'input': user_input,
              'text': {'format': schema}, 'store': False,
              'prompt_cache_options': {'mode': 'explicit', 'ttl': '30m'},
              # Separate key prevents collisions between two different prompts.
              'prompt_cache_key': 'ais-hier-dual-' + hashlib.sha256(cb_text.encode()).hexdigest()[:16]}
    if reasoning != 'default':
        kwargs['reasoning'] = {'effort': reasoning}
    response = client.responses.create(**kwargs)
    usage = getattr(response, 'usage', None)
    details = getattr(usage, 'input_tokens_details', None)
    it = int(getattr(usage, 'input_tokens', 0) or 0)
    ot = int(getattr(usage, 'output_tokens', 0) or 0)
    cached = int(getattr(details, 'cached_tokens', 0) or 0)
    written = int(getattr(details, 'cache_write_tokens', 0) or 0)
    normal = max(0, it - cached - written)
    # Estimated, not a billing guarantee. Validate rates in the Usage Dashboard.
    estimated = (normal * 2 + cached * .10 + written * 2.5 + ot * 10) / 1_000_000
    log = {'input_tokens': it, 'output_tokens': ot, 'cached_tokens': cached,
           'cache_write_tokens': written, 'estimated_usd': estimated,
           'response_id': getattr(response, 'id', None)}
    print(f'[USAGE] input={it} cached={cached} written={written} output={ot} estimated_usd={estimated:.4f}', flush=True)
    if getattr(response, 'status', None) != 'completed':
        raise ResponseValidationError(f"API status={response.status}", log)
    try:
        data = json.loads(response.output_text)
        # Validate leaf rankings first; only the stage ancestry is repaired.
        data, hierarchy_added = close_hierarchy(data, code_set)
        rank, assigned = check_response(data, code_set)
    except Exception as exc:
        raise ResponseValidationError(str(exc), log) from exc
    log['hierarchy_closure_added'] = hierarchy_added
    if any(hierarchy_added.values()):
        print(f'[HIERARCHY_CLOSURE] added={hierarchy_added}', flush=True)
    return data, log


class ResponseValidationError(Exception):
    def __init__(self, message, usage):
        super().__init__(message)
        self.usage = usage


def compute_summary(rows, split, csv, model, seen_codes):
    # Restrict denominator to successful Case predictions; separately report failures.
    good = [r for r in rows if r['status'] == 'ok']
    result = {'split': split, 'model': model, 'source_csv': str(csv),
              'n_cases': len(rows), 'n_scored_cases': len(good),
              'n_failed_cases': len(rows) - len(good),
              'mean_n_assigned': sum(len(r['assigned_codes']) for r in good) / len(good) if good else None,
              'n_hierarchy_closed_cases': sum(bool(any((r.get('hierarchy_closure_added') or {}).values())) for r in good),
              'total_gt': sum(len(r['gt_codes']) for r in good),
              'total_gt_d1234': sum(len({x[:4] for x in r['gt_codes']}) for r in good)}
    # P/R/F1: evaluate the model-selected variable-length code set, NOT Top-30.
    for depth, label in ((6, 'ais6'), (4, 'd1234')):
        tp = fp = fn = 0
        exact = inclusive = 0
        for r in good:
            gt = {x[:depth] for x in r['gt_codes']}
            pred = {x[:depth] for x in r['assigned_codes']}
            tp += len(gt & pred)
            fp += len(pred - gt)
            fn += len(gt - pred)
            exact += (gt == pred)
            inclusive += gt.issubset(pred)
        denom_p, denom_r = tp + fp, tp + fn
        p = tp / denom_p if denom_p else 0.0
        rec = tp / denom_r if denom_r else 0.0
        result.update({f'{label}_tp': tp, f'{label}_fp': fp, f'{label}_fn': fn,
                       f'{label}_micro_precision': p, f'{label}_micro_recall': rec,
                       f'{label}_micro_f1': (2 * tp / (2 * tp + fp + fn)) if (2 * tp + fp + fn) else 0.0,
                       f'{label}_exact_match': exact / len(good) if good else None,
                       f'{label}_inclusive_accuracy': inclusive / len(good) if good else None})
    for k in base.TOPKS:
        for depth, label in ((6, 'ais6'), (4, 'd1234')):
            hits = casehits = gt_total = 0
            for r in good:
                gt = {x[:depth] for x in r['gt_codes']}
                # D1234 has an independent 30-prefix ranking.
                ranked = r['ranked_codes'] if depth == 6 else r['ranked_d1234']
                hits += len(gt & set(ranked[:k]))
                casehits += bool(gt & set(ranked[:k]))
                gt_total += len(gt)
            result[f'{label}_recall_at_{k}'] = hits / gt_total if gt_total else None
            result[f'{label}_sample_hit_at_{k}'] = casehits / len(good) if good else None
        seen_tp = unseen_tp = seen_total = unseen_total = 0
        for r in good:
            gt = set(r['gt_codes'])
            ranked = set(r['ranked_codes'][:k])
            seen, unseen = gt & seen_codes, gt - seen_codes
            seen_tp += len(ranked & seen)
            unseen_tp += len(ranked & unseen)
            seen_total += len(seen)
            unseen_total += len(unseen)
        result[f'seen_recall_at_{k}'] = seen_tp / seen_total if seen_total else None
        result[f'unseen_recall_at_{k}'] = unseen_tp / unseen_total if unseen_total else None
    return result


def run():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data-dir', required=True)
    ap.add_argument('--codebook-csv', required=True)
    ap.add_argument('--output-dir', required=True)
    ap.add_argument('--only-split', choices=['internal_val', 'internal_test', 'external_val'], default='internal_val')
    ap.add_argument('--model', default='gpt-6.1-sol')
    ap.add_argument('--reasoning', default='low')
    ap.add_argument('--max5-merge', action='store_true')
    ap.add_argument('--truncate-modernbert', action='store_true')
    ap.add_argument('--max-tokens', type=int, default=4096)
    ap.add_argument('--max-cases', type=int, default=0, help='Limit the initial cohort only, for testing')
    ap.add_argument('--max-new-cases', type=int, default=2, help='New API requests allowed, default 2 for safety')
    ap.add_argument('--max-spend-usd', type=float, default=1.0, help='Conservative reservation budget, NOT a billing cap')
    ap.add_argument('--reserve-per-request-usd', type=float, default=.30)
    ap.add_argument('--retry-failed', action='store_true')
    ap.add_argument('--dry-run', action='store_true')
    ap.add_argument('--offline-eval', action='store_true')
    ap.add_argument('--timeout', type=float, default=180.0)
    args = ap.parse_args()
    if args.max_new_cases < 0 or args.max_spend_usd < 0 or args.reserve_per_request_usd <= 0:
        ap.error('Invalid request/budget limits')
    if args.max5_merge and not args.truncate_modernbert:
        ap.error('--max5-merge requires --truncate-modernbert')
    cb = pd.read_csv(args.codebook_csv, dtype=str, encoding='utf-8-sig').fillna('')
    if not {'code', 'description'}.issubset(cb.columns):
        raise ValueError('codebook requires code,description')
    cb['code'] = cb['code'].str.strip()
    if (cb['code'].str.fullmatch(r'\d{6}') != True).any() or cb['code'].duplicated().any():
        raise ValueError('Invalid/duplicate codes in codebook')
    if (cb['description'].str.strip() == '').any():
        raise ValueError('Empty AIS descriptions')
    code_set = set(cb['code'])
    cb_text = '\n'.join(f'{code} | {desc}' for code, desc in zip(cb['code'], cb['description']))
    cb_hash = hashlib.sha256(cb_text.encode()).hexdigest()
    schema = create_schema(code_set)
    tokenizer = None
    if args.truncate_modernbert:
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(base.MODEL_BACKBONE, use_fast=True)
    train = base.load_cases(Path(args.data_dir) / 'filteredv3_train_exam_merged_hospital_split_v2.csv', code_set, None, args.max_tokens)
    seen = {x for _, _, gt in train for x in gt}
    prefix = {'internal_val': 'val', 'internal_test': 'test', 'external_val': 'ext_val'}[args.only_split]
    csv = Path(args.data_dir) / f'filteredv3_{prefix}_exam_merged_hospital_split_v2.csv'
    cases = base.load_cases(csv, code_set, tokenizer, args.max_tokens, args.max5_merge)
    if args.max_cases:
        cases = cases[:args.max_cases]
    out = Path(args.output_dir) / 'hospital_split_v2' / args.only_split
    out.mkdir(parents=True, exist_ok=True)
    meta_path = out / 'run_config.json'
    config = {'model': args.model, 'reasoning': args.reasoning, 'csv': str(csv),
              'codebook_sha256': cb_hash, 'max5_merge': args.max5_merge,
              'truncate_modernbert': args.truncate_modernbert,
              'max_tokens': args.max_tokens, 'schema_version': SCHEMA_NAME,
              'system_sha256': hashlib.sha256(SYSTEM.encode()).hexdigest(),
              'hierarchy': 'single_call_prompt_ordered_and_posthoc_validated',
              'd1234_topk': 'independent_30_prefixes',
              'postprocessing': POSTPROCESS_VERSION}
    if args.dry_run:
        print('[DRY RUN] split=', args.only_split, 'cases=', len(cases),
              'codebook_entries=', len(code_set), 'output=', out,
              'example_n_exams=', len(cases[0][1]) if cases else 0, flush=True)
        return
    if meta_path.exists():
        if json.loads(meta_path.read_text(encoding='utf8')) != config:
            raise ValueError('Run configuration mismatch; use a new --output-dir')
    else:
        meta_path.write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding='utf8')
    path = out / 'predictions.jsonl'
    saved = base.read_jsonl(path)
    client = None
    if not args.offline_eval:
        load_dotenv(Path(args.data_dir) / '.env', override=False)
        if not os.getenv('OPENAI_API_KEY'):
            raise EnvironmentError('OPENAI_API_KEY is missing')
        client = OpenAI(timeout=args.timeout, max_retries=0)
    print(f'[START] split={args.only_split} total={len(cases)} stored={len(saved)} offline={args.offline_eval}', flush=True)
    new = 0
    reserved = 0.0
    for i, (cid, reports, gt) in enumerate(cases, 1):
        if cid in saved and saved[cid]['status'] == 'ok':
            if saved[cid]['gt_codes'] != gt:
                raise ValueError(f'Changed GT for {cid}')
            continue
        if args.offline_eval:
            continue
        if cid in saved and saved[cid]['status'] == 'error' and not args.retry_failed:
            continue
        if new >= args.max_new_cases or reserved + args.reserve_per_request_usd > args.max_spend_usd + 1e-12:
            print(f'[STOP] new_requests={new} reserved={reserved:.3f} max_new_cases={args.max_new_cases}', flush=True)
            break
        new += 1
        reserved += args.reserve_per_request_usd
        try:
            data, usage = use_response(client, args.model, args.reasoning, reports, cb_text, code_set, schema)
            item = {'case_id': cid, 'gt_codes': gt, 'status': 'ok', 'n_exams': len(reports),
                    'ranked_codes': data['ranked_codes'], 'ranked_d1234': data['ranked_d1234'], 'assigned_codes': data['assigned_codes'],
                    **{key: data[key] for _, key in STAGES}, **usage}
        except Exception as exc:
            item = {'case_id': cid, 'gt_codes': gt, 'status': 'error', 'n_exams': len(reports),
                    'ranked_codes': [], 'ranked_d1234': [], 'assigned_codes': [], 'error': str(exc),
                    **(exc.usage if isinstance(exc, ResponseValidationError) else {})}
            print(f'[ERROR] case={cid} reason={str(exc)[:240]}', flush=True)
        with path.open('a', encoding='utf-8') as f:
            f.write(json.dumps(item, ensure_ascii=False) + '\n')
        saved[cid] = item
        if new % 10 == 0:
            print(f'[PROGRESS] requests={new} processed_row={i}/{len(cases)}', flush=True)
    # Calculate interim/complete metrics without any further API calls.
    selected = [saved[cid] for cid, _, _ in cases if cid in saved]
    summary = compute_summary(selected, args.only_split, csv, args.model, seen)
    summary['n_expected_cases'] = len(cases)
    summary['n_missing_cases'] = len(cases) - len(selected)
    summary['complete'] = summary['n_missing_cases'] == 0 and summary['n_failed_cases'] == 0
    summary['estimated_spend_observed_usd'] = sum(r.get('estimated_usd') or 0 for r in selected)
    (out / 'metrics.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')
    detailed = []
    for r in selected:
        gt6 = set(r['gt_codes'])
        predicted = set(r.get('assigned_codes', []))
        gt4 = {s[:4] for s in gt6}
        pred4 = {s[:4] for s in predicted}
        row = {'case_id': r['case_id'], 'status': r['status'], 'n_gt': len(gt6),
               'n_assigned': len(predicted), 'gt_codes': json.dumps(sorted(gt6)),
               'assigned_codes': json.dumps(sorted(predicted)),
               'ranked_codes': json.dumps(r.get('ranked_codes', [])),
               'ranked_d1234': json.dumps(r.get('ranked_d1234', [])),
               'ais6_tp': len(predicted & gt6), 'ais6_fp': len(predicted - gt6),
               'ais6_fn': len(gt6 - predicted),
               'd1234_tp': len(pred4 & gt4), 'd1234_fp': len(pred4 - gt4),
               'd1234_fn': len(gt4 - pred4)}
        for depth, key in STAGES:
            row[key] = json.dumps(r.get(key, []))
        detailed.append(row)
    pd.DataFrame(detailed).to_csv(out / 'case_predictions.csv', index=False, encoding='utf-8-sig')
    print('[METRICS]', json.dumps(summary, ensure_ascii=False), flush=True)
    print('[SAVED]', out, flush=True)

if __name__ == '__main__':
    run()
