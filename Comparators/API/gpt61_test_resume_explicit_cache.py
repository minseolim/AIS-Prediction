#!/usr/bin/env python3
"""Zero-shot AIS six-digit coding with an OpenAI Responses API model.

One call per case with all examination reports together. The optional
--max5-merge flag combines reports beyond the fourth into a fifth instance.
Separate 6-digit and 4-digit ranked lists in the same response.
No gold labels / case IDs / hospital names are sent to the model.
No training, no calibration, and no fabricated probabilities.

The historical SYSTEM string is preserved verbatim. Its wording 'AIS 1999'
should be distinguished from the actual edition of the supplied codebook.
See requirements-gpt.txt for the recorded API environment.
API key is loaded from the project .env file.
"""
import argparse
import ast
import copy
import hashlib
import json
import os
from pathlib import Path
import random
import re
import time

import numpy as np
import pandas as pd
from openai import OpenAI
from dotenv import load_dotenv

TOPKS = (5, 10, 15, 20, 30)
MODEL_BACKBONE = "thomas-sounack/BioClinical-ModernBERT-base"
SCHEMA = {
    "type": "json_schema",
    "name": "ais_six_digit_ranked",
    "strict": True,
    "schema": {
        "type": "object", "additionalProperties": False,
        "properties": {
            "ranked_codes": {"type": "array", "items": {"type": "string"}},
            "ranked_d1234": {"type": "array", "items": {"type": "string"}},
        },
        "required": ["ranked_codes", "ranked_d1234"],
    },
}
SYSTEM = """You are an AIS (Abbreviated Injury Scale) 1999 code assignment assistant.
Analyze traumatic injuries documented in the supplied CT radiology reports from a single patient encounter.
Assign SIX-DIGIT injury codes using ONLY the supplied AIS codebook as the permitted label space.
Treat radiology findings as the evidence. Do not infer injuries only from mechanisms, medical devices,
chronic degenerative findings, prior surgery, incidental abnormalities, or unmentioned clinical information.
Handle negation, historical/resolved findings, and uncertain/suspected trauma conservatively and consistently.
Read all examinations jointly; avoid double-counting the same injury across repeated reports.
Provide exactly 30 UNIQUE six-digit codes in decreasing order of clinical plausibility and match strength,
and INDEPENDENTLY rank exactly 30 UNIQUE four-digit prefix codes using the full codebook as context.
Do not simply truncate the six-digit Top-30 to obtain four-digit Top-30: make two independently ranked lists.
First rank codes that genuinely fit the evidence. If fewer than 30 fit, fill remaining positions with less
likely permitted codes, preserving an honest ranking; this is for top-K retrieval evaluation, NOT a claim
that 30 injuries are present. The four-digit candidates must be prefixes of supplied six-digit codes.
Never output codes outside the supplied codebook. No explanations.
"""


def parse_codes(value):
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return []
    if isinstance(value, (list, tuple, set)):
        return [c for v in value for c in parse_codes(v)]
    txt = str(value).strip()
    if not txt or txt.lower() in ("nan", "none", "null"):
        return []
    if txt.startswith(("[", "(")):
        try:
            obj = json.loads(txt)
        except (ValueError, TypeError):
            obj = ast.literal_eval(txt)
        return parse_codes(obj)
    if not re.fullmatch(r"\d{6,7}(?:\.\d)?", txt):
        raise ValueError(f"Invalid AIS code: {txt!r}")
    return [txt[:6]]


def load_cases(path, permitted_codes, tokenizer, max_tokens, max5_merge=False):
    df = pd.read_csv(path, dtype=str, encoding="utf-8-sig", low_memory=False)
    required = ["case_id", "판독결과", "AIS", "검사명_clean_edit"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"{path}: missing {missing}")
    if df.case_id.isna().any():
        raise ValueError(f"{path}: null case_id")
    if "instance_rank" in df.columns:
        df["instance_rank"] = pd.to_numeric(df["instance_rank"], errors="raise")
        df = df.sort_values(["case_id", "instance_rank"], kind="stable")
    items = []
    for cid, group in df.groupby("case_id", sort=False):
        if len(group) < 1:
            raise ValueError(f"{path}: case {cid} has no exams")
        reports = []
        for exam, report in zip(group["검사명_clean_edit"], group["판독결과"]):
            if pd.isna(report) or not str(report).strip():
                raise ValueError(f"{path}: blank report in case {cid}")
            txt = str(report)
            # Input is optionally truncated with the same ModernBERT tokenizer.
            # When merging, defer truncation until after long-report ranking and tail merge.
            if tokenizer is not None and not max5_merge:
                ids = tokenizer(txt, truncation=True, max_length=max_tokens,
                                add_special_tokens=True)["input_ids"]
                txt = tokenizer.decode(ids, skip_special_tokens=True,
                                       clean_up_tokenization_spaces=False)
            reports.append((str(exam), txt))
        # Optional comparison mode: longest 4 exams, merge remaining reports into fifth.
        # A tokenizer is required for ordering by ModernBERT token length.
        if max5_merge and len(reports) > 5:
            if tokenizer is None:
                raise ValueError("--max5-merge requires --truncate-modernbert")
            reports.sort(
                key=lambda item: len(tokenizer(item[1], add_special_tokens=True,
                                               truncation=False)["input_ids"]),
                reverse=True,
            )
            tail = reports[4:]
            reports = reports[:4] + [(
                " | ".join(name for name, _ in tail),
                "\n\n".join(text for _, text in tail),
            )]
        if tokenizer is not None and max5_merge:
            truncated_reports = []
            for name, txt in reports:
                ids = tokenizer(txt, truncation=True, max_length=max_tokens,
                                add_special_tokens=True)["input_ids"]
                txt = tokenizer.decode(ids, skip_special_tokens=True,
                                       clean_up_tokenization_spaces=False)
                truncated_reports.append((name, txt))
            reports = truncated_reports
        gt = set()
        for val in group["AIS"]:
            gt.update(parse_codes(val))
        unknown = gt - permitted_codes
        if unknown:
            raise ValueError(f"{path}: case {cid}, GT code(s) missing from codebook {sorted(unknown)}")
        items.append((str(cid), reports, sorted(gt)))
    if not items:
        raise ValueError(f"Empty dataset: {path}")
    return items


def build_prompt(reports, codebook_text):
    sections = []
    for i, (exam, text) in enumerate(reports, 1):
        sections.append(f"[EXAM {i} | {exam}]\n{text}")
    return ("ALLOWED SIX-DIGIT AIS CODES (code | description):\n" + codebook_text
            + "\n\nRADIOLOGY REPORTS FOR ONE CASE:\n" + "\n\n".join(sections)
            + "\n\nReturn exactly 30 ranked, distinct six-digit candidate codes.")


def call_predict(client, model, reasoning, reports, codebook_text, valid, valid4, retries):
    # Stable codebook block is the ONLY cache breakpoint. Report varies after it.
    shared = "ALLOWED SIX-DIGIT AIS CODES (code | description):\n" + codebook_text
    case_only = build_prompt(reports, codebook_text).split("\n\nRADIOLOGY REPORTS FOR ONE CASE:", 1)[1]
    structured_input = [{
        "role": "user", "content": [
            {"type": "input_text", "text": shared,
             "prompt_cache_breakpoint": {"mode": "explicit"}},
            {"type": "input_text", "text": "\n\nRADIOLOGY REPORTS FOR ONE CASE:" + case_only}
        ]
    }]
    # Constrain D1234 *at generation time*, not only after generation.
    # Using the codebook-derived enum prevents nonexistent or malformed prefixes.
    response_schema = copy.deepcopy(SCHEMA)
    response_schema["schema"]["properties"]["ranked_d1234"]["items"] = {
        "type": "string", "enum": sorted(valid4)
    }
    response_schema["schema"]["properties"]["ranked_codes"]["items"] = {
        "type": "string", "enum": sorted(valid)
    }
    last_error = None
    for attempt in range(retries + 1):
        try:
            kw = dict(model=model, instructions=SYSTEM, input=structured_input,
                      text={"format": response_schema}, store=False,
                      prompt_cache_options={"mode": "explicit", "ttl": "30m"},
                      prompt_cache_key="ais-1999-codebook-" + hashlib.sha256(codebook_text.encode()).hexdigest()[:16])
            if reasoning != "default":
                kw["reasoning"] = {"effort": reasoning}
            response = client.responses.create(**kw)
            if response.status != "completed":
                raise RuntimeError(f"Non-completed response: {response.status}")
            data = json.loads(response.output_text)
            codes = data.get("ranked_codes", [])
            if not isinstance(codes, list) or len(codes) != 30:
                raise ValueError(f"Expected exactly 30 codes, got {len(codes)}")
            if any(not isinstance(x, str) or not re.fullmatch(r"\d{6}", x) for x in codes):
                raise ValueError("Predictions contain non-six-digit codes")
            if len(set(codes)) != 30:
                raise ValueError("Repeated predicted codes")
            invalid = set(codes) - valid
            if invalid:
                raise ValueError(f"Out-of-codebook predictions: {sorted(invalid)[:10]}")
            four = data.get("ranked_d1234", [])
            if not isinstance(four, list) or len(four) != 30 or len(set(four)) != 30:
                raise ValueError("Expected 30 unique D1234 codes")
            if any(not isinstance(x, str) or not re.fullmatch(r"\d{4}", x) for x in four):
                raise ValueError("Non-four-digit D1234 output")
            if set(four) - valid4:
                raise ValueError(f"Invalid D1234 prefixes: {sorted(set(four) - valid4)}")
            usage = getattr(response, "usage", None)
            details = getattr(usage, "input_tokens_details", None)
            it = int(getattr(usage, "input_tokens", 0) or 0)
            ot = int(getattr(usage, "output_tokens", 0) or 0)
            cached = int(getattr(details, "cached_tokens", 0) or 0)
            written = int(getattr(details, "cache_write_tokens", 0) or 0)
            normal = max(0, it-cached-written)
            cost = (normal*2.0 + cached*0.10 + written*2.50 + ot*10.0)/1_000_000
            print(f"[USAGE] input={it} cached={cached} written={written} output={ot} estimated_usd={cost:.4f}", flush=True)
            return codes, four, {
                "input_tokens": it, "output_tokens": ot,
                "cached_tokens": cached, "cache_write_tokens": written,
                "estimated_usd": cost, "response_id": response.id,
            }
        except Exception as exc:
            last_error = exc
            if attempt < retries:
                delay = min(60, 2 ** attempt * 2) + random.random()
                print(f"[RETRY] attempt={attempt + 1} reason={str(exc)[:180]} waiting={delay:.1f}s", flush=True)
                time.sleep(delay)
    raise RuntimeError(f"API did not produce valid 30-code response: {last_error}")


def read_jsonl(path):
    records = {}
    if not path.exists():
        return records
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                record = json.loads(line)
                records[record["case_id"]] = record
    return records


def summarize(rows, split, dataset, variant, model):
    valid = [r for r in rows if r.get("status") == "ok"]
    errors = [r for r in rows if r.get("status") != "ok"]
    gt_count = sum(len(r["gt_codes"]) for r in valid)
    gt4_count = sum(len(set(c[:4] for c in r["gt_codes"])) for r in valid)
    result = {"variant": variant, "split": split, "model": model, "csv_path": str(dataset),
              "n_cases": len(rows), "n_scored_cases": len(valid), "n_failed_cases": len(errors),
              "total_gt_scored": gt_count, "d1234_total_gt_scored": gt4_count,
              "input_tokens_scored": sum(r.get("input_tokens") or 0 for r in valid),
              "output_tokens_scored": sum(r.get("output_tokens") or 0 for r in valid)}
    for k in TOPKS:
        hits = sum(len(set(r["ranked_codes"][:k]) & set(r["gt_codes"])) for r in valid)
        case_hit = sum(bool(set(r["ranked_codes"][:k]) & set(r["gt_codes"])) for r in valid)
        result[f"hits_at_{k}"] = hits
        result[f"micro_recall_at_{k}"] = hits / gt_count if gt_count else None
        result[f"sample_hit_at_{k}"] = case_hit / len(valid) if valid else None
        hits4 = sum(len(set(r["ranked_d1234"][:k]) & {c[:4] for c in r["gt_codes"]}) for r in valid)
        case_hit4 = sum(bool(set(r["ranked_d1234"][:k]) & {c[:4] for c in r["gt_codes"]}) for r in valid)
        result[f"d1234_hits_at_{k}"] = hits4
        result[f"d1234_micro_recall_at_{k}"] = hits4 / gt4_count if gt4_count else None
        result[f"d1234_sample_hit_at_{k}"] = case_hit4 / len(valid) if valid else None
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", choices=["hospital_split_v2"], default="hospital_split_v2")
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--codebook-csv", required=True)
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--model", default="gpt-6.1-sol", help="Use an API model ID available to your account")
    ap.add_argument("--reasoning", default="default", choices=["default", "low", "medium", "high", "xhigh", "max"])
    ap.add_argument("--max-cases", type=int, default=0, help="For pilot only; 0 means all")
    ap.add_argument("--max-tokens", type=int, default=4096)
    ap.add_argument("--truncate-modernbert", action="store_true", help="Truncate each exam at 4096 ModernBERT tokens")
    ap.add_argument("--max5-merge", action="store_true", help="Merge exams beyond 4 into fifth, matching max5 structure (requires tokenizer)")
    ap.add_argument("--retries", type=int, default=3)
    ap.add_argument("--timeout", type=float, default=180.0)
    ap.add_argument("--dry-run", action="store_true", help="Read/validate data and prompts without API calls")
    ap.add_argument("--only-split", choices=["internal_val", "internal_test", "external_val"], default="internal_test")
    ap.add_argument("--max-new-cases", type=int, default=2, help="Hard limit on NEW API attempts for this run")
    ap.add_argument("--max-spend-usd", type=float, default=1.0, help="Conservative local budget stop; not platform hard billing cap")
    ap.add_argument("--retry-failed", action="store_true", help="Retry previously failed case IDs (additional costs)")
    args = ap.parse_args()
    if args.retries != 0:
        raise ValueError("For cost safety, run with --retries 0. Retries may incur untracked expenses.")
    if args.max_new_cases < 1 or args.max_spend_usd <= 0:
        raise ValueError("Positive --max-new-cases and --max-spend-usd required")
    new_attempts = 0
    spent_upper = 0.0

    # Load API key from a separate .env, never hardcode the credential.
    env_path = Path(args.data_dir) / ".env"
    if not args.dry_run and not env_path.is_file():
        raise FileNotFoundError(f"API credential file is missing: {env_path}")
    load_dotenv(dotenv_path=env_path, override=False)

    if not Path(args.codebook_csv).is_file():
        raise FileNotFoundError(f"Codebook missing: {args.codebook_csv}")
    cb = pd.read_csv(args.codebook_csv, encoding="utf-8-sig", dtype=str).fillna("")
    if not {"code", "description"}.issubset(cb.columns):
        raise ValueError(f"Codebook must have columns code,description; got {cb.columns.tolist()}")
    cb["code"] = cb["code"].str.strip()
    if (cb["code"].str.fullmatch(r"\d{6}") != True).any() or cb["code"].duplicated().any():
        raise ValueError("Codebook must have unique six-digit codes")
    if (cb["description"].str.strip() == "").any():
        raise ValueError("Codebook contains blank descriptions")
    permitted = set(cb["code"])
    permitted4 = {c[:4] for c in permitted}
    if len(permitted4) < 30:
        raise ValueError("Codebook has fewer than 30 distinct four-digit prefixes")
    cb_text = "\n".join(f"{code} | {desc}" for code, desc in zip(cb["code"], cb["description"]))
    cb_hash = hashlib.sha256(cb_text.encode("utf-8")).hexdigest()
    tokenizer = None
    if args.truncate_modernbert:
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(MODEL_BACKBONE, use_fast=True)
    client = None
    if not args.dry_run:
        if not os.getenv("OPENAI_API_KEY"):
            raise EnvironmentError("Set OPENAI_API_KEY in environment; do not embed it in scripts")
        client = OpenAI(timeout=args.timeout, max_retries=0)

    # Training GT is only for Seen/Unseen evaluation; NEVER sent to the API.
    train_csv = Path(args.data_dir) / "filteredv3_train_exam_merged_hospital_split_v2.csv"
    training_gt = load_cases(train_csv, permitted, None, args.max_tokens)
    train_seen = {code for _, _, gt in training_gt for code in gt}
    print(f"[TRAIN REFERENCE] cases={len(training_gt)} seen_codes={len(train_seen)}", flush=True)

    variants = ["hospital_split_v2"]
    for variant in variants:
        suffix = "_hospital_split_v2" if variant == "hospital_split_v2" else ""
        variant_out = Path(args.output_dir) / variant
        variant_out.mkdir(parents=True, exist_ok=True)
        summaries = []
        for split, prefix in [("internal_val", "val"), ("internal_test", "test"), ("external_val", "ext_val")]:
            if split != args.only_split:
                continue
            csv = Path(args.data_dir) / f"filteredv3_{prefix}_exam_merged{suffix}.csv"
            cases = load_cases(csv, permitted, tokenizer, args.max_tokens, args.max5_merge)
            if args.max_cases > 0:
                cases = cases[:args.max_cases]
            out = variant_out / split
            out.mkdir(parents=True, exist_ok=True)
            record_path = out / "predictions.jsonl"
            meta_path = out / "run_config.json"
            config = {"model": args.model, "variant": variant, "split": split,
                      "source_csv": str(csv), "codebook_sha256": cb_hash,
                      "truncate_modernbert": args.truncate_modernbert,
                      "max_tokens": args.max_tokens,
                      "max5_merge": args.max5_merge,
                      "reasoning": args.reasoning, "output_schema": "six_and_four_independent_top30_v1"}
            if args.dry_run:
                print(f"[DRY RUN] {variant}/{split} cases={len(cases)} first_report_count={len(cases[0][1])} prompt_chars={len(build_prompt(cases[0][1], cb_text))}", flush=True)
                continue
            if meta_path.exists():
                previous = json.loads(meta_path.read_text(encoding="utf-8"))
                if previous != config:
                    raise ValueError(f"Output directory reused with different configuration: {meta_path}")
            else:
                meta_path.write_text(json.dumps(config, indent=2, ensure_ascii=False), encoding="utf-8")
            saved = read_jsonl(record_path)
            print(f"[START] variant={variant} split={split} cases={len(cases)} cached={len(saved)}", flush=True)
            for i, (cid, reports, gt) in enumerate(cases, 1):
                if cid in saved and saved[cid].get("status") == "ok":
                    if saved[cid]["gt_codes"] != gt:
                        raise ValueError(f"Saved GT changed for case {cid}")
                    continue
                if cid in saved and saved[cid].get("status") == "error" and not args.retry_failed:
                    continue
                if new_attempts >= args.max_new_cases:
                    print(f"[STOP] reached max new requests {new_attempts}", flush=True)
                    return
                # Conservative reservation for one 60k-token cache write + 3k output tokens.
                # This is NOT a hard billing limit and may underestimate unusually long inputs.
                reserve = 0.20
                if spent_upper + reserve > args.max_spend_usd:
                    print(f"[STOP] estimated budget exhausted (${spent_upper:.3f} + ${reserve:.3f} > ${args.max_spend_usd:.2f})", flush=True)
                    return
                new_attempts += 1
                spent_upper += reserve
                try:
                    ranking, ranking4, usage = call_predict(client, args.model, args.reasoning,
                                                  reports, cb_text, permitted, permitted4, args.retries)
                    print(f"[RUN BUDGET] requests={new_attempts} reserved_upper_usd={spent_upper:.3f}", flush=True)
                    item = {"case_id": cid, "gt_codes": gt, "ranked_codes": ranking, "ranked_d1234": ranking4,
                            "n_exams": len(reports), "status": "ok", **usage}
                    # Append every completed case immediately; resumable after crash.
                    with record_path.open("a", encoding="utf-8") as f:
                        f.write(json.dumps(item, ensure_ascii=False) + "\n")
                    saved[cid] = item
                except Exception as exc:
                    print(f"[ERROR] variant={variant} split={split} case={cid} {str(exc)[:250]}", flush=True)
                    item = {"case_id": cid, "gt_codes": gt, "ranked_codes": [], "ranked_d1234": [],
                            "n_exams": len(reports), "status": "error", "error": str(exc)}
                    with record_path.open("a", encoding="utf-8") as f:
                        f.write(json.dumps(item, ensure_ascii=False) + "\n")
                    saved[cid] = item
                if i % 25 == 0 or i == len(cases):
                    done = sum(r.get("status") == "ok" for r in saved.values())
                    print(f"[PROGRESS] {variant}/{split} {i}/{len(cases)} completed={done}", flush=True)
            results = [saved[cid] for cid, _, _ in cases]
            summary = summarize(results, split, csv, variant, args.model)
            valid_rows = [r for r in results if r.get("status") == "ok"]
            unseen_codes = {c for _, _, gt in cases for c in gt if c not in train_seen}
            summary["unseen_unique_codes"] = len(unseen_codes)
            summary["unseen_gt_pairs_scored"] = sum(
                len(set(r["gt_codes"]) - train_seen) for r in valid_rows
            )
            summary["seen_gt_pairs_scored"] = sum(
                len(set(r["gt_codes"]) & train_seen) for r in valid_rows
            )
            for k in TOPKS:
                unseen_tp = sum(len(set(r["ranked_codes"][:k]) &
                                   (set(r["gt_codes"]) - train_seen)) for r in valid_rows)
                seen_tp = sum(len(set(r["ranked_codes"][:k]) &
                                 (set(r["gt_codes"]) & train_seen)) for r in valid_rows)
                summary[f"unseen_recall_at_{k}"] = (
                    unseen_tp / summary["unseen_gt_pairs_scored"]
                    if summary["unseen_gt_pairs_scored"] else None
                )
                summary[f"seen_recall_at_{k}"] = (
                    seen_tp / summary["seen_gt_pairs_scored"]
                    if summary["seen_gt_pairs_scored"] else None
                )
            summaries.append(summary)
            if summary["n_failed_cases"]:
                print(f"[WARNING] {variant}/{split} contains {summary['n_failed_cases']} API errors; do not treat metrics as full-dataset results", flush=True)
            detail = []
            for row in results:
                record = {"case_id": row["case_id"], "status": row["status"],
                          "n_gt": len(row["gt_codes"]), "gt_codes": json.dumps(row["gt_codes"], ensure_ascii=False),
                          "gt_d1234": json.dumps(sorted({c[:4] for c in row["gt_codes"]}), ensure_ascii=False),
                          "top30_codes": json.dumps(row["ranked_codes"], ensure_ascii=False),
                          "top30_d1234": json.dumps(row.get("ranked_d1234", []), ensure_ascii=False)}
                for k in TOPKS:
                    selected = row["ranked_codes"][:k]
                    record[f"top{k}_codes"] = json.dumps(selected, ensure_ascii=False)
                    record[f"top{k}_hit_count"] = len(set(selected) & set(row["gt_codes"]))
                    selected4 = row.get("ranked_d1234", [])[:k]
                    record[f"top{k}_d1234"] = json.dumps(selected4, ensure_ascii=False)
                    record[f"top{k}_d1234_hit_count"] = len(set(selected4) & {c[:4] for c in row["gt_codes"]})
                detail.append(record)
            pd.DataFrame(detail).to_csv(out / "case_predictions.csv", index=False, encoding="utf-8-sig")
            (out / "metrics.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
            print("[METRICS]", json.dumps(summary, ensure_ascii=False), flush=True)
        if summaries:
            pd.DataFrame(summaries).to_csv(variant_out / "metrics_summary.csv", index=False, encoding="utf-8-sig")
            print(f"[SAVED] {variant_out / 'metrics_summary.csv'}", flush=True)
    print("[FINISHED]", flush=True)


if __name__ == "__main__":
    main()
