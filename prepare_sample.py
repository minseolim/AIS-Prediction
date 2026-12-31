"""Validate exam-level sample CSV and optionally export separate inputs/references."""
import argparse
import csv
import json
from collections import Counter
from pathlib import Path

COLUMNS = ("case_id", "exam_region", "report_text", "reference_ais_codes")


def load_cases(path, require_references=False):
    cases = {}
    truth = {}
    seen = set()
    reference_rows = 0
    with Path(path).open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames != list(COLUMNS):
            raise ValueError(f"Expected exactly these columns: {COLUMNS}")
        for line, row in enumerate(reader, start=2):
            if None in row or any(row[k] is None for k in COLUMNS):
                raise ValueError(f"Malformed CSV row {line}")
            case_id, region, report = (row[k].strip() for k in COLUMNS[:3])
            if not all((case_id, region, report)):
                raise ValueError(f"Missing case ID, region or report on row {line}")
            key = (case_id, region)
            if key in seen:
                raise ValueError(f"Duplicate case/region on row {line}: {key}")
            seen.add(key)
            cases.setdefault(case_id, []).append(
                {"exam_region": region, "report_text": report}
            )
            truth.setdefault(case_id, set())
            raw = row["reference_ais_codes"].strip()
            if not raw:
                if require_references:
                    raise ValueError(f"Reference labels unavailable on row {line}")
                continue
            try:
                codes = json.loads(raw)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid reference JSON on row {line}") from exc
            if not isinstance(codes, list) or any(
                not isinstance(code, str) or not code.strip() for code in codes
            ):
                raise ValueError(f"Expected JSON array of nonempty code strings on row {line}")
            reference_rows += 1
            truth[case_id].update(code.strip() for code in codes)
    if not cases:
        raise ValueError("No examination instances")
    inputs = [{"case_id": key, "examinations": value} for key, value in cases.items()]
    references = (
        [{"case_id": key, "reference_ais_codes": sorted(truth[key])} for key in cases]
        if require_references
        else None
    )
    return inputs, references, reference_rows


def write_jsonl(path, rows):
    with Path(path).open("x", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv_path", type=Path)
    parser.add_argument("--output", type=Path, help="New input JSONL file")
    parser.add_argument("--references-output", type=Path, help="New separate reference JSONL file")
    args = parser.parse_args()
    paths = [p.resolve() for p in (args.csv_path, args.output, args.references_output) if p is not None]
    if len(paths) != len(set(paths)):
        parser.error("Input and output paths must be distinct")
    try:
        inputs, references, reference_rows = load_cases(
            args.csv_path, require_references=args.references_output is not None
        )
        for output in (args.output, args.references_output):
            if output is not None and output.exists():
                raise ValueError(f"Output already exists: {output}")
        counts = Counter(len(row["examinations"]) for row in inputs)
        print(f"Encounters: {len(inputs)}")
        print(f"Examination instances: {sum(k * v for k, v in counts.items())}")
        print(f"Instances per encounter: {dict(sorted(counts.items()))}")
        print(f"Rows with supplied reference labels: {reference_rows}")
        if args.output:
            write_jsonl(args.output, inputs)
        if args.references_output:
            write_jsonl(args.references_output, references)
    except (ValueError, OSError) as exc:
        parser.exit(1, f"Error: {exc}\n")


if __name__ == "__main__":
    main()
