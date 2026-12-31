# AIS Prediction from Trauma CT Reports

A research project on hierarchical AIS code prediction from trauma CT reports. The final study evaluates a hierarchical AIS codebook-guided multiple-instance learning model (HAC-MIL), with Qwen3-8B and zero-shot GPT and Claude comparators.

## Study data

The final analysis uses 23,827 trauma encounters and 43,818 examination-region instances from four hospitals.

| Cohort | Encounters | Examination-region instances |
| --- | ---: | ---: |
| Training (GUGC and CHGH) | 12,331 | 20,426 |
| Internal validation (GUGC and CHGH) | 3,083 | 5,038 |
| External validation (CNUH) | 7,001 | 13,986 |
| External validation (CBUH) | 1,412 | 4,368 |
| Total | 23,827 | 43,818 |

A case is one encounter. Multiple reports from the same examination region within an encounter are aggregated into one examination-region instance. The final HAC-MIL model encodes examination instances separately and combines evidence across instances for hierarchical, multilabel prediction. D4 and D6 code assignments are evaluated at the encounter level.

## Repository status

The existing stage-wise D1 training/inference and hierarchical inference scripts are earlier research implementations, **not the final HAC-MIL implementation**. Their original documentation is retained in [docs/legacy_stagewise.md](docs/legacy_stagewise.md). Final study training, inference, comparator, and analysis scripts and checkpoints are not yet included in this repository. The published sample and preparation utility document the examination-level data structure; they do not reproduce the study results.

## Sample data

[Sample_Data.csv](Sample_Data.csv) contains 20 wholly fictional encounters and 37 examination-region instances: 10 single-instance encounters, five two-instance encounters, three three-instance encounters, and two four-instance encounters. No row was sampled from a patient dataset. The examples are for testing input handling only, not for training, clinical use, or estimating performance.

| Column | Description |
| --- | --- |
| `case_id` | Synthetic encounter identifier; repeated for its exam instances |
| `exam_region` | Examination-region identifier |
| `report_text` | Fictional CT report text |
| `reference_ais_codes` | Optional JSON array of reference code strings for that instance; blank in the public sample |

Reference labels are intentionally not distributed. A blank label cell means **not provided**, not a confirmed absence of injury. Local, authorized evaluation data may supply a JSON array, with `[]` used only for explicitly empty reference sets. The region is structural grouping information; report text is the model's textual input. Reference labels are never written to the input JSONL.

### Test the sample format

Python 3.10+; no additional packages required for the sample preparation utility.

```bash
python prepare_sample.py Sample_Data.csv
```

To export one JSONL record per encounter, containing its examination instances:

```bash
python prepare_sample.py Sample_Data.csv --output sample_inputs.jsonl
```

To export reference labels for a locally authorized dataset, separately from inputs:

```bash
python prepare_sample.py /path/to/local_data.csv --output inputs.jsonl --references-output references.jsonl
```

The last command requires explicitly populated reference cells for every row. It fails rather than treating missing labels as negative findings. The exported format is a documented interchange format, not a direct invocation of the legacy training scripts or a substitute for the final HAC-MIL loader.

## Data and code availability

Original CT report text, patient identifiers, admission dates, registry reference codes, and patient-level research datasets are not distributed in this repository. Access to these materials is subject to the data providers' applicable approvals and conditions; the exact external access process has not yet been confirmed.

The AIS codebook, descriptions, coding guidance and restricted mapping assets are not included. Users must obtain appropriate authorization for any restricted materials they use. The repository's MIT license covers the original software released here, not third-party AIS materials, patient records, or unreleased model checkpoints.

The sample preparation utility and earlier implementations are available in this repository. Final study code and model checkpoint availability will be documented once the release contents have been verified.

## Intended use

Research and reproducibility support only. Not a clinical coding or treatment tool.
