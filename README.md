# AIS Prediction from Trauma CT Reports

## Overview

This project develops a hierarchical AIS codebook-guided multiple-instance learning model (HAC-MIL) for predicting Abbreviated Injury Scale (AIS) codes from trauma CT radiology reports. The model integrates findings across examination regions and predicts injury codes at the encounter level.

## Study Setting & Dataset

- Development and internal validation: GUGC and CHGH (15,414 encounters)
- External validation: CNUH and CBUH (8,413 encounters)
- Total: 23,827 encounters and 43,818 examination-region instances

## System Requirements

- Python 3.10+
- PyTorch and Hugging Face Transformers

The sample preparation utility requires only Python. Model-specific dependencies and execution instructions are provided in [Study code usage](docs/study_code_usage.md).

## File Structure

| File | Description |
| --- | --- |
| [Sample_Data.csv](Sample_Data.csv) | Synthetic CT reports for 20 encounters |
| [prepare_sample.py](prepare_sample.py) | Sample data validation and encounter grouping |
| [sample_input_schema.json](sample_input_schema.json) | Sample input format |
| [HAC-MIL](HAC-MIL/) | Model, training, inference and threshold evaluation |
| [Comparators](Comparators/) | Qwen3-8B and GPT/Claude API implementations |
| [Evaluation](Evaluation/) | Pooled external evaluation |
| [Study code usage](docs/study_code_usage.md) | Setup and execution instructions |

Earlier stage-wise scripts are documented [here](docs/legacy_stagewise.md).

## Getting Started

```bash
git clone https://github.com/minseolim/AIS-Prediction.git
cd AIS-Prediction
python prepare_sample.py Sample_Data.csv --output sample_inputs.jsonl
python -m unittest discover -s tests -v
```

The sample contains fictional reports only, with no patient information or reference AIS codes. It demonstrates input formatting, not model performance. The exported sample format is separate from the original labeled training CSV format.

## Data & Code Availability

Original patient-level data and the AIS codebook are not publicly distributed in this repository. The sample data and released software are provided for research and reproducibility purposes.

## License

Original released software is licensed under the [MIT License](LICENSE). Third-party materials are excluded.
