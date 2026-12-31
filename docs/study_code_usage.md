# Study code usage

The model and evaluation implementations are from saved research source files. The release replaces server-specific path defaults with required command-line arguments; no model architecture, loss, prediction or metric logic was intentionally changed. Original module filenames are retained. GPT and Claude share code and therefore reside in the same API folder.

The public synthetic sample contains no reference labels. It validates data formatting only. The original training and evaluation scripts require locally authorized data and AIS material. They cannot score the public sample and no weights are included.

## Local data

Provide an examination-region-level CSV with the original column names `case_id`, `검사명_clean_edit`, `판독결과` and `AIS`. `hospital` is needed when filtering by hospital. For labeled data, `AIS` contains the locally authorized reference-code list for that row; the loader takes the union of the reference codes per encounter. The codebook CSV must contain `code` and `description` columns. Qwen hierarchy mode additionally requires a local knowledge CSV with `prefix` and `knowledge_text_pdf_augmented` columns. None of these restricted materials is distributed.

The following commands are examples using local paths. They are not executed here. Use only data and third-party assets you are authorized to process. The packages listed in each folder are versions verified in the retained execution environments; earlier environment changes could not be ruled out.

## HAC-MIL

The retained environment used Python 3.10.22 and PyTorch 2.6.0+cu124. Install a compatible PyTorch/CUDA build separately, then the folder's requirements.

```bash
pip install -r HAC-MIL/requirements.txt
python HAC-MIL/hier_main_dynamic_n_train.py \
  --train-csv private/train.csv --val-csv private/val.csv \
  --codebook-csv private/codebook.csv --output-dir outputs/hac_mil \
  --batch-size 8 --eval-batch-size 2 --grad-accum 2 \
  --max-tokens 4096 --node-chunk 16 --patience 3 --seed 42
```

The settings above follow the reported HAC-MIL training configuration; the original script defaults are retained for other arguments.

```bash
python HAC-MIL/hier_main_dynamic_n_threshold_infer.py \
  --checkpoint outputs/hac_mil/best_model.pt \
  --val-csv private/val.csv --test-csv private/cnuh.csv \
  --ext-val-csv private/cbuh.csv --output-dir outputs/hac_mil_eval
```

The threshold script selects thresholds on internal validation data unless fixed thresholds are explicitly supplied. The separate inference script exports ranked predictions.

## Qwen3-8B

The retained environment used Python 3.11.18 and PyTorch 2.6.0+cu124. Use a separate Conda environment from HAC-MIL. Install PyTorch 2.6.0 with a compatible CUDA build before the packages below. The shared direct-mode dataset and collator are included in `main_only_dynamic_n_model.py`; keep this file beside the Qwen scripts even for hierarchical mode. The saved hierarchical training configuration, with paths omitted, is in [training_settings.json](../Comparators/Qwen/training_settings.json).

```bash
pip install -r Comparators/Qwen/requirements.txt
python Comparators/Qwen/qwen_two_models_train.py --mode hier \
  --train-csv private/train.csv --val-csv private/val.csv \
  --codebook-csv private/codebook.csv --knowledge-csv private/knowledge.csv \
  --output-dir outputs/qwen --cache-dir private/cache \
  --batch-size 12 --eval-batch-size 4 --node-chunk 128 \
  --max-tokens 4096 --code-max-tokens 256 --lr 1e-5 \
  --lora-r 16 --lora-alpha 32 --epochs 30 --patience 5 --seed 42
python Comparators/Qwen/qwen_two_models_infer.py \
  --training-dir outputs/qwen --output-dir outputs/qwen_eval \
  --val-csv private/val.csv --test-csv private/cnuh.csv --ext-val-csv private/cbuh.csv
```

## GPT and Claude

Use separate environments for the two API clients. The retained Python versions were 3.11.17 (GPT) and 3.11.18 (Claude). Credentials are read from the local environment, never embedded in the source. API calls may incur costs; respect provider, institutional, and codebook access conditions. Use the documented dry-run mode before any API submissions. The API scripts expect the historical split filenames under `--data-dir`. The scripts retain their original prompts, output validation and cost controls. The reported settings are GPT `--reasoning low` and Claude `--effort medium`; the CLI defaults are not necessarily the study settings. For GPT use `--dry-run`, and for Claude use `--action dry-run`. The direct and hierarchical GPT system strings contain the literal wording `AIS 1999`; the actual AIS edition must be verified against the authorized codebook and recorded prompts. The historical strings are retained rather than retroactively edited. Claude uses a Unix-like file lock (`fcntl`).

```bash
python Comparators/API/gpt61_test_resume_explicit_cache.py --help
python Comparators/API/gpt61_hierarchical_d1_to_d6_dual_output.py --help
python Comparators/API/claude_ais.py --help
```

## Evaluation

`Evaluation/recalculate_pooled_external_val.py` and `Evaluation/recalculate_qwen_hier_pooled_external_val.py` combine saved inference outputs from CNUH and CBUH. Run only with trusted, local result files; outputs may contain sensitive prediction and reference information. Use `--help` for source and output paths.

## Release scope

Included: HAC-MIL and Qwen model/training/inference, GPT/Claude API scripts, and pooled external evaluation utilities. Earlier stage-wise code remains in the repository. The complete preprocessing, encoder/ablation, bootstrap and evidence-review scripts and trained weights are not yet released. Some saved model checkpoints and query caches embed codebook descriptions; do not publish them without checking their contents and release permissions.

Validation of this release covered Python syntax, static local-import checks and the synthetic sample workflow. Run `python -m unittest discover -s tests -v` from the repository root to check sample validation and export without model weights, a GPU or API access. Full GPU training, inference and API calls were not rerun.
