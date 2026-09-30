# Spatial Bias Benchmark and Mitigation

Paired spatial-bias evaluation, prompt-based mitigation, and LoRA fine-tuning for vision-language models.

## Repository Contents

```text
configs/                 Evaluation configuration template
tests/eval_paired.py   Paired O/CF/T benchmark runner and 11 metrics
mitigation/              P0-P4 mitigation inference and validation scripts
training/                P4 data preparation and LoRA training scripts
```

Benchmark data, images, model checkpoints, adapters, and provider credentials are not included. Obtain data and model weights through their approved distribution channels. Replace path placeholders with local paths. Do not commit credentials or private data.

## Requirements and Installation

Python 3.10 or newer is required. Create an environment and install dependencies:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
pip install torch torchvision --index-url <PYTORCH_CUDA_WHEEL_INDEX>
pip install transformers accelerate peft safetensors
```

Use the PyTorch wheel index that matches the installed CUDA runtime. Training and local inference require an NVIDIA GPU. Memory requirements depend on the base model and image-processing settings.

## Quickstart: Paired Evaluation

Install `requirements.txt` and use an API-backed provider (`openai`, `openrouter`, or `dashscope`) or configure the local Transformers backend in YAML. The evaluator reads a JSON list of paired samples and image files. Each record must provide `id`, `question_type` (`single-choice`), `question`, `options` (A-D), `O_answer`, `CF_answer`, `O_image_path`, and `CF_image_path`. Image paths are relative to the configured image root.

1. Copy `configs/eval.example.yaml` to `configs/eval.yaml`; set the dataset and image paths, provider, model, and endpoint.
2. Set the environment variable named by `api_key_env`:

   ```bash
   export VLM_API_KEY="<YOUR_PROVIDER_API_KEY>"
   ```

3. For a quick check, set `sample_limit: 5` and `runs: 1` in `configs/eval.yaml`. Run it, then set `sample_limit: 0` and the desired run count for the full evaluation:

   ```bash
   python tests/eval_paired.py --config configs/eval.yaml
   # Set sample_limit: 0 and the desired runs value, then run again.
   python tests/eval_paired.py --config configs/eval.yaml
   ```

Outputs include per-pair predictions, protocol compliance, population counts, and metric numerators and denominators. Hosted API calls may incur charges.

## The 11 Evaluation Metrics

The evaluator uses three conditions: O is the original image, CF is the counterfactual image, and T is the text-only input. A flip pair has different O and CF gold answers. Error and missing-prediction handling is recorded in each output's `metric_scopes` metadata.

| Metric | Meaning |
|---|---|
| `Acc_O` | Original-image accuracy over all attempted pairs; failed predictions count as incorrect. |
| `Acc_CF` | Counterfactual-image accuracy over all attempted pairs; failed predictions count as incorrect. |
| `PairAcc` | Fraction of all attempted pairs where both O and CF are correct. |
| `meanAcc` | Correct O and CF predictions divided by twice the number of attempted pairs. |
| `PRR` | Original-prior retention among bias-eligible flip pairs. |
| `LBR` | Language-aligned bias among bias-eligible flip pairs. |
| `BR` | Union of PRR and LBR events among bias-eligible flip pairs. |
| `CER` | Counterfactual error rate among bias-eligible flip pairs. |
| `NBER` | Counterfactual errors outside the BR union among bias-eligible flip pairs. |
| `LPD` | Text-only prediction matches the original gold label among flip pairs with a valid and correct O prediction. |
| `TOR` | CF prediction follows T when T differs from the CF gold label, in the eligible flip-pair population. |

The bias/error metrics use eligible flip pairs with valid O, CF, and T predictions and a correct O prediction. The evaluator checks `BR = PRR union LBR`, `CER = BR + NBER`, and `PRR, LBR <= BR`. Accuracy metrics include failed attempts; zero denominators are reported as null. Each output records exact LPD/TOR populations and counts.

## Mitigation and Training Commands

The five experiment arms are P0 baseline, P1 visual-evidence-only prompting, P2 few-shot paired demonstrations, P3 structured reasoning prompting, and P4 LoRA fine-tuning.

### Prompt Mitigation Inference

Install the model-specific InternVL runtime and edit the path constants in `mitigation/core.py` for the prepared data, baseline results, base model, and output directory. The reserved `upstream/`, `spatiolm_eval/`, and `protocol/` code must also be supplied from the project checkout; update their paths in `mitigation/core.py` and `mitigation/infer.py` to match the local layout. The repository does not include those model-specific assets.

```bash
# Edit the reserved local path settings in mitigation/core.py, mitigation/infer.py,
# and mitigation/validate.py to match your data, model, and helper-code directories.
python mitigation/validate.py
python mitigation/infer.py --mode base --smoke
python mitigation/infer.py --mode base --allow-fewshot
```

The full baseline inference command evaluates P0-P3. `--allow-fewshot` enables P2 jobs, which need more GPU memory. After training P4, run:

```bash
python mitigation/infer.py --mode p4
```

`mitigation/controller.py` can coordinate multiple GPUs when its baseline manifests and smoke-run markers have been prepared. Start it with `python mitigation/controller.py` only after the validation and smoke steps have completed.

### P4 LoRA Training

Copy and edit the training configuration. Update dataset, baseline, image, model, and output paths to match your local project directories. The preparation code also expects the paired annotation file, image audit, baseline prompt configuration, evaluation helper, and source grouping implementation under the configured baseline directory. Then prepare a group-disjoint split and train:

```bash
cp training/config.example.json training/config.json
# Edit training/config.json with local model, data, baseline, output, and image paths.
python training/prepare.py
python mitigation/train.py --smoke
python mitigation/train.py
```

For the standalone Qwen3-VL trainer, the matching `training/common.py` and `training/prepare.py` files use their own frozen-run schema and require a prepared run directory with `inputs/`, `data/`, a data manifest, and CPU preflight record. Configure `training/config.json` from the example and populate those inputs before running:

```bash
python training/training.py --smoke
python training/training.py
```

Do not run both P4 trainers against the same output directory. The InternVL3.5 and Qwen3-VL training paths use model-specific data formatting and runtime dependencies. Training and inference outputs remain local and are excluded from Git.

## Reproducibility

Record the dataset version, model identifier and revision, prompt configuration, decoding settings, code revision, hardware, and API provider/date. Keep all comparisons on identical test IDs. Add the paper citation, code license, and dataset/model license notices before public release.
