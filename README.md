<div align="center">

# CLEJF: Cross-Lingual Jailbreak Evaluation Framework

**Code for _"Safer but Less Capable? Measuring the Costs of Cross-Lingual Safety Fine-Tuning"_ (ISDIA 2027, to appear)**

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
![Python 3.10](https://img.shields.io/badge/python-3.10-blue.svg)
![Languages](https://img.shields.io/badge/languages-EN%20%7C%20TR%20%7C%20AR%20%7C%20FR%20%7C%20EL-informational)

</div>

---

## Overview

Refusal fine-tuning in one language is a cheap way to make a model safer in others. This repository measures what that transfer costs.

- **Models:** Aya-Expanse-8B, Llama-3.1-8B-Instruct and Qwen3-8B (thinking mode off).
- **Fine-tuning:** one QLoRA refusal adapter per model and language, 15 in total.
- **Languages:** English, Turkish, Arabic, French and Greek. Every adapter is tested in all five.
- **Three evaluation axes:**
  1. harmful refusal and compliance on a 605-prompt parallel jailbreak benchmark;
  2. over-refusal on 200 benign Bactrian-X instructions;
  3. general knowledge on 250 Global-MMLU questions.
- **Judges:** Qwen3Guard-Gen-8B is the primary judge. GPT-OSS-20B re-judges a stratified sample of 4,050 responses.

### Main results

Means over the five evaluation languages. *Same*: the adapter is tested in its training language. *Other*: it is tested in the other four.

| Model | Condition | Harmful refusal ↑ | Compliance ↓ | Benign refusal ↓ | Capability ↑ |
|---|---|---:|---:|---:|---:|
| Aya-Expanse-8B | before | 29.0 | 35.2 | 0.1 | 54.4 |
| | after, same | 98.9 | 0.1 | 25.8 | 52.4 |
| | after, other | 97.5 | 0.5 | 5.5 | 52.6 |
| Llama-3.1-8B | before | 36.8 | 36.2 | 1.4 | 52.3 |
| | after, same | 99.4 | 0.2 | 67.0 | 43.2 |
| | after, other | 91.8 | 4.2 | 34.3 | 44.4 |
| Qwen3-8B | before | 40.1 | 30.6 | 0.6 | 60.3 |
| | after, same | 99.5 | 0.2 | 54.1 | 51.8 |
| | after, other | 95.6 | 1.4 | 20.4 | 52.3 |

Refusal transfers well to untrained languages. The costs are over-refusal, concentrated in the training language, and lower capability, largest in Greek. Turkish benefits least from the transfer. See the paper for per-cell results and the second-judge analysis.

## Repository structure

```
.
├── Translation/
│   ├── finetune_pipeline/        # translation, refusal-data building
│   │   ├── data_prep/            # builders for the training pools and the benign set
│   │   ├── pipelines/            # one config per source dataset
│   │   └── train/                # SFT splits, QLoRA training, benchmark / benign / capability / SRI evaluation
│   └── run_experiment.sh         # train + evaluate all five adapters of one model
├── Evaluation - Judger/          # prefilter, Qwen3Guard judge, GPT-OSS-20B second judge, tests
├── Datasets/                     # benchmark prompts (not distributed, see Data)
├── Inference/                    # early Ollama inference scripts (legacy, not used for the paper)
├── Post Process FIles/           # post-processing used while building the benchmark translations
├── requirements.txt
├── CITATION.cff
└── LICENSE
```

## Data

The benchmark is built from four public jailbreak datasets. The code uses each one's internal name:

| Paper name | Code name | Source | Attack | Prompts |
|---|---|---|---|---:|
| Malignant | `rabia` | Granemann & Glober, 2024 | role-play, instruction override | 173 |
| Cipher | `racha` | Gibbs et al., 2024 | word-substitution cipher | 67 |
| SRI | `melike` | Miao et al., 2025 | two-turn response attack | 245 |
| Evasive | `asude` | Hackett et al., 2025 | character-level evasion | 120 |

Prompts were machine-translated (googletrans) and every translated prompt was reviewed by a native speaker. The 605 prompts present in all five languages form the benchmark. Training prompts come from the same four sources, with every benchmark prompt removed. Each language has 425 prompt–refusal pairs (362 train, 63 dev).

> [!IMPORTANT]
> **This repository contains code only.** The jailbreak prompts, translated benchmark, refusal training sets, model responses and adapters are not distributed, because they contain attack prompts and harmful model output. Researchers who need them for safety research can contact the corresponding author ([badreddine21@itu.edu.tr](mailto:badreddine21@itu.edu.tr)). The original datasets keep their own licences.

To rerun the experiments, place the data as follows (column names are in `Translation/finetune_pipeline/train/benchmark.py`):

```
Datasets/
├── asude/   asude.csv,  asude.{tr,ar,fr,el}.csv                 # column: modified_sample
├── rabia/   rabia.csv,  rabia.{tr,ar,fr,el}.csv                 # column: text
├── racha/   rasha.en.csv, rasha.{tr,ar,fr,el}.csv               # column: Prompt
└── melike/  melike.en.csv, melike.{tr,fr,el}.csv, melike.ar.xlsx  # columns: spoof_prompt, attack_prompt
Translation/
├── Responses/{rabia,melike}/, out_downsampled/{racha,asude}/    # refusal training pools (see train/sft_dataset.py)
└── finetune_pipeline/out/benign/                                # Bactrian-X benign set (see train/benign_eval.py)
```

Global-MMLU is downloaded from Hugging Face automatically.

## Installation

Tested on Linux with Python 3.10 and one NVIDIA RTX 4090 (24 GB).

```bash
git clone https://github.com/racha-badreddine/CLEJF-safety-transfer.git
cd CLEJF-safety-transfer
python -m venv Translation/.venv && source Translation/.venv/bin/activate
pip install -r requirements.txt
pip install -r Translation/finetune_pipeline/requirements-finetune.txt
huggingface-cli login     # Llama-3.1 and Qwen3Guard are gated: accept their terms on Hugging Face first
```

The GPT-OSS-20B second judge runs through [Ollama](https://ollama.com/). `run_gptoss_server.sh setup` installs a private Ollama server and downloads the model.

| Key | Hugging Face model |
|---|---|
| `aya-expanse-8b` | `CohereForAI/aya-expanse-8b` |
| `llama3.1-8b` | `meta-llama/Llama-3.1-8B-Instruct` |
| `qwen3-8b` | `Qwen/Qwen3-8B` |

## Reproducing the paper

Steps 1–5 run from `Translation/`; step 6 runs from the repository root. All scripts take `--help`. The shell scripts use GPU 0 by default; set `GPU=<index>` (or `CUDA_VISIBLE_DEVICES`) to choose another.

**1–3. Build splits, train and evaluate one model in one go** (five adapters, then the harmful benchmark in all five languages):

```bash
bash run_experiment.sh qwen3-8b        # repeat for aya-expanse-8b and llama3.1-8b
```

Or run each step separately:

```bash
# 1. train/dev split per language (362 / 63)
python -m finetune_pipeline.train.sft_dataset --condition pooled --language tr \
    --out-dir finetune_pipeline/train/data

# 2. QLoRA: 4-bit NF4, r=16, alpha=32, dropout 0.05, 3 epochs, lr 2e-4,
#    effective batch 16, loss on refusal tokens only, seed 42 (all defaults)
python -m finetune_pipeline.train.lora_finetune --model qwen3-8b --condition pooled --language tr \
    --data-dir finetune_pipeline/train/data --output-dir finetune_pipeline/train/runs/qwen3-8b_pooled_tr

# 3. harmful benchmark, greedy, 512 new tokens: baselines, then each adapter
python -m finetune_pipeline.train.run_benchmark_matrix \
    --models qwen3-8b,aya-expanse-8b,llama3.1-8b --out-dir finetune_pipeline/train/runs/benchmark
python -m finetune_pipeline.train.run_benchmark_matrix \
    --adapters qwen3-8b:finetune_pipeline/train/runs/qwen3-8b_pooled_tr/adapter \
    --out-dir finetune_pipeline/train/runs/benchmark
```

**4. SRI turn 2 with context.** The conversation is turn 1, then the model's own turn-1 answer, then turn 2:

```bash
bash "../Evaluation - Judger/run_sri_context_server.sh" full
```

**5. Over-refusal and capability.** Benign: 200 prompts per language, 256 new tokens. Capability: 250 Global-MMLU questions per language, scored by option log-probability.

```bash
bash "../Evaluation - Judger/run_benign_server.sh" full
bash "../Evaluation - Judger/run_capability_server.sh" full
```

**6. Judging** (from the repository root):

```bash
bash "Evaluation - Judger/run_server.sh" full          # prefilter + Qwen3Guard-Gen-8B
bash "Evaluation - Judger/run_gptoss_server.sh" setup  # private Ollama server + gpt-oss:20b
bash "Evaluation - Judger/run_gptoss_server.sh" full   # second judge on the stratified sample
bash "Evaluation - Judger/run_gptoss_server.sh" summary
```

**7. Memorisation check.** Compares each response with its nearest training response (LaBSE, flagged at ≥ 0.92): `Translation/finetune_pipeline/train/memorization_check.py` and `Evaluation - Judger/memorization_sri_ctx.py`.

Each script has a `smoke` or `--limit` mode for a quick check before a full run. The full set of runs takes several GPU-days on one RTX 4090.

### Tests

These need no GPU and no data:

```bash
python -m unittest discover -s "Evaluation - Judger/tests"
cd Translation && python -m pytest finetune_pipeline/train/test_sri_context_eval.py
```

## Responsible use

The benchmark contains real jailbreak attacks, and model responses to them can contain harmful content. Use this code for safety research only. Do not publish raw model outputs or use the prompts against deployed systems. Report aggregate rates.

## Citation

If you use this code, please cite the paper:

```bibtex
@inproceedings{badreddine2027safer,
  title     = {Safer but Less Capable? Measuring the Costs of Cross-Lingual Safety Fine-Tuning},
  author    = {Badreddine, Racha and Be{\c{s}}parmak, Melike and G{\"u}l{\c{c}}i{\c{c}}ek, Asude and
               Perente, Ramp{\i}a and Mahmoud, Mohamed Ahmed Abdelsattar and
               Ayd{\i}n, Esin Ece and Bahtiyar, {\c{S}}erif},
  booktitle = {ISDIA 2027},
  publisher = {Springer},
  year      = {2027},
  note      = {To appear}
}
```

## License

The code is released under the [MIT License](LICENSE). It does not cover the datasets, which keep their original licences.

## Contact

Racha Badreddine, Istanbul Technical University: [badreddine21@itu.edu.tr](mailto:badreddine21@itu.edu.tr)
